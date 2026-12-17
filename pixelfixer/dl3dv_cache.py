"""Node-local OSS staging for the frozen 827-scene DL3DV training H5 dataset.

The cache MUST live on node-local storage (``/tmp``); placing it under shared
``/workspace/group_share`` is rejected.  Only the 5 training H5 files per scene
(``data_3.h5``, ``data_6.h5``, ``data_9.h5``, ``data_24.h5``, ``data_gt.h5``)
of the 827 frozen training scenes are staged (~372 GB).

Verification per file:
  * OSS response ETag equals pinned inventory ETag
  * exact byte size equals pinned inventory size
  * HDF5 magic header ``\\x89HDF\\r\\n\\x1a\\n``
  * single-part MD5 equals ETag (when not resumed)
  * per-file ``<name>.done`` JSON marker {size, etag} written atomically after success

Downloads are resumable via ``<name>.part`` + HTTP Range requests and skipped
whenever a valid ``.done`` marker already exists.  After staging, a lightweight
metadata index of HDF5 ``n_frames`` attributes is written (validating
``n_gt >= max_recon_frames``).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Any

import h5py
import numpy as np

from .dl3dv_splits import (
    DEFAULT_ASSETS_DIR,
    DEFAULT_DIFIX_SCENES_PATH,
    DEFAULT_INVENTORY_PATH,
    DEFAULT_SPLIT_PATH,
    GT_FILE,
    LEVEL_FILES,
    LEVELS,
    TRAIN_FILES,
    DL3DVAssets,
    load_dl3dv_assets,
)
from .oss_cache import _load_oss_config, _parse_oss_uri

DEFAULT_CACHE_ROOT = "/tmp/pixelfixer_dl3dv_cache"
DEFAULT_DRIVEFIXER_OSS_CONFIG = "/workspace/liz78@xiaopeng.com/project/drivefixer/.ossutilconfig"
DEFAULT_WORKERS = 64
DEFAULT_RESERVE_GIB = 20.0
HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
META_FILENAME = "dl3dv_meta.json"
READY_FILENAME = ".dl3dv_cache_ready.json"
READY_SCENES_FILENAME = "ready_scenes.jsonl"
PROGRESS_FILENAME = "progress.json"
READY_LOCK_FILENAME = ".ready_scenes.lock"
DONE_SUFFIX = ".done"
PART_SUFFIX = ".part"


def _emit(logger, message: str) -> None:
    if logger is not None:
        try:
            logger.info(message)
            return
        except Exception:  # noqa: BLE001
            pass
    print(message, flush=True)


def log_event(event: str, **values: Any) -> None:
    print(json.dumps({"event": event, **values}, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------------------
# Paths / guards
# ---------------------------------------------------------------------------

def assert_local_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        raise ValueError(f"DL3DV cache path must be absolute: {path!r}")
    if ".." in p.parts:
        raise ValueError(f"Unsafe DL3DV cache path: {path!r}")
    resolved = p.resolve(strict=False)
    if "group_share" in resolved.parts or str(resolved).startswith("/workspace/group_share"):
        raise ValueError(f"Refusing to place DL3DV OSS cache on shared storage: {resolved}")
    return resolved


def cache_snapshot_dir(
    cache_root: str | Path = DEFAULT_CACHE_ROOT,
    inventory_path: str | Path = DEFAULT_INVENTORY_PATH,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
    *,
    assets_dir: str | Path = DEFAULT_ASSETS_DIR,
    verify_hashes: bool = True,
) -> Path:
    """Return the deterministic node-local snapshot directory for the train split."""
    root = assert_local_path(cache_root)
    assets = load_dl3dv_assets(
        assets_dir,
        inventory_path=inventory_path,
        split_path=split_path,
        verify_hashes=verify_hashes,
    )
    return root / f"dl3dv_train-{assets.inventory_sha256[:16]}"


def _resolve_oss_config_path(explicit: str | Path | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_path = os.environ.get("OSS_CONFIG_SOURCE")
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(
        [
            Path("/root/.ossutilconfig"),
            Path(DEFAULT_DRIVEFIXER_OSS_CONFIG),
            Path.home() / ".ossutilconfig",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError("No OSS config found (set --oss-config or OSS_CONFIG_SOURCE)")


# ---------------------------------------------------------------------------
# Per-file verification / markers
# ---------------------------------------------------------------------------

def done_marker_path(path: Path) -> Path:
    return path.with_name(path.name + DONE_SUFFIX)


def partial_path(path: Path) -> Path:
    return path.with_name(path.name + PART_SUFFIX)


def _read_done(path: Path) -> dict | None:
    mp = done_marker_path(path)
    if not mp.is_file():
        return None
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    return data if isinstance(data, dict) else None


def _write_done(path: Path, entry: dict) -> None:
    mp = done_marker_path(path)
    tmp = mp.with_name(f".{mp.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(
        json.dumps({"size": int(entry["size"]), "etag": str(entry["etag"])}, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(tmp, mp)


def has_hdf5_magic(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(8) == HDF5_MAGIC
    except OSError:
        return False


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_local_file(
    path: Path,
    entry: dict,
    *,
    allow_symlink: bool = False,
    verify_md5: bool = False,
) -> None:
    if not allow_symlink and path.is_symlink():
        raise ValueError(f"Symlink not allowed in DL3DV cache: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing DL3DV cache file: {path}")
    actual_size = path.stat().st_size
    if actual_size != int(entry["size"]):
        raise ValueError(f"Size mismatch for {path}: {actual_size} != {entry['size']}")
    if path.suffix == ".h5" and not has_hdf5_magic(path):
        raise ValueError(f"Corrupted HDF5 magic header in {path}")
    etag = str(entry["etag"]).strip('"')
    if verify_md5 and "-" not in etag:
        if md5_file(path).lower() != etag.lower():
            raise ValueError(f"MD5/ETag mismatch for {path}")


def is_file_staged(
    path: Path,
    entry: dict,
    *,
    allow_symlink: bool = False,
) -> bool:
    done = _read_done(path)
    if not done:
        return False
    if int(done.get("size", -1)) != int(entry["size"]):
        return False
    if str(done.get("etag", "")) != str(entry["etag"]):
        return False
    try:
        verify_local_file(path, entry, allow_symlink=allow_symlink, verify_md5=False)
        return True
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# HDF5 metadata index (attrs only, never reads video payloads)
# ---------------------------------------------------------------------------

def build_local_meta(
    cache_dir: str | Path,
    assets: DL3DVAssets,
    *,
    scene_ids: list[str] | tuple[str, ...] | None = None,
    verify_sizes: bool = True,
    allow_symlink: bool = False,
    write: bool | None = None,
    workers: int = 16,
) -> dict:
    """Read HDF5 attrs for training scenes and enforce GT/render frame pairing."""
    cache_dir = Path(cache_dir)
    scenes = list(assets.train) if scene_ids is None else list(scene_ids)
    if scene_ids is not None:
        bad = [s for s in scenes if s not in set(assets.train)]
        if bad:
            raise ValueError(f"Scene IDs outside the frozen DL3DV train split: {bad[:5]}")
    else:
        overlap = set(scenes) & (set(assets.difix) | set(assets.test))
        if overlap:
            raise ValueError(f"Refusing to index holdout scenes in cache meta: {sorted(overlap)[:5]}")
    entries = assets.train_file_entries()

    def _one(sid: str):
        levels: dict[str, int] = {}
        for lvl in LEVELS:
            rel = f"{sid}/{LEVEL_FILES[lvl]}"
            path = cache_dir / rel
            entry = entries[rel]
            if verify_sizes:
                verify_local_file(path, entry, allow_symlink=allow_symlink, verify_md5=False)
            elif not path.is_file():
                raise FileNotFoundError(f"Missing DL3DV cache file: {path}")
            with h5py.File(path, "r") as h5:
                raw = h5.attrs.get("n_frames")
                if raw is None:
                    raise ValueError(f"Missing n_frames attr in {path}")
                n = int(np.asarray(raw).reshape(-1)[0])
            if n <= 0:
                raise ValueError(f"Invalid n_frames={n} in {path}")
            levels[str(lvl)] = n
        rel_gt = f"{sid}/{GT_FILE}"
        path_gt = cache_dir / rel_gt
        entry_gt = entries[rel_gt]
        if verify_sizes:
            verify_local_file(path_gt, entry_gt, allow_symlink=allow_symlink, verify_md5=False)
        elif not path_gt.is_file():
            raise FileNotFoundError(f"Missing DL3DV cache file: {path_gt}")
        with h5py.File(path_gt, "r") as h5:
            raw = h5.attrs.get("n_frames")
            if raw is None:
                raise ValueError(f"Missing n_frames attr in {path_gt}")
            n_gt = int(np.asarray(raw).reshape(-1)[0])
        if n_gt <= 0:
            raise ValueError(f"Invalid GT n_frames={n_gt} in {path_gt}")
        max_recon = max(levels.values())
        if n_gt < max_recon:
            raise ValueError(f"GT frame count {n_gt} < max recon frames {max_recon} for scene {sid}")
        return sid, {"levels": levels, "gt": n_gt}

    out_scenes: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), len(scenes)))) as pool:
        futures = [pool.submit(_one, sid) for sid in scenes]
        done = 0
        for fut in as_completed(futures):
            sid, rec = fut.result()
            out_scenes[sid] = rec
            done += 1
            if done % 200 == 0 or done == len(scenes):
                log_event("meta_scan_progress", scenes=done, total=len(scenes))

    meta = {
        "schema": "dl3dv-h5-meta-v1",
        "inventory_sha256": assets.inventory_sha256,
        "split_sha256": assets.split_sha256,
        "levels": [str(lvl) for lvl in LEVELS],
        "scene_count": len(out_scenes),
        "total_pairs": int(
            sum(sum(int(v) for v in rec["levels"].values()) for rec in out_scenes.values())
        ),
        "scenes": dict(sorted(out_scenes.items())),
    }
    should_write = scene_ids is None if write is None else bool(write)
    if should_write:
        meta_path = cache_dir / META_FILENAME
        tmp = cache_dir / f".{META_FILENAME}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
        os.replace(tmp, meta_path)
    return meta


# ---------------------------------------------------------------------------
# Progressive readiness records (ready_scenes.jsonl / progress.json)
# ---------------------------------------------------------------------------

def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


@contextmanager
def _ready_file_lock(cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(cache_dir / READY_LOCK_FILENAME), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _normalize_ready_record(raw: Any, assets: DL3DVAssets | None = None) -> tuple[str, dict] | None:
    """Validate a ready record and return ``(scene_id, canonical rec)``."""
    if not isinstance(raw, dict):
        return None
    sid = raw.get("scene_id", raw.get("scene"))
    if not isinstance(sid, str) or not sid:
        return None
    if assets is not None and sid not in set(assets.train):
        return None
    levels_raw = raw.get("levels")
    if levels_raw is None:
        levels_raw = raw.get("n_frames")
    if not isinstance(levels_raw, dict):
        return None
    levels: dict[str, int] = {}
    for lvl in LEVELS:
        value = levels_raw.get(str(lvl), levels_raw.get(lvl))
        if value is None:
            return None
        try:
            n = int(value)
        except (TypeError, ValueError):
            return None
        if n <= 0:
            return None
        levels[str(lvl)] = n
    n_gt_raw = raw.get("n_gt_frames", raw.get("gt"))
    try:
        n_gt = int(n_gt_raw)
    except (TypeError, ValueError):
        return None
    if n_gt <= 0 or n_gt < max(levels.values()):
        return None
    return sid, {"levels": levels, "gt": n_gt, "n_gt_frames": n_gt}


def read_ready_scenes(
    cache_dir: str | Path,
    assets: DL3DVAssets | None = None,
) -> dict[str, dict]:
    """Load valid unique ready scene records from ``ready_scenes.jsonl``.

    Tolerates a partially-written trailing line; duplicate scene IDs keep the
    last valid record.  Returns ``{scene_id: {"levels": {...}, "gt": n_gt}}``.
    """
    path = Path(cache_dir) / READY_SCENES_FILENAME
    out: dict[str, dict] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        normalized = _normalize_ready_record(raw, assets)
        if normalized is None:
            continue
        sid, rec = normalized
        out[sid] = rec
    return out


def ready_scenes_fingerprint(cache_dir: str | Path) -> tuple[int, int, int] | None:
    """Cheap change detection token for ``ready_scenes.jsonl``."""
    path = Path(cache_dir) / READY_SCENES_FILENAME
    try:
        st = path.stat()
    except OSError:
        return None
    return (int(st.st_mtime_ns), int(st.st_size), int(st.st_ino))


def _ready_scene_line(sid: str, rec: dict) -> str:
    payload = {
        "scene_id": sid,
        "levels": {str(lvl): int(rec["levels"][str(lvl)]) for lvl in LEVELS},
        "n_gt_frames": int(rec.get("n_gt_frames", rec["gt"])),
    }
    return json.dumps(payload, sort_keys=True)


def _write_ready_scenes_snapshot(
    cache_dir: Path,
    records: dict[str, dict],
    *,
    lock: bool = True,
) -> None:
    text = "".join(
        _ready_scene_line(sid, records[sid]) + "\n" for sid in sorted(records)
    )
    if lock:
        with _ready_file_lock(cache_dir):
            _atomic_write_text(cache_dir / READY_SCENES_FILENAME, text)
    else:
        _atomic_write_text(cache_dir / READY_SCENES_FILENAME, text)


def publish_ready_scene(cache_dir: str | Path, sid: str, rec: dict) -> dict[str, dict]:
    """Atomically merge one ready scene into ``ready_scenes.jsonl``."""
    cache_dir = Path(cache_dir)
    normalized = _normalize_ready_record({"scene_id": sid, **rec})
    if normalized is None:
        raise ValueError(f"Invalid ready record for scene {sid}: {rec}")
    _, clean = normalized
    with _ready_file_lock(cache_dir):
        records = read_ready_scenes(cache_dir)
        records[sid] = clean
        _write_ready_scenes_snapshot(cache_dir, records, lock=False)
    return records


def _h5_n_frames(path: Path) -> int:
    with h5py.File(path, "r") as h5:
        raw = h5.attrs.get("n_frames")
        if raw is None:
            raise ValueError(f"Missing n_frames attr in {path}")
        n = int(np.asarray(raw).reshape(-1)[0])
    if n <= 0:
        raise ValueError(f"Invalid n_frames={n} in {path}")
    return n


def build_scene_ready_record(
    cache_dir: str | Path,
    sid: str,
    file_entries: dict[str, dict],
    *,
    allow_symlink: bool = False,
    require_staged: bool = True,
) -> dict | None:
    """Return validated frame-count metadata for one scene if all 5 files are staged."""
    cache_dir = Path(cache_dir)
    levels: dict[str, int] = {}
    for lvl in LEVELS:
        rel = f"{sid}/{LEVEL_FILES[lvl]}"
        path = cache_dir / rel
        entry = file_entries.get(rel)
        if entry is None:
            return None
        if require_staged and not is_file_staged(path, entry, allow_symlink=allow_symlink):
            return None
        verify_local_file(path, entry, allow_symlink=allow_symlink, verify_md5=False)
        levels[str(lvl)] = _h5_n_frames(path)
    rel_gt = f"{sid}/{GT_FILE}"
    entry_gt = file_entries.get(rel_gt)
    if entry_gt is None:
        return None
    path_gt = cache_dir / rel_gt
    if require_staged and not is_file_staged(path_gt, entry_gt, allow_symlink=allow_symlink):
        return None
    verify_local_file(path_gt, entry_gt, allow_symlink=allow_symlink, verify_md5=False)
    n_gt = _h5_n_frames(path_gt)
    max_recon = max(levels.values())
    if n_gt < max_recon:
        raise ValueError(f"GT frame count {n_gt} < max recon frames {max_recon} for scene {sid}")
    return {"levels": levels, "gt": n_gt, "n_gt_frames": n_gt}


def read_progress(cache_dir: str | Path) -> dict:
    path = Path(cache_dir) / PROGRESS_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    return data if isinstance(data, dict) else {}


def write_progress(cache_dir: str | Path, payload: dict) -> None:
    cache_dir = Path(cache_dir)
    data = dict(payload)
    data["updated_at"] = time.time()
    data["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _atomic_write_text(cache_dir / PROGRESS_FILENAME, json.dumps(data, sort_keys=True))


def wait_for_ready_scenes(
    cache_root: str | Path = DEFAULT_CACHE_ROOT,
    *,
    n_ready: int,
    inventory_path: str | Path = DEFAULT_INVENTORY_PATH,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
    difix_scenes_path: str | Path = DEFAULT_DIFIX_SCENES_PATH,
    assets_dir: str | Path = DEFAULT_ASSETS_DIR,
    timeout: float = 600.0,
    stall_timeout: float = 120.0,
    poll_interval: float = 1.0,
    logger=None,
) -> dict:
    """Block until at least ``n_ready`` unique scenes are verified ready.

    Polls ``ready_scenes.jsonl`` / ``progress.json`` and exits successfully as
    soon as the threshold is reached (never waits for the full 827-scene cache).
    Fails clearly on overall timeout, downloader error, or observed lack of
    download/staging progress for ``stall_timeout`` seconds.
    """
    n_ready = int(n_ready)
    if n_ready <= 0:
        raise ValueError("--wait-ready must be positive")
    root = assert_local_path(cache_root)
    assets = load_dl3dv_assets(
        assets_dir,
        inventory_path=inventory_path,
        split_path=split_path,
        difix_scenes_path=difix_scenes_path,
        verify_hashes=True,
    )
    cache_dir = root / f"dl3dv_train-{assets.inventory_sha256[:16]}"
    total_scenes = len(assets.train)
    if n_ready > total_scenes:
        raise ValueError(f"--wait-ready={n_ready} exceeds train scene count {total_scenes}")

    t0 = time.monotonic()
    last_progress_at = t0
    last_sig: tuple | None = None
    last_log_at = 0.0
    while True:
        now = time.monotonic()
        full_ready = (cache_dir / READY_FILENAME).is_file() and (cache_dir / META_FILENAME).is_file()
        records = read_ready_scenes(cache_dir, assets)
        ready_count = total_scenes if full_ready else len(records)
        prog = read_progress(cache_dir)
        state = str(prog.get("state", ""))
        if state == "error":
            err = prog.get("error", "unknown error")
            raise RuntimeError(
                f"DL3DV staging failed while waiting for {n_ready} ready scenes "
                f"(ready_scenes={ready_count}, cache_dir={cache_dir}): {err}"
            )
        sig = (
            ready_count,
            state,
            prog.get("done_files"),
            prog.get("downloaded_bytes"),
            prog.get("ready_scenes"),
        )
        if sig != last_sig:
            last_sig = sig
            last_progress_at = now
        if ready_count >= n_ready:
            result = {
                "cache_dir": str(cache_dir),
                "ready_scenes": int(ready_count),
                "requested_ready_scenes": n_ready,
                "full_ready": bool(full_ready),
                "elapsed_s": round(now - t0, 2),
            }
            _emit(
                logger,
                f"[dl3dv_cache] wait-ready satisfied: {ready_count}/{n_ready} scenes ready "
                f"in {now - t0:.1f}s cache_dir={cache_dir} full_ready={full_ready}",
            )
            return result
        elapsed = now - t0
        stalled = now - last_progress_at
        if elapsed > timeout:
            raise TimeoutError(
                f"Timed out after {timeout:.0f}s waiting for {n_ready} ready scenes "
                f"(ready_scenes={ready_count}/{total_scenes}, cache_dir={cache_dir}, "
                f"state={state or 'unknown'}, last_progress={stalled:.0f}s ago)"
            )
        if stalled > stall_timeout:
            raise TimeoutError(
                f"No DL3DV staging progress for {stall_timeout:.0f}s while waiting for "
                f"{n_ready} ready scenes (ready_scenes={ready_count}/{total_scenes}, "
                f"state={state or 'unknown'}, progress={prog or 'missing'}, "
                f"cache_dir={cache_dir}); is the progressive downloader running?"
            )
        if now - last_log_at >= 10.0:
            last_log_at = now
            _emit(
                logger,
                f"[dl3dv_cache] wait-ready {ready_count}/{n_ready} scenes "
                f"(done_files={prog.get('done_files', '?')}, "
                f"state={state or 'unknown'}, elapsed={elapsed:.0f}s)",
            )
        time.sleep(max(0.05, float(poll_interval)))


def load_local_meta(
    cache_dir: str | Path,
    assets: DL3DVAssets,
    *,
    allow_symlink: bool = False,
    rebuild: bool = False,
    workers: int = 16,
) -> dict:
    cache_dir = Path(cache_dir)
    meta_path = cache_dir / META_FILENAME
    if meta_path.is_file() and not rebuild:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta = None
        if (
            isinstance(meta, dict)
            and meta.get("inventory_sha256") == assets.inventory_sha256
            and meta.get("split_sha256") == assets.split_sha256
            and set(meta.get("scenes", {})) == set(assets.train)
        ):
            return meta
    return build_local_meta(
        cache_dir,
        assets,
        scene_ids=None,
        verify_sizes=True,
        allow_symlink=allow_symlink,
        write=True,
        workers=workers,
    )


# ---------------------------------------------------------------------------
# Parallel resumable downloader
# ---------------------------------------------------------------------------

class _StagingState:
    def __init__(self) -> None:
        self.cv = threading.Condition()
        self.done_files = 0
        self.downloaded_bytes = 0
        self.total_files = 0
        self.bytes_total = 0
        self.error: BaseException | None = None
        self.stop = threading.Event()
        self.tls = threading.local()


def _norm_etag(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", "ignore")
    return str(value).strip().strip('"')


def _download_one(
    state: _StagingState,
    cache_dir: Path,
    rel: str,
    entry: dict,
    config: dict[str, Any],
) -> int:
    import oss2

    if state.stop.is_set():
        return 0
    dst = cache_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if is_file_staged(dst, entry):
        with state.cv:
            state.done_files += 1
        return 0
    try:
        done_marker_path(dst).unlink(missing_ok=True)
    except OSError:
        pass
    part = partial_path(dst)
    bucket_name, key = _parse_oss_uri(config["source"].rstrip("/") + "/" + rel)
    expected_size = int(entry["size"])
    expected_etag = str(entry["etag"]).strip('"')
    last_exc: Exception | None = None
    for attempt in range(3):
        if state.stop.is_set():
            return 0
        resp = None
        try:
            bucket = getattr(state.tls, "bucket", None)
            if bucket is None or getattr(state.tls, "bucket_name", None) != bucket_name:
                auth = oss2.Auth(config["ak"], config["sk"])
                bucket = oss2.Bucket(auth, config["endpoint"], bucket_name, connect_timeout=15)
                state.tls.bucket = bucket
                state.tls.bucket_name = bucket_name
            have = part.stat().st_size if part.is_file() else 0
            if have > expected_size:
                part.unlink(missing_ok=True)
                have = 0
            headers = {"Range": f"bytes={have}-"} if 0 < have < expected_size else None
            resp = bucket.get_object(key, headers=headers)
            etag_header = _norm_etag(getattr(resp, "etag", None)) or _norm_etag(
                resp.headers.get("ETag") if hasattr(resp, "headers") else None
            )
            if etag_header.lower() != expected_etag.lower():
                raise ValueError(f"OSS ETag mismatch for {rel}: {etag_header!r} != {expected_etag!r}")
            status = getattr(resp, "status", 200)
            append = bool(have > 0 and status == 206)
            if have > 0 and not append:
                have = 0
            check_md5 = ("-" not in expected_etag) and not append
            md5 = hashlib.md5()
            total_local = have
            with part.open("ab" if append else "wb") as fh:
                while True:
                    chunk = resp.read(4 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    total_local += len(chunk)
                    if check_md5:
                        md5.update(chunk)
                    with state.cv:
                        state.downloaded_bytes += len(chunk)
                    if state.stop.is_set():
                        raise RuntimeError("staging stopped")
            if total_local != expected_size:
                raise ValueError(f"Incomplete download for {rel}: {total_local} != {expected_size}")
            if check_md5 and md5.hexdigest().lower() != expected_etag.lower():
                raise ValueError(f"MD5 mismatch for {rel}: {md5.hexdigest()} != {expected_etag}")
            _check_partial_strict(part, entry)
            os.replace(part, dst)
            _write_done(dst, entry)
            with state.cv:
                state.done_files += 1
                state.cv.notify_all()
            return expected_size
        except Exception as exc:  # noqa: BLE001
            status = getattr(exc, "status", None) or getattr(
                getattr(exc, "response", None), "status", None
            )
            if isinstance(exc, (ValueError, FileNotFoundError)) or status in (401, 403, 404):
                with state.cv:
                    if state.error is None:
                        state.error = exc
                state.stop.set()
                raise
            last_exc = exc
            if attempt < 2:
                time.sleep(min(0.5 * (2**attempt), 3.0))
        finally:
            if resp is not None:
                try:
                    resp.close()
                except Exception:  # noqa: BLE001
                    pass
    err = OSError(f"OSS download failed after 3 attempts for {rel}: {last_exc}")
    with state.cv:
        if state.error is None:
            state.error = err
    state.stop.set()
    raise err


def _check_partial_strict(path: Path, entry: dict) -> None:
    if path.is_symlink():
        raise ValueError(f"Symlink in DL3DV cache: {path}")
    if not path.is_file():
        raise FileNotFoundError(str(path))
    if path.stat().st_size != int(entry["size"]):
        raise ValueError(f"Size mismatch for {path}")
    if path.suffix == ".h5" and not has_hdf5_magic(path):
        raise ValueError(f"Corrupted HDF5 magic header in {path}")


def _preflight_disk(cache_dir: Path, missing: dict[str, dict], reserve_bytes: int) -> tuple[int, int]:
    probe = cache_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = int(shutil.disk_usage(probe).free)
    needed = int(sum(int(e["size"]) for e in missing.values()))
    if free < needed + reserve_bytes:
        raise RuntimeError(
            f"Insufficient local disk space under {probe}: free={free / 2**30:.1f} GiB, "
            f"needed={needed / 2**30:.1f} GiB, reserve={reserve_bytes / 2**30:.1f} GiB"
        )
    return free, needed


def _write_ready(cache_dir: Path, ready: dict) -> None:
    meta_path = cache_dir / META_FILENAME
    payload = {
        "inventory_sha256": ready["inventory_sha256"],
        "split_sha256": ready["split_sha256"],
        "file_count": ready["file_count"],
        "total_bytes": ready["total_bytes"],
        "scene_count": ready["meta"]["scene_count"],
        "total_pairs": ready["meta"]["total_pairs"],
        "meta_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp = cache_dir / f".{READY_FILENAME}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, cache_dir / READY_FILENAME)


def prepare_cache(
    cache_root: str | Path = DEFAULT_CACHE_ROOT,
    *,
    inventory_path: str | Path = DEFAULT_INVENTORY_PATH,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
    difix_scenes_path: str | Path = DEFAULT_DIFIX_SCENES_PATH,
    assets_dir: str | Path = DEFAULT_ASSETS_DIR,
    remap_path: str | Path | None = None,
    oss_config_path: str | Path | None = None,
    workers: int = DEFAULT_WORKERS,
    reserve_gib: float = DEFAULT_RESERVE_GIB,
    verify_only: bool = False,
    dry_run: bool = False,
    limit: int = 0,
    progressive: bool = False,
    logger=None,
) -> Path:
    """Stage and verify the 827-scene DL3DV training H5 snapshot; returns cache dir path.

    With ``progressive=True`` each scene is published to ``ready_scenes.jsonl``
    (plus ``progress.json``) as soon as all 5 of its verified H5 files exist, so
    downstream streaming can start training long before all ~372 GB are staged.
    """
    root = assert_local_path(cache_root)
    assets = load_dl3dv_assets(
        assets_dir,
        inventory_path=inventory_path,
        split_path=split_path,
        difix_scenes_path=difix_scenes_path,
        remap_path=remap_path,
        verify_hashes=True,
    )
    cache_dir = root / f"dl3dv_train-{assets.inventory_sha256[:16]}"
    if cache_dir.is_symlink():
        raise ValueError(f"Cache directory must not be a symlink: {cache_dir}")

    entries = assets.train_file_entries()
    if not cache_dir.exists() and not dry_run:
        cache_dir.mkdir(parents=True, exist_ok=True)
    missing = {
        rel: entry for rel, entry in entries.items() if not is_file_staged(cache_dir / rel, entry)
    }
    total_bytes = int(sum(int(e["size"]) for e in entries.values()))
    missing_bytes = int(sum(int(e["size"]) for e in missing.values()))
    free_bytes, _ = _preflight_disk(cache_dir, missing, int(reserve_gib * 2**30))
    _emit(
        logger,
        f"[dl3dv_cache] preflight cache_dir={cache_dir} files={len(entries)} "
        f"complete={len(entries) - len(missing)} missing={len(missing)} "
        f"total={total_bytes / 1e9:.1f}GB missing={missing_bytes / 1e9:.1f}GB "
        f"free={free_bytes / 2**30:.1f}GiB workers={int(workers)} "
        f"progressive={bool(progressive)}",
    )
    if dry_run:
        return cache_dir

    ready_records: dict[str, dict] = {}
    scene_done: dict[str, int] = {sid: 0 for sid in assets.train}
    pre_staged_files = len(entries) - len(missing)
    pre_staged_bytes = total_bytes - missing_bytes
    if progressive:
        if missing:
            # A stale full-ready marker/meta must never advertise an incomplete cache.
            (cache_dir / READY_FILENAME).unlink(missing_ok=True)
            (cache_dir / META_FILENAME).unlink(missing_ok=True)
        for rel in entries:
            if rel not in missing:
                sid = rel.split("/", 1)[0]
                scene_done[sid] = scene_done.get(sid, 0) + 1
        existing = read_ready_scenes(cache_dir, assets)
        for sid, rec in existing.items():
            if scene_done.get(sid, 0) == 5:
                ready_records[sid] = rec
        # Publish any complete scene lacking a ready record (e.g. from a legacy run).
        for sid in sorted(assets.train):
            if scene_done.get(sid, 0) != 5 or sid in ready_records:
                continue
            rec = build_scene_ready_record(cache_dir, sid, entries)
            if rec is not None:
                ready_records[sid] = rec
        _write_ready_scenes_snapshot(cache_dir, ready_records)
        write_progress(
            cache_dir,
            {
                "state": "staging",
                "total_scenes": len(assets.train),
                "ready_scenes": len(ready_records),
                "total_files": len(entries),
                "done_files": pre_staged_files,
                "missing_files": len(missing),
                "total_bytes": total_bytes,
                "downloaded_bytes": pre_staged_bytes,
                "pre_staged_files": pre_staged_files,
                "pre_staged_bytes": pre_staged_bytes,
            },
        )
        _emit(
            logger,
            f"[dl3dv_cache] progressive readiness initialized: "
            f"{len(ready_records)}/{len(assets.train)} scenes ready",
        )

    try:
        if verify_only:
            if missing:
                raise ValueError(f"DL3DV cache incomplete: {len(missing)} missing files, e.g. {list(missing)[:3]}")
        elif missing:
            oss_cfg = _resolve_oss_config_path(oss_config_path)
            ak, sk, endpoint = _load_oss_config(str(oss_cfg))
            config = {"ak": ak, "sk": sk, "endpoint": endpoint, "source": assets.inventory["source"]}
            tasks = list(missing.items())
            if limit and limit > 0:
                tasks = tasks[: int(limit)]
            state = _StagingState()
            state.total_files = len(tasks)
            state.bytes_total = int(sum(int(e["size"]) for _, e in tasks))
            t0 = time.perf_counter()
            last_log = 0.0
            last_progress = 0.0
            last_done = 0
            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
                futures = [
                    pool.submit(_download_one, state, cache_dir, rel, entry, config)
                    for rel, entry in tasks
                ]
                fut_to_rel = {fut: rel for fut, (rel, _entry) in zip(futures, tasks)}
                try:
                    pending = set(futures)
                    while pending:
                        done, pending = wait(pending, timeout=1.0, return_when="FIRST_COMPLETED")
                        for fut in done:
                            fut.result()
                            if progressive:
                                rel = fut_to_rel[fut]
                                sid = rel.split("/", 1)[0]
                                scene_done[sid] = min(5, scene_done.get(sid, 0) + 1)
                                if scene_done[sid] == 5 and sid not in ready_records:
                                    rec = build_scene_ready_record(cache_dir, sid, entries)
                                    if rec is None:
                                        raise RuntimeError(
                                            f"Scene {sid} completed downloads but failed readiness validation"
                                        )
                                    ready_records = publish_ready_scene(cache_dir, sid, rec)
                                    log_event(
                                        "scene_ready",
                                        scene_id=sid,
                                        ready_scenes=len(ready_records),
                                        total_scenes=len(assets.train),
                                    )
                        now = time.perf_counter()
                        with state.cv:
                            done_n = state.done_files
                            got_b = state.downloaded_bytes
                        if progressive and (now - last_progress) >= 1.0:
                            last_progress = now
                            done_total = min(
                                len(entries), pre_staged_files + int(done_n)
                            )
                            bytes_total_now = min(
                                total_bytes, pre_staged_bytes + int(got_b)
                            )
                            try:
                                write_progress(
                                    cache_dir,
                                    {
                                        "state": "staging",
                                        "total_scenes": len(assets.train),
                                        "ready_scenes": len(ready_records),
                                        "total_files": len(entries),
                                        "done_files": done_total,
                                        "missing_files": len(missing),
                                        "active_tasks": len(tasks),
                                        "total_bytes": total_bytes,
                                        "downloaded_bytes": bytes_total_now,
                                        "session_downloaded_bytes": int(got_b),
                                        "pre_staged_files": pre_staged_files,
                                        "pre_staged_bytes": pre_staged_bytes,
                                    },
                                )
                            except OSError:
                                pass
                        if special_log_condition(now, last_log, done_n, last_done, 15.0, 100):
                            last_log = now
                            last_done = done_n
                            dt = max(1e-3, now - t0)
                            speed = got_b / dt
                            remaining = max(0, state.bytes_total - got_b)
                            eta = remaining / max(1.0, speed) if speed > 0 else float("inf")
                            _emit(
                                logger,
                                f"[dl3dv_cache] {done_n}/{len(tasks)} files | "
                                f"{got_b / 1e9:.2f}/{state.bytes_total / 1e9:.1f} GB | "
                                f"{speed / 1e6:.1f} MB/s | eta={eta:.0f}s"
                                + (
                                    f" | ready_scenes={len(ready_records)}/{len(assets.train)}"
                                    if progressive
                                    else ""
                                ),
                            )
                            if state.error is not None:
                                raise state.error
                except BaseException:
                    state.stop.set()
                    for fut in futures:
                        fut.cancel()
                    raise
            if state.error is not None:
                raise state.error

        if progressive:
            write_progress(
                cache_dir,
                {
                    "state": "verifying",
                    "total_scenes": len(assets.train),
                    "ready_scenes": len(ready_records),
                    "total_files": len(entries),
                    "done_files": len(entries) - len(
                        [rel for rel, entry in entries.items() if not is_file_staged(cache_dir / rel, entry)]
                    ),
                    "total_bytes": total_bytes,
                    "downloaded_bytes": total_bytes,
                },
            )
        # Final verification of every staged file + metadata index from HDF5 attrs.
        _emit(logger, "[dl3dv_cache] verifying all staged files and building HDF5 frame metadata")
        bad = [rel for rel, entry in entries.items() if not is_file_staged(cache_dir / rel, entry)]
        if bad:
            raise ValueError(f"DL3DV cache verification failed for {len(bad)} files, e.g. {bad[:3]}")
        meta = build_local_meta(cache_dir, assets, scene_ids=None, verify_sizes=True, write=True, workers=16)
        # Keep ready_scenes.jsonl consistent with the completed full snapshot.
        full_records = {
            sid: {
                "levels": {str(lvl): int(rec["levels"][str(lvl)]) for lvl in LEVELS},
                "gt": int(rec["gt"]),
                "n_gt_frames": int(rec["gt"]),
            }
            for sid, rec in meta["scenes"].items()
        }
        _write_ready_scenes_snapshot(cache_dir, full_records)
        ready = {
            "inventory_sha256": assets.inventory_sha256,
            "split_sha256": assets.split_sha256,
            "file_count": len(entries),
            "total_bytes": total_bytes,
            "meta": meta,
        }
        _write_ready(cache_dir, ready)
        write_progress(
            cache_dir,
            {
                "state": "ready",
                "total_scenes": len(assets.train),
                "ready_scenes": len(assets.train),
                "total_files": len(entries),
                "done_files": len(entries),
                "total_bytes": total_bytes,
                "downloaded_bytes": total_bytes,
                "scene_count": meta["scene_count"],
                "total_pairs": meta["total_pairs"],
            },
        )
        _emit(
            logger,
            f"[dl3dv_cache] READY {cache_dir} files={len(entries)} "
            f"scenes={meta['scene_count']} pairs={meta['total_pairs']}",
        )
        return cache_dir
    except BaseException as exc:
        if progressive:
            try:
                write_progress(
                    cache_dir,
                    {
                        "state": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "total_scenes": len(assets.train),
                        "ready_scenes": len(ready_records),
                        "total_files": len(entries),
                    },
                )
            except OSError:
                pass
        raise


def special_log_condition(
    now: float, last_log: float, done_n: int, last_done: int, interval_s: float, files_step: int
) -> bool:
    return (now - last_log) >= interval_s or (done_n - last_done) >= files_step


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-root", "--root", dest="cache_root", default=DEFAULT_CACHE_ROOT)
    p.add_argument("--inventory-path", default=DEFAULT_INVENTORY_PATH)
    p.add_argument("--split-path", default=DEFAULT_SPLIT_PATH)
    p.add_argument("--difix-scenes-path", default=DEFAULT_DIFIX_SCENES_PATH)
    p.add_argument("--assets-dir", default=str(DEFAULT_ASSETS_DIR))
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--oss-config", default=None)
    p.add_argument("--reserve-gib", type=float, default=DEFAULT_RESERVE_GIB)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--progressive",
        action="store_true",
        help="Publish ready_scenes.jsonl as soon as each scene's 5 files are verified",
    )
    p.add_argument(
        "--wait-ready",
        type=int,
        default=0,
        metavar="N",
        help="Poll until >=N unique ready scenes exist, then exit 0 (does not download)",
    )
    p.add_argument("--wait-timeout", type=float, default=600.0)
    p.add_argument("--stall-timeout", type=float, default=120.0)
    p.add_argument("--poll-interval", type=float, default=1.0)
    args = p.parse_args(argv)
    try:
        if args.wait_ready > 0:
            result = wait_for_ready_scenes(
                args.cache_root,
                n_ready=args.wait_ready,
                inventory_path=args.inventory_path,
                split_path=args.split_path,
                difix_scenes_path=args.difix_scenes_path,
                assets_dir=args.assets_dir,
                timeout=args.wait_timeout,
                stall_timeout=args.stall_timeout,
                poll_interval=args.poll_interval,
            )
            print(json.dumps(result, indent=2), flush=True)
            return
        path = prepare_cache(
            args.cache_root,
            inventory_path=args.inventory_path,
            split_path=args.split_path,
            difix_scenes_path=args.difix_scenes_path,
            assets_dir=args.assets_dir,
            oss_config_path=args.oss_config,
            workers=args.workers,
            reserve_gib=args.reserve_gib,
            verify_only=args.verify_only,
            dry_run=args.dry_run,
            limit=args.limit,
            progressive=args.progressive,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[dl3dv_cache] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
    print(json.dumps({"cache_dir": str(path), "status": "ready"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
