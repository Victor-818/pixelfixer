"""Local-HDF5 H.264 streaming loader for the DL3DV SparseRecon dataset.

Design mirrors :mod:`pixelfixer.oss_stream` but decodes local staged HDF5 files
instead of downloading PNGs:

1. Only the node-local leader (``local_process_index == 0``) creates the
   :class:`NodeDL3DVStream` coordinator.
2. A pool of spawn worker processes reads ``render_video`` from
   ``<scene>/data_{3,6,9,24}.h5`` and ``gt_video`` from ``<scene>/data_gt.h5``,
   decodes contiguous frame windows with PyAV (H.264, amortizing GOP seeking),
   resizes to the canvas (832x480) with OpenCV, and writes uint8 CHW arrays to a
   ``/dev/shm`` memmap ring (falling back to ``/tmp`` if /dev/shm is too small).
3. Sampling is strictly over the frozen 827-scene train split (asserted disjoint
   from DiFix27 and the DL3DV test split), equal probability across the 4 sparse
   levels (configurable via level_weights), and uniform frame index within each
   level's render/GT video.  Render frame ``i`` is paired with GT frame ``i``.
4. Fresh-first FIFO + live reuse reservoir semantics are identical to
   NodeDecodedOSSStream.  ``invalid_mask`` is always zero (no carmask).
5. Each rank has a background prefetch thread, an isolated CPU Gloo node group,
   an async CUDA copy_stream + GPU normalization/random hflip, and a 2-deep
   ready queue.  Do NOT pass the loader to ``accelerator.prepare``.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from datetime import timedelta
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import shutil
import tempfile
import threading
import time
from typing import Any, Sequence
import zlib

import av
import cv2
import h5py
import numpy as np
from .dl3dv_cache import (
    DEFAULT_CACHE_ROOT,
    META_FILENAME,
    READY_FILENAME,
    READY_SCENES_FILENAME,
    assert_local_path,
    build_local_meta,
    cache_snapshot_dir,
    load_local_meta,
    read_ready_scenes,
    ready_scenes_fingerprint,
)
from .dl3dv_splits import (
    DEFAULT_ASSETS_DIR,
    DEFAULT_DIFIX_SCENES_PATH,
    DEFAULT_INVENTORY_PATH,
    DEFAULT_SPLIT_PATH,
    GT_FILE,
    LEVEL_FILES,
    LEVELS,
    assert_no_dl3dv_leakage,
    load_dl3dv_assets,
)
from .geometry import normalize_canvas_hw


class _SequentialVideoDecoder:
    """Persistent forward-only H.264 window decoder for one video byte blob.

    Contiguous block windows from one (scene, level) burst are decoded without
    re-seeking to the preceding keyframe: after decoding ``[start, start+count)``
    the decoder keeps its PyAV decode generator alive at ``start+count`` and the
    next contiguous window only decodes its own ``count`` new frames.
    """

    def __init__(self, video_bytes: bytes, *, thread_count: int = 1) -> None:
        self._bytes = video_bytes
        self._thread_count = max(1, int(thread_count))
        self._container = None
        self._stream = None
        self._gen = None
        self._fps = 30.0
        self._tb = 1.0 / 15360.0
        self._next_idx = 0
        self._peek: tuple[int, Any] | None = None
        self._gap_skip_limit = 64

    def close(self) -> None:
        gen = self._gen
        self._gen = None
        self._peek = None
        container = self._container
        self._container = None
        self._stream = None
        if gen is not None:
            try:
                gen.close()
            except Exception:  # noqa: BLE001
                pass
        if container is not None:
            try:
                container.close()
            except Exception:  # noqa: BLE001
                pass

    def _open_at(self, start: int) -> None:
        self.close()
        container = av.open(io.BytesIO(self._bytes))
        stream = container.streams.video[0]
        try:
            stream.codec_context.thread_count = self._thread_count
            stream.codec_context.thread_type = "SLICE"
        except Exception:  # noqa: BLE001
            pass
        rate = stream.average_rate
        self._fps = float(rate) if rate else 30.0
        self._tb = float(stream.time_base) if stream.time_base else 1.0 / 15360.0
        if start > 0:
            offset = int(round((start / self._fps) / self._tb))
            container.seek(max(0, offset), stream=stream, backward=True, any_frame=False)
        self._container = container
        self._stream = stream
        self._gen = container.decode(stream)
        self._next_idx = int(start)

    def _frame_index(self, frame) -> int | None:
        pts = frame.pts
        if pts is None:
            ft = frame.time
            if ft is None:
                return None
            t = float(ft)
        else:
            t = float(pts) * self._tb
        return int(round(t * self._fps))

    def decode_range(self, start: int, count: int) -> list[np.ndarray]:
        start = int(start)
        count = int(count)
        if count <= 0:
            return []
        end = start + count
        if self._gen is None:
            self._open_at(start)
        elif start < self._next_idx or start > self._next_idx + self._gap_skip_limit:
            self._open_at(start)
        out: dict[int, np.ndarray] = {}
        if self._peek is not None:
            pidx, pframe = self._peek
            self._peek = None
            if pidx > start:
                self._open_at(start)
            elif pidx == start:
                out[pidx] = pframe.to_ndarray(format="rgb24")
            # pidx < start: discard stale lookahead frame
        while len(out) < count:
            try:
                frame = next(self._gen)
            except StopIteration:
                break
            except Exception:
                self.close()
                raise
            idx = self._frame_index(frame)
            if idx is None:
                continue
            if idx < start:
                continue
            if idx >= end:
                self._peek = (idx, frame)
                break
            if idx not in out:
                out[idx] = frame.to_ndarray(format="rgb24")
        if len(out) != count:
            raise ValueError(
                f"Decoded only {len(out)}/{count} frames for range start={start} (fps={self._fps})"
            )
        self._next_idx = end
        return [out[i] for i in range(start, end)]


def _decode_frame_range(
    video_bytes: bytes, start: int, count: int, *, thread_count: int = 1
) -> list[np.ndarray]:
    """Decode contiguous frame indices ``[start, start+count)`` from H.264 bytes.

    Decode workers are process-parallel across 32 spawn processes, so each
    PyAV/libavcodec context is pinned to a single thread to avoid 32 x auto
    thread oversubscription on 80-core nodes (and context-switch thrash).
    """
    decoder = _SequentialVideoDecoder(video_bytes, thread_count=thread_count)
    try:
        return decoder.decode_range(start, count)
    finally:
        decoder.close()


def _resize_chw(rgb: np.ndarray, canvas_hw: tuple[int, int]) -> np.ndarray:
    dst_h, dst_w = int(canvas_hw[0]), int(canvas_hw[1])
    src_h, src_w = rgb.shape[:2]
    if (src_w, src_h) != (dst_w, dst_h):
        interp = cv2.INTER_AREA if (dst_w <= src_w and dst_h <= src_h) else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (dst_w, dst_h), interpolation=interp)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def _read_h5_video_bytes(path: Path, dataset: str) -> bytes:
    """Read a contiguous H.264 byte blob from HDF5 without an extra ndarray copy."""
    with h5py.File(path, "r") as h5:
        ds = h5[dataset]
        try:
            if ds.chunks is None and ds.compression is None:
                offset = ds.id.get_offset()
                nbytes = int(ds.size) * int(ds.dtype.itemsize)
                if offset is not None and nbytes > 0:
                    with open(path, "rb") as fh:
                        fh.seek(int(offset))
                        data = fh.read(nbytes)
                    if len(data) == nbytes:
                        return data
        except Exception:  # noqa: BLE001
            pass
        return ds[()].tobytes()


class _FileBytesLRU:
    """Worker-local bounded LRU of HDF5 video blob bytes (avoids re-reading disk)."""

    def __init__(self, budget_bytes: int) -> None:
        self.budget = max(0, int(budget_bytes))
        self._items: OrderedDict[str, bytes] = OrderedDict()
        self._bytes = 0

    def get(self, key: str) -> bytes | None:
        if self.budget <= 0:
            return None
        data = self._items.get(key)
        if data is None:
            return None
        self._items.move_to_end(key)
        return data

    def put(self, key: str, data: bytes) -> None:
        if self.budget <= 0 or len(data) > self.budget:
            return
        old = self._items.pop(key, None)
        if old is not None:
            self._bytes -= len(old)
        self._items[key] = data
        self._bytes += len(data)
        while self._bytes > self.budget and self._items:
            _, evicted = self._items.popitem(last=False)
            self._bytes -= len(evicted)


def _worker_process(
    jobs,
    results,
    descriptor: dict[str, Any],
    cache_dir: str,
    canvas_hw: tuple[int, int],
    stop,
    parent_pid: int,
    cache_bytes: int = 0,
    decode_threads: int = 1,
) -> None:
    """Spawned decode worker: reads HDF5 video bytes, decodes a contiguous window."""
    cv2.setNumThreads(1)
    lq_mem = np.memmap(
        descriptor["lq_path"], dtype=np.uint8, mode="r+", shape=tuple(descriptor["img_shape"])
    )
    hq_mem = np.memmap(
        descriptor["hq_path"], dtype=np.uint8, mode="r+", shape=tuple(descriptor["img_shape"])
    )
    cache_root = Path(cache_dir)
    file_cache = _FileBytesLRU(int(cache_bytes))
    decoders: OrderedDict[str, _SequentialVideoDecoder] = OrderedDict()
    max_decoders = 2

    def _close_decoders() -> None:
        for dec in decoders.values():
            dec.close()
        decoders.clear()

    def _decode_file_video(
        key: str,
        path: Path,
        dataset: str,
        window_start: int,
        window_count: int,
    ) -> list[np.ndarray]:
        dec = decoders.get(key)
        if dec is not None:
            decoders.move_to_end(key)
            return dec.decode_range(window_start, window_count)
        data = file_cache.get(key)
        if data is None:
            data = _read_h5_video_bytes(path, dataset)
            file_cache.put(key, data)
        dec = _SequentialVideoDecoder(data, thread_count=int(decode_threads))
        decoders[key] = dec
        while len(decoders) > max_decoders:
            _, old = decoders.popitem(last=False)
            old.close()
        return dec.decode_range(window_start, window_count)

    while not stop.is_set() and os.getppid() == parent_pid:
        try:
            item = jobs.get(timeout=0.5)
        except queue.Empty:
            continue
        if item is None:
            _close_decoders()
            return
        slots, scene_id, level, start, count = item
        error: str | None = None
        try:
            if len(slots) != int(count):
                raise ValueError(f"slot/frame count mismatch: {len(slots)} vs {count}")
            render_path = cache_root / scene_id / LEVEL_FILES[int(level)]
            gt_path = cache_root / scene_id / GT_FILE
            frames = _decode_file_video(
                str(render_path), render_path, "render_video", int(start), int(count)
            )
            for slot, rgb in zip(slots, frames):
                lq_mem[slot] = _resize_chw(rgb, canvas_hw)
            del frames
            gt_frames = _decode_file_video(
                str(gt_path), gt_path, "gt_video", int(start), int(count)
            )
            for slot, rgb in zip(slots, gt_frames):
                hq_mem[slot] = _resize_chw(rgb, canvas_hw)
            del gt_frames
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            _close_decoders()
        results.put((list(slots), error))
    _close_decoders()


class DecodedSharedReader:
    """Rank-local read-only view of the node shared-memory decoded uint8 ring buffer."""

    def __init__(self, descriptor: dict[str, Any]) -> None:
        self.descriptor = descriptor
        self.lq = np.memmap(
            descriptor["lq_path"], dtype=np.uint8, mode="r", shape=tuple(descriptor["img_shape"])
        )
        self.hq = np.memmap(
            descriptor["hq_path"], dtype=np.uint8, mode="r", shape=tuple(descriptor["img_shape"])
        )

    def copy_into(self, slots: Sequence[int], lq_dst: np.ndarray, hq_dst: np.ndarray) -> None:
        for i, slot in enumerate(slots):
            np.copyto(lq_dst[i], self.lq[slot])
            np.copyto(hq_dst[i], self.hq[slot])

    def close(self) -> None:
        for arr in (self.lq, self.hq):
            try:
                arr._mmap.close()
            except Exception:  # noqa: BLE001
                pass


def _valid_meta_record(rec: Any) -> bool:
    if not isinstance(rec, dict):
        return False
    levels = rec.get("levels")
    if not isinstance(levels, dict):
        return False
    values: list[int] = []
    for lvl in LEVELS:
        raw = levels.get(str(lvl), levels.get(lvl))
        try:
            n = int(raw)
        except (TypeError, ValueError):
            return False
        if n <= 0:
            return False
        values.append(n)
    try:
        n_gt = int(rec.get("gt", rec.get("n_gt_frames")))
    except (TypeError, ValueError):
        return False
    return n_gt > 0 and n_gt >= max(values)


def _load_valid_full_meta(cache_dir: str | Path, assets) -> dict | None:
    meta_path = Path(cache_dir) / META_FILENAME
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(meta, dict):
        return None
    if meta.get("inventory_sha256") != assets.inventory_sha256:
        return None
    if meta.get("split_sha256") != assets.split_sha256:
        return None
    scenes = meta.get("scenes")
    if not isinstance(scenes, dict) or set(scenes) != set(assets.train):
        return None
    if not all(_valid_meta_record(rec) for rec in scenes.values()):
        return None
    return meta


def _dynamic_meta_payload(assets, records: dict[str, dict]) -> dict:
    scenes = {
        sid: {
            "levels": {str(lvl): int(rec["levels"][str(lvl)]) for lvl in LEVELS},
            "gt": int(rec.get("gt", rec.get("n_gt_frames"))),
        }
        for sid, rec in records.items()
    }
    return {
        "schema": "dl3dv-h5-progressive-v1",
        "inventory_sha256": assets.inventory_sha256,
        "split_sha256": assets.split_sha256,
        "levels": [str(lvl) for lvl in LEVELS],
        "scene_count": len(scenes),
        "total_pairs": int(sum(sum(rec["levels"].values()) for rec in scenes.values())),
        "scenes": scenes,
    }


class NodeDL3DVStream:
    """Node-coordinator shared-RAM streaming reservoir over local DL3DV HDF5 files."""

    def __init__(
        self,
        *,
        split: str = "train",
        resolution: int | Sequence[int] = (480, 832),
        cache_root: str | Path = DEFAULT_CACHE_ROOT,
        inventory_path: str | Path = DEFAULT_INVENTORY_PATH,
        split_path: str | Path = DEFAULT_SPLIT_PATH,
        difix_scenes_path: str | Path = DEFAULT_DIFIX_SCENES_PATH,
        assets_dir: str | Path = DEFAULT_ASSETS_DIR,
        level_weights: Sequence[float] | dict | None = None,
        pool_size: int = 2048,
        min_ready_pairs: int = 256,
        num_worker_procs: int = 32,
        frames_per_window: int = 16,
        allow_reuse: bool = True,
        seed: int = 42,
        node_rank: int = 0,
        scene_ids: Sequence[str] | None = None,
        cache_dir: str | Path | None = None,
        allow_symlink: bool = False,
        worker_cache_mb: int = 512,
        locality_burst: int = 4,
        decode_threads: int = 2,
    ) -> None:
        if str(split) != "train":
            raise ValueError(f"NodeDL3DVStream only supports the frozen train split, got {split!r}")
        self.assets = load_dl3dv_assets(
            assets_dir,
            inventory_path=inventory_path,
            split_path=split_path,
            difix_scenes_path=difix_scenes_path,
            verify_hashes=True,
        )
        if cache_dir is None:
            self.cache_dir = cache_snapshot_dir(
                cache_root,
                inventory_path=inventory_path,
                split_path=split_path,
                assets_dir=assets_dir,
            )
        else:
            self.cache_dir = Path(cache_dir)
        if not self.cache_dir.is_dir():
            raise FileNotFoundError(
                f"DL3DV local cache directory missing: {self.cache_dir}. "
                "Run `python -m pixelfixer.dl3dv_cache --cache-root ...` first."
            )

        self._meta_lock = threading.RLock()
        self.progressive = False
        self._full_meta_ready = False
        self._ready_fp: tuple[int, int, int] | None = None
        self._last_meta_refresh = 0.0
        self._last_ready_count_logged = -1
        if scene_ids is not None:
            scenes = sorted(set(str(s) for s in scene_ids))
            missing = [s for s in scenes if s not in set(self.assets.train)]
            if missing:
                raise ValueError(f"Requested scenes outside the frozen train split: {missing[:5]}")
            assert_no_dl3dv_leakage(scenes, self.assets)
            meta = build_local_meta(
                self.cache_dir,
                self.assets,
                scene_ids=scenes,
                verify_sizes=False,
                allow_symlink=allow_symlink,
                write=False,
                workers=min(8, max(1, len(scenes))),
            )
            self._full_meta_ready = True
        else:
            full_meta = None
            marker_exists = (self.cache_dir / READY_FILENAME).is_file()
            ready_file_exists = (self.cache_dir / READY_SCENES_FILENAME).is_file()
            meta_file_exists = (self.cache_dir / META_FILENAME).is_file()
            if marker_exists:
                full_meta = _load_valid_full_meta(self.cache_dir, self.assets)
            elif meta_file_exists and not ready_file_exists:
                # Legacy full-cache snapshots written before progressive readiness existed.
                full_meta = _load_valid_full_meta(self.cache_dir, self.assets)
            if full_meta is not None:
                meta = full_meta
                scenes = sorted(meta["scenes"].keys())
                self._full_meta_ready = True
            else:
                # Progressive staging: sample only from currently verified ready scenes,
                # refreshing ready_scenes.jsonl (or full meta) periodically in the producer.
                self.progressive = True
                records = read_ready_scenes(self.cache_dir, self.assets)
                meta = _dynamic_meta_payload(self.assets, records)
                scenes = sorted(records.keys())
                self._ready_fp = ready_scenes_fingerprint(self.cache_dir)
                print(
                    f"[dl3dv_stream] progressive mode: {len(scenes)} ready scenes loaded from "
                    f"{self.cache_dir / READY_SCENES_FILENAME}",
                    flush=True,
                )
        assert_no_dl3dv_leakage(scenes, self.assets)
        self.meta = meta
        self.scenes = list(scenes)

        self.levels = tuple(LEVELS)
        if level_weights is None:
            weights = [1.0, 1.0, 1.0, 1.0]
        elif isinstance(level_weights, dict):
            weights = [float(level_weights.get(str(lv), level_weights.get(lv, 0.0))) for lv in self.levels]
        else:
            weights = [float(w) for w in level_weights]
        if len(weights) != len(self.levels):
            raise ValueError(f"level_weights must have {len(self.levels)} entries, got {len(weights)}")
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError(f"Invalid level_weights: {weights}")
        self.level_weights = weights

        self.canvas_hw = normalize_canvas_hw(resolution)
        self.pool_size = max(int(pool_size), 2)
        self.node_batch = 64
        self.lease_capacity = 256
        self.total_slots = self.pool_size + self.lease_capacity
        self.min_ready_pairs = min(self.pool_size, max(1, int(min_ready_pairs)))
        self.num_worker_procs = max(1, int(num_worker_procs))
        self.frames_per_window = max(1, int(frames_per_window))
        self.worker_cache_mb = max(0, int(worker_cache_mb))
        self.locality_burst = max(1, int(locality_burst))
        self.decode_threads = max(1, int(decode_threads))
        self.allow_reuse = bool(allow_reuse)
        self.seed = int(seed)
        self.node_rank = int(node_rank)

        dst_h, dst_w = self.canvas_hw
        img_shape = (self.total_slots, 3, dst_h, dst_w)
        img_bytes = int(np.prod(img_shape))
        total_bytes = img_bytes * 2
        self.ram_bytes = total_bytes
        base_dir = "/dev/shm"
        try:
            shm_free = shutil.disk_usage("/dev/shm").free
            if shm_free < total_bytes + (2 << 30):
                base_dir = "/tmp"
        except OSError:
            base_dir = "/tmp"
        self.memory_dir = tempfile.mkdtemp(prefix="pixelfixer-dl3dv-", dir=base_dir)
        lq_path = str(Path(self.memory_dir) / "lq.u8")
        hq_path = str(Path(self.memory_dir) / "hq.u8")
        for p, nbytes in ((lq_path, img_bytes), (hq_path, img_bytes)):
            with open(p, "wb") as handle:
                os.posix_fallocate(handle.fileno(), 0, nbytes)
        self.descriptor = {
            "lq_path": lq_path,
            "hq_path": hq_path,
            "img_shape": img_shape,
            "canvas_hw": self.canvas_hw,
            "base_dir": base_dir,
            "ram_bytes": total_bytes,
        }

        self.cv = threading.Condition(threading.RLock())
        self.closed = False
        self.error: Exception | None = None
        self.free_slots: deque[int] = deque(range(self.total_slots))
        self.inflight: dict[int, dict[str, Any]] = {}
        self.fresh_queue: deque[int] = deque()
        self.ready_slots: dict[int, dict[str, Any]] = {}
        self.reuse_slots: list[int] = []
        self.leased_slots: set[int] = set()
        self._seq = 0
        self._inflight_tasks = 0
        reserve_slots = max(64, min(self.min_ready_pairs, self.pool_size))
        max_tasks_by_slots = max(1, (self.total_slots - reserve_slots) // max(1, self.frames_per_window))
        desired_inflight = self.num_worker_procs * self.locality_burst * 2
        self.inflight_limit = max(1, min(desired_inflight, max_tasks_by_slots))
        self.completed_pairs = 0
        self.failed_pairs = 0
        self.total_acquired = 0
        self.total_fresh_acquired = 0
        self._consecutive_failures = 0
        self._last_error_msg: str | None = None
        self._start_time = time.perf_counter()
        self._acq_rng = random.Random(self.seed + 1337 + self.node_rank)
        self._sampler = self._iter_windows()
        self._pending_window: tuple[str, int, int, int] | None = None
        self._max_consecutive_failures = 40
        self._route_key: tuple[str, int] | None = None
        self._route_worker = -1

        ctx = mp.get_context("spawn")
        self.stop = ctx.Event()
        self.job_queues = [ctx.Queue() for _ in range(self.num_worker_procs)]
        self.results = ctx.Queue()
        self.workers: list[mp.Process] = []
        self.collector: threading.Thread | None = None
        self.producer: threading.Thread | None = None
        cache_bytes = self.worker_cache_mb * (1 << 20)
        try:
            for worker_idx in range(self.num_worker_procs):
                p = ctx.Process(
                    target=_worker_process,
                    args=(
                        self.job_queues[worker_idx],
                        self.results,
                        self.descriptor,
                        str(self.cache_dir),
                        self.canvas_hw,
                        self.stop,
                        os.getpid(),
                        cache_bytes,
                        self.decode_threads,
                    ),
                    daemon=True,
                )
                p.start()
                self.workers.append(p)
            self.collector = threading.Thread(target=self._collect_loop, name="dl3dv-collector", daemon=True)
            self.collector.start()
            self.producer = threading.Thread(target=self._produce_loop, name="dl3dv-producer", daemon=True)
            self.producer.start()
            self._wait_warmup()
        except BaseException:
            self.close()
            raise

    # -- progressive readiness -------------------------------------------
    def _refresh_ready_meta(self, *, min_interval: float = 1.0) -> bool:
        """Reload progressive ready scenes / full meta if changed (never blocks on staging)."""
        if not self.progressive:
            return False
        now = time.monotonic()
        if self._last_meta_refresh and (now - self._last_meta_refresh) < min_interval:
            return False
        self._last_meta_refresh = now
        if (self.cache_dir / READY_FILENAME).is_file():
            full_meta = _load_valid_full_meta(self.cache_dir, self.assets)
            if full_meta is not None:
                with self._meta_lock:
                    self.meta = full_meta
                    self.scenes = sorted(full_meta["scenes"].keys())
                    self.progressive = False
                    self._full_meta_ready = True
                    self._last_ready_count_logged = len(self.scenes)
                print(
                    f"[dl3dv_stream] full DL3DV cache ready: switched to all "
                    f"{len(self.scenes)} train scenes",
                    flush=True,
                )
                return True
        fp = ready_scenes_fingerprint(self.cache_dir)
        if fp == self._ready_fp:
            return False
        records = read_ready_scenes(self.cache_dir, self.assets)
        with self._meta_lock:
            if not self.progressive:
                return False
            self._ready_fp = fp
            self.meta = _dynamic_meta_payload(self.assets, records)
            self.scenes = sorted(records.keys())
            count = len(self.scenes)
        if count != self._last_ready_count_logged:
            self._last_ready_count_logged = count
            print(
                f"[dl3dv_stream] progressive ready_scenes={count}/{len(self.assets.train)}",
                flush=True,
            )
        return True

    def _meta_snapshot(self) -> tuple[list[str], dict[str, dict]]:
        with self._meta_lock:
            return list(self.scenes), self.meta["scenes"]

    # -- sampling ---------------------------------------------------------
    def _iter_windows(self):
        rng = random.Random(f"pixelfixer-dl3dv/{self.seed}/{self.node_rank}")
        levels = list(self.levels)
        total = float(sum(self.level_weights))
        equal_weights = len(set(self.level_weights)) == 1

        def _sample_level() -> int:
            u = rng.random() * total
            acc = 0.0
            chosen = levels[-1]
            for lv, w in zip(levels, self.level_weights):
                acc += w
                if u <= acc:
                    chosen = lv
                    break
            return int(chosen)

        while not self.closed:
            self._refresh_ready_meta()
            scenes, scenes_meta = self._meta_snapshot()
            if not scenes:
                # Progressive staging not ready yet: wait briefly without holding state locks.
                time.sleep(0.2)
                self._refresh_ready_meta(min_interval=0.2)
                continue
            if equal_weights:
                order = list(levels)
                rng.shuffle(order)
                round_levels = [int(lv) for lv in order]
            else:
                round_levels = [_sample_level() for _ in range(4)]
            for level in round_levels:
                if self.closed:
                    return
                self._refresh_ready_meta()
                scenes, scenes_meta = self._meta_snapshot()
                if not scenes:
                    break
                scene = rng.choice(scenes)
                info = scenes_meta.get(scene)
                if info is None:
                    continue
                try:
                    n_frames = int(info["levels"][str(level)])
                except (KeyError, TypeError, ValueError):
                    continue
                window_cap = min(self.frames_per_window, n_frames)
                if window_cap <= 0:
                    continue
                num_blocks = max(1, (n_frames + window_cap - 1) // window_cap)
                burst = min(self.locality_burst, num_blocks)
                base_block = rng.randrange(num_blocks)
                # Emit a short burst of contiguous, non-overlapping frame blocks for
                # the same (scene, level), pinned to one worker.  Every frame has an
                # equal marginal inclusion probability across uniform block starts,
                # while the worker's persistent decoder continues forward without
                # re-seeking to the preceding H.264 keyframe for each window.
                for k in range(burst):
                    if self.closed:
                        return
                    block = (base_block + k) % num_blocks
                    start = block * window_cap
                    count = min(window_cap, n_frames - start)
                    if count <= 0:
                        continue
                    yield scene, level, start, count

    # -- producer/collector ----------------------------------------------
    def _check_locked(self) -> None:
        if self.closed or self.error is not None:
            raise RuntimeError(f"NodeDL3DVStream failed/closed: {self.error}")
        dead = [p.exitcode for p in self.workers if p.exitcode is not None]
        if dead:
            raise RuntimeError(f"DL3DV decode worker exited unexpectedly: {dead}")

    def _evictable_slot_locked(self) -> int | None:
        if not self.reuse_slots:
            return None
        n = len(self.reuse_slots)
        best_idx = -1
        best_key = (-1, 1 << 62)
        probes = min(16, n)
        for _ in range(probes):
            idx = self._acq_rng.randrange(n)
            slot = self.reuse_slots[idx]
            if slot in self.leased_slots or slot not in self.ready_slots:
                continue
            rec = self.ready_slots[slot]
            key = (rec["use_count"], -rec["inserted_at"])
            if key > best_key:
                best_key = key
                best_idx = idx
        if best_idx < 0:
            return None
        slot = self.reuse_slots[best_idx]
        self.reuse_slots[best_idx] = self.reuse_slots[-1]
        self.reuse_slots.pop()
        del self.ready_slots[slot]
        return slot

    def _take_slots_locked(self, want: int) -> list[int]:
        slots: list[int] = []
        while len(slots) < want:
            if self.free_slots:
                slots.append(self.free_slots.popleft())
                continue
            if self.reuse_slots:
                slot = self._evictable_slot_locked()
                if slot is not None:
                    slots.append(slot)
                    continue
            break
        return slots

    def _route_worker_for(self, scene: str, level: int) -> int:
        """Pin consecutive windows of one (scene, level) burst to the same worker.

        New bursts rotate round-robin across workers so every worker stays busy
        and each burst benefits from the worker-local video byte LRU.
        """
        n = self.num_worker_procs
        if n <= 1:
            return 0
        key = (scene, int(level))
        if key != self._route_key:
            self._route_key = key
            self._route_worker = (self._route_worker + 1) % n
        return self._route_worker

    def _produce_loop(self) -> None:
        try:
            while True:
                window: tuple[str, int, int, int] | None = None
                with self.cv:
                    while (
                        not self.closed
                        and self.error is None
                        and self._inflight_tasks >= self.inflight_limit
                    ):
                        self.cv.wait(timeout=0.1)
                    if self.closed or self.error is not None:
                        return
                    if self._pending_window is not None:
                        window = self._pending_window
                        self._pending_window = None
                if window is None:
                    # Sample outside self.cv so progressive metadata refresh / staging
                    # waits never block collectors or acquire().
                    try:
                        window = next(self._sampler)
                    except StopIteration:
                        if self.closed:
                            return
                        continue
                scene, level, start, count = window
                task_desc = None
                slots: list[int] = []
                with self.cv:
                    if self.closed or self.error is not None:
                        return
                    slots = self._take_slots_locked(count)
                    if not slots:
                        # No slot available: wait and retry this same window.
                        self._pending_window = (scene, level, start, count)
                        self.cv.wait(timeout=0.1)
                        continue
                    if len(slots) < count:
                        self._pending_window = (
                            scene,
                            level,
                            start + len(slots),
                            count - len(slots),
                        )
                    task_desc = (scene, level, start, len(slots), slots)
                    for idx, slot in enumerate(slots):
                        frame_idx = start + idx
                        self.inflight[slot] = {
                            "slot": slot,
                            "scene_id": scene,
                            "level": str(level),
                            "frame_idx": frame_idx,
                            "lq_path": f"{scene}/{LEVEL_FILES[int(level)]}#{frame_idx}",
                            "gt_path": f"{scene}/{GT_FILE}#{frame_idx}",
                        }
                if task_desc is None:
                    continue
                scene, level, task_start, task_count, slots = task_desc
                worker_idx = self._route_worker_for(scene, int(level))
                with self.cv:
                    self._inflight_tasks += 1
                self.job_queues[worker_idx].put(
                    (slots, scene, int(level), int(task_start), int(task_count))
                )
        except Exception as exc:  # noqa: BLE001
            with self.cv:
                self.error = exc
                self.cv.notify_all()

    def _collect_loop(self) -> None:
        try:
            while not self.stop.is_set():
                try:
                    slots, error = self.results.get(timeout=0.5)
                except queue.Empty:
                    continue
                with self.cv:
                    self._inflight_tasks = max(0, self._inflight_tasks - 1)
                    if self.closed:
                        self.cv.notify_all()
                        continue
                    metas = [self.inflight.pop(s, None) for s in slots]
                    if error is not None:
                        self.failed_pairs += len(slots)
                        self._consecutive_failures += len(slots)
                        self._last_error_msg = str(error)
                        self.free_slots.extend(slots)
                        if self._consecutive_failures > self._max_consecutive_failures:
                            self.error = RuntimeError(
                                f"DL3DV decode failed {self._consecutive_failures} consecutive pairs: {error}"
                            )
                    else:
                        self._consecutive_failures = 0
                        self.completed_pairs += len(slots)
                        for slot, meta in zip(slots, metas):
                            if meta is None:
                                self.free_slots.append(slot)
                                continue
                            self._seq += 1
                            self.ready_slots[slot] = {
                                "use_count": 0,
                                "meta": meta,
                                "inserted_at": self._seq,
                            }
                            self.fresh_queue.append(slot)
                    self.cv.notify_all()
        except Exception as exc:  # noqa: BLE001
            with self.cv:
                self.error = exc
                self.cv.notify_all()

    def _wait_warmup(self) -> None:
        t0 = time.perf_counter()
        last_ready_log = 0
        last_time_log = t0
        deadline = time.monotonic() + 300.0
        with self.cv:
            while len(self.ready_slots) < self.min_ready_pairs:
                self._check_locked()
                ready = len(self.ready_slots)
                now = time.perf_counter()
                if ready - last_ready_log >= max(64, self.min_ready_pairs // 4) or now - last_time_log > 10:
                    dt = max(1e-3, now - t0)
                    print(
                        f"[dl3dv_stream] warmup {ready}/{self.min_ready_pairs} pairs "
                        f"({ready / dt:.1f} pairs/s, failed={self.failed_pairs}"
                        + (f", last_error={self._last_error_msg}" if self._last_error_msg else "")
                        + ")",
                        flush=True,
                    )
                    last_ready_log = ready
                    last_time_log = now
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"DL3DV stream warmup timed out after 300s "
                        f"(ready={ready}/{self.min_ready_pairs}, failed={self.failed_pairs})"
                    )
                self.cv.wait(timeout=0.5)
        dt = max(1e-3, time.perf_counter() - t0)
        print(
            f"[dl3dv_stream] READY: {len(self.ready_slots)}/{self.pool_size} pairs warmed in {dt:.1f}s "
            f"({len(self.ready_slots) / dt:.1f} pairs/s) | procs={self.num_worker_procs} "
            f"| shm={self.descriptor['base_dir']} ({self.ram_bytes / (1 << 30):.2f} GiB) "
            f"| scenes={len(self.scenes)}",
            flush=True,
        )

    def acquire(self, node_batch: int | None = None) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Lease ``node_batch`` ready pairs (fresh-first FIFO, reuse reservoir fallback)."""
        node_batch = int(self.node_batch if node_batch is None else node_batch)
        if node_batch <= 0:
            raise ValueError("node_batch must be positive")
        deadline = time.monotonic() + 300.0
        with self.cv:
            while True:
                self._check_locked()
                avail_fresh = len(self.fresh_queue)
                if self.allow_reuse:
                    can_serve = (len(self.ready_slots) - len(self.leased_slots)) >= node_batch
                else:
                    can_serve = avail_fresh >= node_batch
                if can_serve:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"DL3DV stream acquire timed out (fresh={avail_fresh}, "
                        f"ready={len(self.ready_slots)}, leased={len(self.leased_slots)}, "
                        f"failed={self.failed_pairs})"
                    )
                self.cv.wait(timeout=0.5)

            selected: list[int] = []
            fresh_taken = 0
            while len(selected) < node_batch and self.fresh_queue:
                slot = self.fresh_queue.popleft()
                if slot in self.ready_slots and slot not in self.leased_slots:
                    self.leased_slots.add(slot)
                    selected.append(slot)
                    fresh_taken += 1
            need = node_batch - len(selected)
            if need > 0 and self.allow_reuse:
                n_reuse = len(self.reuse_slots)
                if n_reuse:
                    cand_idx: set[int] = set()
                    cand_count = min(n_reuse, max(need * 3, 64))
                    if cand_count >= n_reuse:
                        candidates = range(n_reuse)
                    else:
                        while len(cand_idx) < cand_count:
                            cand_idx.add(self._acq_rng.randrange(n_reuse))
                        candidates = cand_idx
                    cands: list[tuple[int, int]] = []
                    for idx in candidates:
                        s = self.reuse_slots[idx]
                        if s not in self.leased_slots and s in self.ready_slots:
                            cands.append((self.ready_slots[s]["use_count"], idx))
                    cands.sort(key=lambda item: item[0])
                    for _, idx in cands[:need]:
                        s = self.reuse_slots[idx]
                        self.leased_slots.add(s)
                        selected.append(s)
                if len(selected) < node_batch:
                    for s in self.reuse_slots:
                        if s not in self.leased_slots and s in self.ready_slots:
                            self.leased_slots.add(s)
                            selected.append(s)
                            if len(selected) == node_batch:
                                break
            if len(selected) < node_batch:
                raise RuntimeError(
                    f"DL3DV stream could not lease {node_batch} slots (got {len(selected)}; "
                    f"ready={len(self.ready_slots)}, leased={len(self.leased_slots)})"
                )
            self.total_acquired += node_batch
            self.total_fresh_acquired += fresh_taken
            rows = [{"slot": s, **self.ready_slots[s]["meta"]} for s in selected]
            dt = max(1e-3, time.perf_counter() - self._start_time)
            snap = {
                "batch_fresh_ratio": fresh_taken / float(node_batch),
                "cum_fresh_ratio": self.total_fresh_acquired / float(max(1, self.total_acquired)),
                "oss_pairs_per_sec": self.completed_pairs / dt,
                "ready_fresh": float(len(self.fresh_queue)),
                "pool_filled": float(len(self.ready_slots)),
                "completed_pairs": float(self.completed_pairs),
                "failed_pairs": float(self.failed_pairs),
            }
            self.cv.notify_all()
            return rows, snap

    def release(self, slots: Sequence[int]) -> None:
        with self.cv:
            if self.closed:
                return
            for slot in slots:
                self.leased_slots.discard(slot)
                rec = self.ready_slots.get(slot)
                if rec is None:
                    continue
                was_fresh = rec["use_count"] == 0
                rec["use_count"] += 1
                if not self.allow_reuse:
                    del self.ready_slots[slot]
                    self.free_slots.append(slot)
                elif was_fresh:
                    self.reuse_slots.append(slot)
            self.cv.notify_all()

    def close(self) -> None:
        with self.cv:
            if self.closed:
                return
            self.closed = True
            self.cv.notify_all()
        self.stop.set()
        for q in self.job_queues:
            for _ in range(2):
                try:
                    q.put_nowait(None)
                except Exception:  # noqa: BLE001
                    break
        if self.producer is not None:
            self.producer.join(timeout=5)
        deadline = time.monotonic() + 10.0
        for p in self.workers:
            p.join(timeout=max(0.0, deadline - time.monotonic()))
        for p in self.workers:
            if p.is_alive():
                p.terminate()
                p.join(timeout=2)
            if p.is_alive():
                p.kill()
                p.join()
        if self.collector is not None:
            self.collector.join(timeout=3)
        for ch in (*self.job_queues, self.results):
            try:
                ch.cancel_join_thread()
                ch.close()
            except Exception:  # noqa: BLE001
                pass
        if self.memory_dir and Path(self.memory_dir).exists():
            shutil.rmtree(self.memory_dir, ignore_errors=True)


class NodeDL3DVDataLoader:
    """Per-rank async pinned+H2D prefetch wrapper over :class:`NodeDL3DVStream`.

    Do NOT pass this object to ``accelerator.prepare()``.  It owns an isolated
    CPU Gloo node group and an async CUDA copy stream, yielding GPU-resident
    batches directly.
    """

    def __init__(
        self,
        *,
        accelerator,
        local_batch_size: int,
        resolution: int | Sequence[int] = (480, 832),
        preprocess_mode: str = "resize",
        hflip_prob: float = 0.5,
        split: str = "train",
        cache_root: str | Path = DEFAULT_CACHE_ROOT,
        inventory_path: str | Path = DEFAULT_INVENTORY_PATH,
        split_path: str | Path = DEFAULT_SPLIT_PATH,
        difix_scenes_path: str | Path = DEFAULT_DIFIX_SCENES_PATH,
        level_weights=None,
        pool_size: int = 2048,
        min_ready_pairs: int = 256,
        num_worker_procs: int = 32,
        frames_per_window: int = 16,
        seed: int = 42,
        max_steps: int = 0,
        assets_dir: str | Path = DEFAULT_ASSETS_DIR,
        allow_reuse: bool = True,
        scene_ids: Sequence[str] | None = None,
        cache_dir: str | Path | None = None,
        allow_symlink: bool = False,
        worker_cache_mb: int = 512,
        locality_burst: int = 4,
        decode_threads: int = 2,
    ) -> None:
        if str(preprocess_mode) != "resize":
            raise ValueError(f"dl3dv_h5_stream supports only preprocess_mode='resize', got {preprocess_mode!r}")
        if str(split) != "train":
            raise ValueError(f"NodeDL3DVDataLoader only supports split='train', got {split!r}")
        if cache_dir is None:
            assert_local_path(cache_root)
        self.device = accelerator.device
        self.rank = accelerator.process_index
        self.world = accelerator.num_processes
        self.local = accelerator.local_process_index
        self.local_world = int(os.environ.get("LOCAL_WORLD_SIZE", self.world))
        self.node = self.rank // self.local_world
        self.local_batch_size = int(local_batch_size)
        self.node_batch = self.local_world * self.local_batch_size
        self.canvas_hw = normalize_canvas_hw(resolution)
        self.preprocess_mode = str(preprocess_mode)
        self.hflip_prob = float(hflip_prob) if str(split) == "train" else 0.0
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self._stream_kwargs = dict(
            split=split,
            resolution=self.canvas_hw,
            cache_root=str(cache_root),
            inventory_path=str(inventory_path),
            split_path=str(split_path),
            difix_scenes_path=str(difix_scenes_path),
            assets_dir=str(assets_dir),
            level_weights=level_weights,
            pool_size=int(pool_size),
            min_ready_pairs=int(min_ready_pairs),
            num_worker_procs=int(num_worker_procs),
            frames_per_window=int(frames_per_window),
            allow_reuse=bool(allow_reuse),
            seed=self.seed,
            node_rank=self.node,
            scene_ids=scene_ids,
            cache_dir=None if cache_dir is None else str(cache_dir),
            allow_symlink=bool(allow_symlink),
            worker_cache_mb=int(worker_cache_mb),
            locality_burst=int(locality_burst),
            decode_threads=int(decode_threads),
        )
        self.node_group = None
        self.stream: NodeDL3DVStream | None = None
        self.prefetch_thread: threading.Thread | None = None
        self.cancel = threading.Event()
        self.ready: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=2)
        self.last_stats: dict[str, float] = {}

    def _broadcast(self, action):
        payload = [None]
        if self.local == 0:
            try:
                payload[0] = (True, action())
            except Exception as exc:  # noqa: BLE001
                payload[0] = (False, f"{type(exc).__name__}: {exc}")
        if self.world > 1:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.broadcast_object_list(payload, src=self.node * self.local_world, group=self.node_group)
        ok, val = payload[0]
        if not ok:
            raise RuntimeError(f"DL3DV node coordinator error: {val}")
        return val

    def _put(self, item: tuple[bool, Any]) -> None:
        while not self.cancel.is_set():
            try:
                self.ready.put(item, timeout=0.5)
                return
            except queue.Full:
                continue

    def _prepare_batches(self) -> None:
        reader: DecodedSharedReader | None = None
        try:
            import torch

            is_cuda = self.device.type == "cuda"
            cuda_idx = self.device.index if self.device.index is not None else 0
            if is_cuda:
                torch.cuda.set_device(cuda_idx)
            copy_stream = torch.cuda.Stream(device=cuda_idx) if is_cuda else None
            flip_gen = torch.Generator(device=self.device if is_cuda else "cpu")
            flip_gen.manual_seed(self.seed + 7919 * (self.rank + 1))

            def _start():
                self.stream = NodeDL3DVStream(**self._stream_kwargs)
                return self.stream.descriptor

            descriptor = self._broadcast(_start)
            reader = DecodedSharedReader(descriptor)
            dst_h, dst_w = self.canvas_hw

            produced = 0
            while not self.cancel.is_set() and (self.max_steps <= 0 or produced < self.max_steps):
                produced += 1
                rows, stats = self._broadcast(
                    (lambda: self.stream.acquire(self.node_batch)) if self.local == 0 else (lambda: None)
                )
                if len(rows) != self.node_batch:
                    raise RuntimeError(f"Node coordinator returned {len(rows)} rows, expected {self.node_batch}")
                start = self.local * self.local_batch_size
                my_rows = rows[start : start + self.local_batch_size]
                my_slots = [r["slot"] for r in my_rows]

                lq_pin = torch.empty(
                    (self.local_batch_size, 3, dst_h, dst_w), dtype=torch.uint8, pin_memory=is_cuda
                )
                hq_pin = torch.empty(
                    (self.local_batch_size, 3, dst_h, dst_w), dtype=torch.uint8, pin_memory=is_cuda
                )
                try:
                    reader.copy_into(my_slots, lq_pin.numpy(), hq_pin.numpy())
                finally:
                    if self.world > 1:
                        import torch.distributed as dist

                        if dist.is_initialized():
                            dist.barrier(group=self.node_group)
                    all_slots = [r["slot"] for r in rows]
                    self._broadcast(
                        (lambda s=all_slots: self.stream.release(s)) if self.local == 0 else (lambda: None)
                    )

                if is_cuda:
                    assert copy_stream is not None
                    with torch.cuda.stream(copy_stream):
                        lq_gpu = lq_pin.to(self.device, non_blocking=True).to(torch.float32).mul_(1.0 / 127.5).sub_(1.0)
                        hq_gpu = hq_pin.to(self.device, non_blocking=True).to(torch.float32).mul_(1.0 / 127.5).sub_(1.0)
                        if self.hflip_prob > 0.0:
                            do_flip = (
                                torch.rand((self.local_batch_size,), generator=flip_gen, device=self.device)
                                < self.hflip_prob
                            )
                            if bool(do_flip.any()):
                                lq_gpu[do_flip] = torch.flip(lq_gpu[do_flip], dims=(-1,))
                                hq_gpu[do_flip] = torch.flip(hq_gpu[do_flip], dims=(-1,))
                    copy_stream.synchronize()
                else:
                    lq_gpu = lq_pin.to(torch.float32).mul_(1.0 / 127.5).sub_(1.0)
                    hq_gpu = hq_pin.to(torch.float32).mul_(1.0 / 127.5).sub_(1.0)
                    if self.hflip_prob > 0.0:
                        do_flip = (
                            torch.rand((self.local_batch_size,), generator=flip_gen) < self.hflip_prob
                        )
                        if bool(do_flip.any()):
                            lq_gpu[do_flip] = torch.flip(lq_gpu[do_flip], dims=(-1,))
                            hq_gpu[do_flip] = torch.flip(hq_gpu[do_flip], dims=(-1,))
                invalid_mask = torch.zeros(
                    (self.local_batch_size, 1, dst_h, dst_w),
                    dtype=torch.float32,
                    device=self.device,
                )
                content_rect = torch.tensor([[0, 0, dst_w, dst_h]], dtype=torch.int64).expand(
                    self.local_batch_size, 4
                )
                batch = {
                    "lq": lq_gpu,
                    "hq": hq_gpu,
                    "invalid_mask": invalid_mask,
                    "content_rect": content_rect,
                    "lq_path": [r["lq_path"] for r in my_rows],
                    "gt_path": [r["gt_path"] for r in my_rows],
                    "scene_id": [r["scene_id"] for r in my_rows],
                    "level": [r["level"] for r in my_rows],
                    "_dl3dv_stats": stats,
                }
                self._put((True, batch))
            self._put((True, None))
        except Exception as exc:  # noqa: BLE001
            self._put((False, exc))
        finally:
            if reader is not None:
                reader.close()

    def __iter__(self):
        import torch

        if self.prefetch_thread is not None:
            raise RuntimeError("NodeDL3DVDataLoader is already iterating")
        if self.node_group is None and self.world > 1:
            import torch.distributed as dist

            if dist.is_initialized():
                for first in range(0, self.world, self.local_world):
                    grp = dist.new_group(
                        list(range(first, first + self.local_world)),
                        backend="gloo",
                        timeout=timedelta(minutes=30),
                    )
                    if first == self.node * self.local_world:
                        self.node_group = grp
        self.cancel.clear()
        self.prefetch_thread = threading.Thread(
            target=self._prepare_batches, name=f"dl3dv-prefetch-r{self.rank}", daemon=True
        )
        self.prefetch_thread.start()
        try:
            while True:
                try:
                    ok, payload = self.ready.get(timeout=360.0)
                except queue.Empty:
                    alive = self.prefetch_thread.is_alive() if self.prefetch_thread is not None else False
                    raise RuntimeError(
                        f"NodeDL3DVDataLoader produced no batch in 360s (prefetch_alive={alive})"
                    )
                if not ok:
                    raise RuntimeError(f"NodeDL3DVDataLoader background failure: {payload}") from payload
                if payload is None:
                    break
                if self.device.type == "cuda":
                    current = torch.cuda.current_stream(self.device)
                    for key in ("lq", "hq", "invalid_mask"):
                        payload[key].record_stream(current)
                self.last_stats = payload.pop("_dl3dv_stats", {})
                yield payload
        finally:
            self.close()

    def close(self) -> None:
        self.cancel.set()
        while True:
            try:
                self.ready.get_nowait()
            except queue.Empty:
                break
        if self.prefetch_thread is not None:
            self.prefetch_thread.join(timeout=10)
            self.prefetch_thread = None
        if self.stream is not None:
            self.stream.close()
            self.stream = None
