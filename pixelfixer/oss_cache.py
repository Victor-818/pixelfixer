"""Self-contained node-local bounded LRU OSS cache for SparseRecon assets.

Never writes OSS cache onto shared NFS/NAS storage; never logs OSS credentials.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import configparser
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import threading
import time
import uuid

import oss2


def _parse_oss_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("oss://"):
        raise ValueError(f"Expected oss:// URI, got {uri!r}")
    rest = uri[len("oss://") :]
    bucket_name, sep, key = rest.partition("/")
    if not bucket_name or not sep or not key:
        raise ValueError(f"Malformed OSS URI: {uri!r}")
    return bucket_name, key


def _load_oss_config(config_path: str | Path) -> tuple[str, str, str]:
    path = Path(config_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"OSS config not found: {path}")
    cp = configparser.ConfigParser()
    cp.read(path, encoding="utf-8")
    section = None
    for candidate in ("default", "Credentials", "credentials"):
        if cp.has_section(candidate):
            section = cp[candidate]
            break
    if section is None:
        raise ValueError(f"No [default] or [Credentials] section in {path}")
    ak = section.get("accesskeyid") or section.get("accessKeyID")
    sk = section.get("accesskeysecret") or section.get("accessKeySecret")
    endpoint = section.get("endpoint")
    if not ak or not sk or not endpoint:
        raise ValueError(f"Incomplete OSS credentials/endpoint in {path}")
    return ak.strip(), sk.strip(), endpoint.strip()


def _assert_not_shared_storage(cache_dir: Path) -> None:
    resolved = str(cache_dir.resolve())
    if resolved.startswith("/workspace/group_share"):
        raise ValueError(
            f"Refusing to place OSS download cache on shared storage: {resolved}. "
            "Use node-local disk (e.g. /tmp/pixelfixer_oss_cache)."
        )


class NodeLocalOSSCache:
    """Thread-safe bounded disk cache for direct OSS object GETs with SHA256 verification."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        config_path: str | Path | None = None,
        cache_gib: float = 64.0,
        reserve_gib: float = 16.0,
        retries: int = 4,
    ) -> None:
        self.root = Path(cache_dir).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        _assert_not_shared_storage(self.root)

        cfg = config_path or os.environ.get("OSS_CONFIG_SOURCE") or "/root/.ossutilconfig"
        ak, sk, endpoint = _load_oss_config(cfg)
        self._auth = oss2.Auth(ak, sk)
        self._endpoint = endpoint
        self._tls = threading.local()
        self._uri_locks_guard = threading.Lock()
        self._uri_locks: dict[str, threading.Lock] = {}
        self._evict_lock = threading.Lock()
        self._writes_since_evict = 0
        self._bytes_since_evict = 0
        self._last_evict_ts = 0.0

        self.budget_bytes = int(cache_gib * (1 << 30))
        self.reserve_bytes = int(reserve_gib * (1 << 30))
        self.retries = max(1, int(retries))
        self._stats_lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def stats(self) -> dict[str, float | int]:
        with self._stats_lock:
            hits, misses = self._hits, self._misses
        total = hits + misses
        return {
            "hits": hits,
            "misses": misses,
            "hit_rate": (hits / total) if total > 0 else 0.0,
        }

    def prefetch_many(
        self,
        items: list[tuple[str, str | None, bool]],
        *,
        max_workers: int = 8,
    ) -> dict[str, Path | None]:
        """Concurrently fetch a batch of (uri, expected_sha256, allow_missing) entries."""
        unique: dict[str, tuple[str | None, bool]] = {}
        for uri, sha, allow_missing in items:
            if uri not in unique:
                unique[uri] = (sha, allow_missing)
        if not unique:
            return {}
        if max_workers <= 1 or len(unique) <= 1:
            return {
                uri: self.fetch(uri, expected_sha256=sha, allow_missing=allow_missing)
                for uri, (sha, allow_missing) in unique.items()
            }

        def _one(kv):
            uri, (sha, allow_missing) = kv
            try:
                return uri, self.fetch(uri, expected_sha256=sha, allow_missing=allow_missing)
            except (OSError, ValueError):
                return uri, None

        with ThreadPoolExecutor(max_workers=min(max_workers, len(unique))) as pool:
            return dict(pool.map(_one, unique.items()))

    def _bucket(self, name: str) -> oss2.Bucket:
        buckets = getattr(self._tls, "buckets", None)
        if buckets is None:
            buckets = {}
            self._tls.buckets = buckets
        bucket = buckets.get(name)
        if bucket is None:
            bucket = oss2.Bucket(self._auth, self._endpoint, name, connect_timeout=15)
            buckets[name] = bucket
        return bucket

    def _uri_lock(self, key: str) -> threading.Lock:
        with self._uri_locks_guard:
            lock = self._uri_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._uri_locks[key] = lock
            return lock

    def _local_path(self, uri: str) -> Path:
        digest = hashlib.sha256(uri.encode("utf-8")).hexdigest()
        suffix = Path(uri).suffix
        return self.root / digest[:2] / digest[2:4] / f"{digest}{suffix}"

    def _maybe_evict(self, incoming_bytes: int = 0) -> None:
        now = time.monotonic()
        with self._evict_lock:
            self._writes_since_evict += 1
            self._bytes_since_evict += max(0, int(incoming_bytes))
            free = shutil.disk_usage(self.root).free
            low_disk = (free - incoming_bytes) < self.reserve_bytes
            periodic_due = (
                self._writes_since_evict >= 256
                or self._bytes_since_evict >= (1 << 30)
                or (now - self._last_evict_ts) >= 60.0
            )
            if not low_disk and not periodic_due:
                return
            self._writes_since_evict = 0
            self._bytes_since_evict = 0
            self._last_evict_ts = now

            lock_path = self.root / ".evict.lock"
            with lock_path.open("w") as lf:
                try:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return
                try:
                    entries: list[tuple[float, int, Path]] = []
                    total = 0
                    for path in self.root.rglob("*"):
                        if not path.is_file() or path.name.endswith(".tmp") or path.name.startswith("."):
                            continue
                        try:
                            st = path.stat()
                        except FileNotFoundError:
                            continue
                        total += st.st_size
                        entries.append((st.st_atime, st.st_size, path))
                    if total + incoming_bytes <= self.budget_bytes and free - incoming_bytes >= self.reserve_bytes:
                        return
                    entries.sort(key=lambda item: item[0])
                    for _, size, path in entries:
                        if total + incoming_bytes <= int(self.budget_bytes * 0.85) and (
                            free - incoming_bytes >= self.reserve_bytes
                        ):
                            break
                        try:
                            path.unlink()
                            total -= size
                            free += size
                        except FileNotFoundError:
                            pass
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def fetch(
        self,
        uri: str,
        *,
        expected_sha256: str | None = None,
        allow_missing: bool = False,
    ) -> Path | None:
        target = self._local_path(uri)
        if target.is_file():
            with self._stats_lock:
                self._hits += 1
            try:
                os.utime(target, None)
            except OSError:
                pass
            return target

        lock = self._uri_lock(uri)
        with lock:
            if target.is_file():
                with self._stats_lock:
                    self._hits += 1
                return target
            with self._stats_lock:
                self._misses += 1
            target.parent.mkdir(parents=True, exist_ok=True)
            bucket_name, key = _parse_oss_uri(uri)
            bucket = self._bucket(bucket_name)

            last_exc: Exception | None = None
            for attempt in range(self.retries):
                tmp = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
                response = None
                try:
                    response = bucket.get_object(key)
                    size = int(getattr(response, "content_length", 0) or 0)
                    if size > 0:
                        self._maybe_evict(size)
                    hasher = hashlib.sha256()
                    written = 0
                    with tmp.open("wb") as out:
                        while True:
                            chunk = response.read(1 << 20)
                            if not chunk:
                                break
                            out.write(chunk)
                            hasher.update(chunk)
                            written += len(chunk)
                    if size > 0 and written != size:
                        raise OSError(f"Incomplete OSS read for {uri}: {written} != {size}")
                    actual_sha = hasher.hexdigest()
                    if expected_sha256 is not None and actual_sha != expected_sha256:
                        raise ValueError(
                            f"OSS SHA256 mismatch for {uri}: {actual_sha} != {expected_sha256}"
                        )
                    os.replace(tmp, target)
                    return target
                except oss2.exceptions.NoSuchKey:
                    if tmp.exists():
                        tmp.unlink(missing_ok=True)
                    if allow_missing:
                        return None
                    raise FileNotFoundError(f"OSS object not found: {uri}") from None
                except Exception as exc:
                    if tmp.exists():
                        tmp.unlink(missing_ok=True)
                    status = getattr(exc, "status", None)
                    if status == 404:
                        if allow_missing:
                            return None
                        raise FileNotFoundError(f"OSS object not found: {uri}") from None
                    if status in (401, 403):
                        raise PermissionError(f"OSS auth error ({status}) for {uri}") from None
                    if isinstance(exc, ValueError):
                        raise
                    last_exc = exc
                    if attempt + 1 < self.retries:
                        time.sleep(min(8.0, 1.5**attempt))
                finally:
                    if response is not None:
                        response.close()
            raise OSError(f"Failed to fetch {uri} after {self.retries} attempts") from last_exc
