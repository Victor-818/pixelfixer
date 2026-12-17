#!/usr/bin/env python3
"""Guarded single-shot UCP submitter for immutable PixFixer releases.

Default mode: OFFLINE PREFLIGHT ONLY (no auth, no network, no POST).
With --confirm: authenticates, checks duplicate custom_name via UCP API, re-signs
the authorized CSV URL IN MEMORY ONLY (never printed or written), records a
durable attempt.json BEFORE a single POST via ucp_client.submit_request, writes
result.json, and verifies the returned job id/status. Never retries the POST.
"""

from __future__ import annotations

import argparse
import configparser
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import parse_qs, urlparse

PROJECT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT / ".ucp-train" / "tools"
DEFAULT_ATTEMPTS_ROOT = PROJECT / ".ucp-train" / "attempts"
EXPECTED_USER = "liz78@xiaopeng.com"


class Blocked(RuntimeError):
    pass


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise Blocked(msg)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: dict, *, exclusive: bool = False, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_WRONLY | (os.O_EXCL if exclusive else os.O_TRUNC)
    fd = os.open(path, flags, mode)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())


def _check_rel_path(base: Path, name: str) -> Path:
    p = Path(name)
    require(not p.is_absolute() and ".." not in p.parts, f"unsafe artifact path: {name}")
    target = base / p
    require(not target.is_symlink(), f"unsafe symlink in release: {name}")
    require(target.resolve().is_relative_to(base.resolve()), f"path escapes release: {name}")
    return target


def preflight(release: Path, attempts_root: Path) -> tuple[dict, dict, dict]:
    require(release.is_dir(), f"release directory missing: {release}")
    release = release.resolve(strict=True)
    require((release / "release-manifest.json").is_file(), "release-manifest.json missing")
    require((release / "payload.json").is_file(), "payload.json missing")
    require((release / "preview.json").is_file(), "preview.json missing")

    manifest = load_json(release / "release-manifest.json")
    require(isinstance(manifest, dict) and manifest, "invalid release-manifest.json")
    for name, expected in manifest.items():
        target = _check_rel_path(release, name)
        require(target.is_file(), f"missing release file: {name}")
        require(sha256_file(target) == expected, f"release-manifest hash mismatch: {name}")
    # Detect unlisted files (except the manifest itself)
    on_disk = {
        p.relative_to(release).as_posix()
        for p in release.rglob("*")
        if p.is_file() and p.name != "release-manifest.json"
    }
    extra = sorted(on_disk - set(manifest))
    require(not extra, f"unlisted files in release: {extra[:3]}")

    payload = load_json(release / "payload.json")
    preview = load_json(release / "preview.json")
    payload_sha = sha256_file(release / "payload.json")
    require(payload_sha == preview.get("payload_sha256"), "payload hash mismatch vs preview")
    require(manifest.get("payload.json") == payload_sha, "payload hash mismatch vs release manifest")

    source_dir = release / "source"
    require(source_dir.is_dir(), "release source/ missing")
    source_manifest_path = source_dir / "source-manifest.json"
    release_pins_path = source_dir / "release-sha256.json"
    node_entry = source_dir / "node_entry.sh"
    require(source_manifest_path.is_file(), "source-manifest.json missing")
    require(release_pins_path.is_file(), "release-sha256.json missing")
    require(node_entry.is_file(), "node_entry.sh missing")
    require(manifest.get("source/source-manifest.json") == sha256_file(source_manifest_path),
            "source-manifest pin mismatch")
    require(manifest.get("source/release-sha256.json") == sha256_file(release_pins_path),
            "release-sha256 pin mismatch")
    require(manifest.get("source/node_entry.sh") == sha256_file(node_entry),
            "node_entry pin mismatch")

    source_manifest = load_json(source_manifest_path)
    require(isinstance(source_manifest, dict) and source_manifest, "invalid source-manifest.json")
    for rel, expected in source_manifest.items():
        target = _check_rel_path(source_dir, rel)
        require(target.is_file(), f"missing source file: {rel}")
        require(sha256_file(target) == expected, f"source manifest hash mismatch: {rel}")

    pins = load_json(release_pins_path)
    require(pins.get("source_manifest_sha256") == sha256_file(source_manifest_path),
            "release-sha256 source_manifest_sha256 mismatch")
    require(pins.get("node_entry_sha256") == sha256_file(node_entry),
            "release-sha256 node_entry_sha256 mismatch")
    require(pins.get("tag") == release.name, "release-sha256 tag mismatch")

    entrypoint = preview.get("entrypoint_checks", {})
    require(isinstance(entrypoint, dict) and entrypoint, "missing entrypoint_checks")
    for name, expected in entrypoint.items():
        target = _check_rel_path(release, name)
        require(target.is_file() and sha256_file(target) == expected, f"entrypoint pin mismatch: {name}")

    # Read-only source permissions (node_entry executable 0555, all others 0444-like)
    for name in source_manifest:
        p = source_dir / name
        mode = p.stat().st_mode & 0o777
        require((mode & 0o222) == 0, f"source file is writable (not immutable): {name}")
    node_mode = node_entry.stat().st_mode & 0o777
    require((node_mode & 0o111) != 0 and (node_mode & 0o222) == 0,
            "node_entry.sh must be executable and read-only")

    name = payload.get("custom_name")
    require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]+", name), "invalid custom_name")
    require(name == preview.get("name") == release.name, "release/custom_name mismatch")
    require(Path(preview.get("release", "")).resolve() == release, "preview release path mismatch")

    require(payload.get("project_name") == "3dgsv2test", "project_name must be 3dgsv2test")
    require(payload.get("cluster") == "fuyao_ppu_infer", "cluster must be fuyao_ppu_infer")
    require(payload.get("queue") == "adc-infer-ucp", "queue must be adc-infer-ucp")
    require(payload.get("priority") == "normal", "priority must be normal")
    require(payload.get("application_type") == "batch_inference", "application_type mismatch")
    require(isinstance(payload.get("docker_image"), str) and payload["docker_image"], "docker_image missing")
    env = payload.get("env_json") or {}
    if isinstance(env, str):
        env = json.loads(env)
    require(env.get("AUTOSCALER_CUSTOM_ENTRYPOINT") == "true", "AUTOSCALER_CUSTOM_ENTRYPOINT must be true")

    res = payload.get("job_resource_request") or {}
    expect_res = {
        "cpu": 1,
        "cpu_storage": 100,
        "cpu_type": "2c16G",
        "gpu": 1,
        "gpu_type": "8g80c880G",
        "gpu_storage": 1000,
        "head_type": "10c80G",
    }
    for key, value in expect_res.items():
        require(res.get(key) == value, f"job_resource_request.{key} must be {value}")
    em = res.get("extra_metadata") or {}
    require(em.get("gpuNum") == 8 and em.get("cpuCores") == 2 and em.get("cpuMemRatio") == 8,
            "job_resource_request.extra_metadata mismatch")
    require(preview.get("resource") == res, "preview resource mismatch")
    require(preview.get("total_ppus") == 8, "total_ppus must be 8")
    procs = (payload.get("application_config") or {}).get("processors_config") or []
    gpu_procs = [p for p in procs if p.get("type") == "gpu"]
    require(bool(gpu_procs) and all(int(p.get("num_gpus", 0)) == 8 for p in gpu_procs),
            "gpu processor num_gpus must be 8")

    command = payload.get("job_command")
    require(isinstance(command, str) and 0 < len(command.encode("utf-8")) < 1000,
            "job_command must be <1000 bytes")
    for key in ("source/source-manifest.json", "source/release-sha256.json", "source/node_entry.sh"):
        require(entrypoint[key] in command, f"job_command unbound to {key}")
    require("node_entry.sh" in command and "os.execv" in command, "job_command missing execv bootstrap")

    dsc = payload.get("data_source_config") or {}
    if isinstance(dsc, str):
        dsc = json.loads(dsc)
    require(dsc.get("data_source_type") == "id", "data_source_type must be id")
    require(dsc.get("id_type") == "SENSOR_CLIP_RECORD_TYPE", "id_type mismatch")
    require(int(dsc.get("micro_batch_size", 0)) == 1 and int(dsc.get("dataset_request_num", 0)) == 1,
            "data_source_config batch fields mismatch")
    locator = str(dsc.get("ids_input", ""))
    parsed = urlparse(locator)
    require(parsed.scheme == "https" and parsed.hostname and not parsed.username, "invalid canonical CSV URL")
    require(not parsed.query and not parsed.fragment, "prepared payload must not contain a signed URL query")
    asset = preview.get("asset_source") or {}
    for field in ("resign_bucket", "resign_key", "resign_ttl_seconds", "oss_config_path", "canonical_url"):
        require(field in asset, f"asset_source missing {field}")
    require(asset["canonical_url"] == locator, "asset_source canonical_url mismatch")
    require(int(asset["resign_ttl_seconds"]) >= 86400, "resign_ttl_seconds too short")
    require(Path(asset["oss_config_path"]).is_file(), "asset_source oss_config_path missing")

    output = Path(preview["output"])
    require(output.is_absolute() and ".." not in output.parts, "output must be absolute")
    require(output.name == name, "output basename must equal tag")
    require(not output.exists() and not output.is_symlink(), "output root must be new and isolated")
    require(output != release and output != PROJECT, "unsafe output root")

    attempt_dir = attempts_root / name
    require(not (attempt_dir / "attempt.json").exists(), "prior attempt exists; reconcile read-only")
    require(not (attempt_dir / "result.json").exists(), "prior result exists; reconcile read-only")
    require(not (release / "attempt.json").exists() and not (release / "result.json").exists(),
            "release already has attempt/result records")
    if attempts_root.is_dir():
        for other in attempts_root.glob("*/attempt.json"):
            try:
                rec = load_json(other)
            except Exception:  # noqa: BLE001
                continue
            require(rec.get("name") != name, f"duplicate custom_name in attempts: {other}")
    return payload, preview, manifest


def _resign_authorized_csv(asset_source: dict) -> str:
    cfg_path = Path(asset_source["oss_config_path"])
    require(cfg_path.is_file(), "OSS config missing for CSV re-signing")
    cp = configparser.ConfigParser()
    try:
        cp.read(cfg_path, encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        raise Blocked("failed to parse OSS config") from exc
    sections = list(cp.sections())
    if "default" in cp:
        sec = cp["default"]
    elif "Credentials" in cp:
        sec = cp["Credentials"]
    elif sections:
        sec = cp[sections[0]]
    else:
        raise Blocked("OSS config has no section")
    lower = {k.lower(): v for k, v in sec.items()}
    ak = (lower.get("accesskeyid") or "").strip()
    sk = (lower.get("accesskeysecret") or "").strip()
    ep = (lower.get("endpoint") or "").strip()
    require(bool(ak and sk and ep), "OSS config missing required credentials/endpoint")
    try:
        import oss2  # lazy import so offline preflight does not need oss2

        bucket = oss2.Bucket(
            oss2.Auth(ak, sk), ep, asset_source["resign_bucket"], connect_timeout=15
        )
        require(bucket.object_exists(asset_source["resign_key"]),
                "authorized CSV object missing in OSS")
        url = bucket.sign_url(
            "GET", asset_source["resign_key"], int(asset_source["resign_ttl_seconds"])
        )
    except Blocked:
        raise
    except Exception as exc:  # noqa: BLE001
        raise Blocked(f"CSV signing/check failed ({type(exc).__name__})") from None
    if url.startswith("http://"):
        url = "https://" + url[len("http://"):]
    require(url.startswith("https://"), "signed URL must use https")
    return url


def _query_status_verified(api, job_id: int, expected_name: str, timeout: float, interval: float) -> dict:
    deadline = time.monotonic() + timeout
    last = {"verified": False, "status": None, "job_id": job_id}
    while True:
        try:
            job = api.query_ucp_job_basic(job_id)
            name = job.get("custom_name")
            status = job.get("status")
            last = {
                "verified": name == expected_name and bool(status),
                "job_id": int(job.get("id", job_id)) if str(job.get("id", job_id)).isdigit() else job_id,
                "custom_name": name,
                "status": status,
                "checked_at": _now(),
            }
            if last["verified"]:
                return last
        except Exception as exc:  # noqa: BLE001
            last = {"verified": False, "status": None, "error_type": type(exc).__name__, "checked_at": _now()}
        if time.monotonic() >= deadline:
            return last
        time.sleep(interval)


def main() -> int:
    parser = argparse.ArgumentParser(description="Guarded PixFixer UCP submitter")
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--confirm", action="store_true", help="Perform live submission (default: offline preflight)")
    parser.add_argument("--attempts-root", type=Path, default=DEFAULT_ATTEMPTS_ROOT)
    parser.add_argument("--expected-user", default=EXPECTED_USER)
    parser.add_argument("--verify-timeout", type=float, default=90.0)
    parser.add_argument("--poll-interval", type=float, default=3.0)
    args = parser.parse_args()

    release = args.release.resolve(strict=False)
    attempts_root = args.attempts_root.resolve(strict=False)
    try:
        body, preview, _manifest = preflight(release, attempts_root)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({
            "preflight": "FAILED",
            "submitted": False,
            "error_type": type(exc).__name__,
            "reason": str(exc) if isinstance(exc, Blocked) else "preflight error",
        }, indent=2, ensure_ascii=False))
        return 2

    summary = {
        "preflight": "PASSED",
        "submitted": False,
        "name": body["custom_name"],
        "release": str(release),
        "output": preview["output"],
        "topology": preview.get("topology"),
        "payload_sha256": preview["payload_sha256"],
    }
    if not args.confirm:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    state_dir = attempts_root / body["custom_name"]
    attempt_path = state_dir / "attempt.json"
    result_path = state_dir / "result.json"
    try:
        attempts_root.mkdir(parents=True, exist_ok=True)
        lock_path = attempts_root / ".submit.lock"
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise Blocked("another submission holds the submit lock") from exc

            sys.path.insert(0, str(TOOLS_DIR))
            import ucp_client as api  # lazy import; auth only on --confirm

            _, headers = api._session()
            require(headers.get("X-User") == args.expected_user,
                    "authenticated user mismatch")

            # Duplicate custom_name check via UCP API before POST
            matches = api.query_custom_name(body["custom_name"], headers=headers)
            require(not matches, f"Job name already exists: {body['custom_name']}")

            require(not attempt_path.exists(), "prior attempt exists; reconcile read-only")

            # Re-sign authorized CSV URL in memory ONLY (never log or persist)
            signed_url = _resign_authorized_csv(preview["asset_source"])
            submit_body = copy.deepcopy(body)
            dsc = submit_body["data_source_config"]
            if isinstance(dsc, str):
                dsc = json.loads(dsc)
            dsc["ids_input"] = signed_url
            submit_body["data_source_config"] = dsc

            # Durable attempt record BEFORE POST
            write_json(attempt_path, {
                "name": body["custom_name"],
                "release": str(release),
                "output": preview["output"],
                "payload_sha256": preview["payload_sha256"],
                "submitted_at": _now(),
                "expected_user": args.expected_user,
                "status": "POSTING",
            }, exclusive=True)

            try:
                response = api.submit_request(submit_body, headers=headers)
            except Exception as exc:  # noqa: BLE001
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
                write_json(result_path, {
                    "status": "UNKNOWN_ERROR",
                    "name": body["custom_name"],
                    "error_type": type(exc).__name__,
                    "http_status": status_code,
                    "do_not_retry": True,
                    "finished_at": _now(),
                })
                raise Blocked(
                    f"POST failed/unknown ({type(exc).__name__}); reconcile read-only, DO NOT retry"
                ) from None

            job_id = None
            if isinstance(response, int) and not isinstance(response, bool) and response > 0:
                job_id = response
            elif isinstance(response, dict):
                data = response.get("data")
                if isinstance(data, dict):
                    job_id = data.get("id") or data.get("job_id")
                elif isinstance(data, (int, str)):
                    job_id = data
                job_id = job_id or response.get("id")
            if isinstance(job_id, str) and job_id.isdigit():
                job_id = int(job_id)
            require(isinstance(job_id, int) and not isinstance(job_id, bool) and job_id > 0,
                    "create result has no exact job ID")

            verification = _query_status_verified(
                api, job_id, body["custom_name"], args.verify_timeout, args.poll_interval
            )
            result_obj = {
                "status": "SUBMITTED" if verification.get("verified") else "SUBMITTED_UNVERIFIED",
                "job_id": job_id,
                "name": body["custom_name"],
                "release": str(release),
                "output": preview["output"],
                "payload_sha256": preview["payload_sha256"],
                "submitted_at": _now(),
                "verification": verification,
            }
            write_json(result_path, result_obj)
            print(json.dumps({
                **summary,
                "submitted": True,
                "job_id": job_id,
                "verified": verification.get("verified", False),
                "status": verification.get("status"),
                "attempt": str(attempt_path),
                "result": str(result_path),
            }, indent=2, ensure_ascii=False))
            return 0 if verification.get("verified") else 4
        finally:
            os.close(lock_fd)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({
            **summary,
            "submitted": False,
            "blocked": True,
            "error_type": type(exc).__name__,
            "reason": str(exc) if isinstance(exc, Blocked) else "runtime error; details suppressed",
        }, indent=2, ensure_ascii=False))
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
