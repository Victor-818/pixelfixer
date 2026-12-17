#!/usr/bin/env python3
"""UCP Ray driver: run the immutable PixFixer node_entry.sh on the 1x8 PPU Ray worker.

The UCP custom entrypoint starts on the Ray head pod (no GPU). This driver connects to
the job's Ray cluster, waits for the single GPU worker node with 8 PPU resources,
launches node_entry.sh there inside a GPU-pinned Ray actor, and live-tails its shared
log to stdout so platform logs and shared FS both show progress.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time


def main() -> int:
    if len(sys.argv) < 2:
        print("[ucp_driver] usage: ucp_ray_driver.py <release_source_dir>", file=sys.stderr, flush=True)
        return 2
    source_dir = Path(sys.argv[1]).resolve(strict=True)
    release_dir = source_dir.parent
    preview = json.loads((release_dir / "preview.json").read_text(encoding="utf-8"))
    out_root = Path(preview["output"])
    log_path = out_root.parent / (out_root.name + ".node_entry.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    platform_keys = (
        "BIFROST_JOB_NAME",
        "OSS_CONFIG_SOURCE",
        "TASK_ID",
        "JOB_ID",
        "POD_NAME",
        "NODE_NAME",
    )
    platform_env = {k: os.environ[k] for k in platform_keys if k in os.environ}
    print(
        f"[ucp_driver] connecting Ray for source={source_dir} out={out_root} log={log_path}",
        flush=True,
    )

    try:
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
    except Exception as exc:  # noqa: BLE001
        print(f"[ucp_driver] ERROR importing ray: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 3

    ray.init(address="auto", namespace="pixelfixer", log_to_driver=True)

    @ray.remote(num_gpus=8, num_cpus=1, max_restarts=0, max_task_retries=0)
    class PixFixerWorker:
        def run(self, source: str, log_file: str, extra_env: dict) -> int:
            import subprocess

            import ray as worker_ray

            env = dict(os.environ)
            env.update(extra_env)
            gpu_ids = worker_ray.get_gpu_ids()
            if gpu_ids:
                env["CUDA_VISIBLE_DEVICES"] = ",".join(str(int(g)) for g in gpu_ids)
            for key in (
                "RANK",
                "LOCAL_RANK",
                "WORLD_SIZE",
                "LOCAL_WORLD_SIZE",
                "NODE_RANK",
                "NNODES",
                "MASTER_ADDR",
                "MASTER_PORT",
                "NPROC_PER_NODE",
                "GPUS_PER_NODE",
            ):
                env.pop(key, None)
            print(
                f"[ucp_driver/worker] host={os.uname().nodename} gpu_ids={gpu_ids} "
                f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')}",
                flush=True,
            )
            log = Path(log_file)
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("ab", buffering=0) as stream:
                proc = subprocess.Popen(
                    ["bash", str(Path(source) / "node_entry.sh")],
                    cwd=str(source),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                return int(proc.wait())

    deadline = time.monotonic() + 1800.0
    gpu_node = None
    while time.monotonic() < deadline:
        alive = [n for n in ray.nodes() if n.get("Alive")]
        candidates = [n for n in alive if float((n.get("Resources") or {}).get("GPU", 0)) >= 8]
        if candidates:
            candidates.sort(key=lambda n: n.get("NodeID", ""))
            gpu_node = candidates[0]
            break
        summary = [
            (
                n.get("NodeID", "")[:8],
                (n.get("Resources") or {}).get("GPU", 0),
                (n.get("Resources") or {}).get("CPU", 0),
            )
            for n in alive
        ]
        print(f"[ucp_driver] waiting for 8xPPU worker node; alive_nodes={summary}", flush=True)
        time.sleep(5)
    if gpu_node is None:
        print("[ucp_driver] ERROR: timed out waiting for 8-gpu Ray node", file=sys.stderr, flush=True)
        ray.shutdown()
        return 4
    print(
        f"[ucp_driver] selected GPU node={gpu_node.get('NodeID')} resources={gpu_node.get('Resources')}",
        flush=True,
    )

    actor = PixFixerWorker.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(gpu_node["NodeID"], soft=False)
    ).remote()
    future = actor.run.remote(str(source_dir), str(log_path), platform_env)
    offset = 0
    last_heartbeat = time.monotonic()
    exit_code = None
    try:
        while exit_code is None:
            try:
                exit_code = int(ray.get(future, timeout=5))
                break
            except Exception as exc:  # noqa: BLE001
                if "Timeout" not in type(exc).__name__:
                    print(f"[ucp_driver] ERROR ray worker call failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                    exit_code = 5
                    break
            try:
                if log_path.is_file():
                    data = log_path.read_bytes()
                    if len(data) > offset:
                        chunk = data[offset:]
                        offset = len(data)
                        sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                        sys.stdout.flush()
            except OSError:
                pass
            if time.monotonic() - last_heartbeat >= 30:
                print(
                    f"[ucp_driver] heartbeat running=True log_bytes={offset} elapsed_s={int(time.monotonic())}",
                    flush=True,
                )
                last_heartbeat = time.monotonic()
    finally:
        try:
            if log_path.is_file():
                data = log_path.read_bytes()
                if len(data) > offset:
                    sys.stdout.write(data[offset:].decode("utf-8", errors="replace"))
                    sys.stdout.flush()
        except OSError:
            pass
        ray.shutdown()
    print(f"[ucp_driver] node_entry exit_code={exit_code} log={log_path}", flush=True)
    return int(exit_code or 0)


if __name__ == "__main__":
    raise SystemExit(main())
