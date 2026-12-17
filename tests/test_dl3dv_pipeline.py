"""Fast tests for the DL3DV frozen assets, local cache and HDF5 stream loader."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import av
import h5py
import numpy as np
import pytest
import torch

from pixelfixer.dl3dv_cache import (
    META_FILENAME,
    PROGRESS_FILENAME,
    READY_FILENAME,
    READY_SCENES_FILENAME,
    build_local_meta,
    build_scene_ready_record,
    cache_snapshot_dir,
    is_file_staged,
    prepare_cache,
    publish_ready_scene,
    read_ready_scenes,
    verify_local_file,
    wait_for_ready_scenes,
    write_progress,
)
from pixelfixer.dl3dv_splits import (
    EXPECTED_SHA256,
    LEVELS,
    assert_no_dl3dv_leakage,
    load_dl3dv_assets,
    sha256_file,
)
from pixelfixer.dl3dv_stream import (
    NodeDL3DVDataLoader,
    NodeDL3DVStream,
    _decode_frame_range,
    _read_h5_video_bytes,
    _resize_chw,
)

SHARED_DATASET = Path(
    "/workspace/group_share/adc-sim/users/liz78/dataset/dl3dv_1000scenes_3dgs_h5"
)


def _local_train_scenes(assets, limit=2):
    if not SHARED_DATASET.is_dir():
        return []
    out = []
    for sid in assets.train:
        sdir = SHARED_DATASET / sid
        if all(
            (sdir / f).is_file()
            for f in ("data_3.h5", "data_6.h5", "data_9.h5", "data_24.h5", "data_gt.h5")
        ):
            out.append(sid)
            if len(out) >= limit:
                break
    return out


def test_assets_hashes_split_and_zero_leakage():
    assets = load_dl3dv_assets()
    for name, expected in EXPECTED_SHA256.items():
        # asset file lives under assets/; hash verified on load as well
        assert sha256_file(assets.assets_dir / name) == expected
    assert len(assets.train) == 827
    assert len(assets.test) == 26
    assert len(assets.difix) == 27
    assert set(assets.train).isdisjoint(assets.test)
    assert set(assets.train).isdisjoint(assets.difix)
    for sid in assets.train:
        assert set(assets.inventory_files)  # inventory loaded
        for name in ("data_3.h5", "data_6.h5", "data_9.h5", "data_24.h5", "data_gt.h5"):
            assert f"{sid}/{name}" in assets.inventory_files
    entries = assets.train_file_entries()
    assert len(entries) == 827 * 5
    assert assets.train_total_bytes() > 300e9
    assert tuple(LEVELS) == (3, 6, 9, 24)
    assert set(assets.remap["scenes"]).issubset(set(assets.difix))
    with pytest.raises(ValueError, match="leakage"):
        assert_no_dl3dv_leakage([assets.difix[0]], assets)


def test_cache_refuses_group_share():
    with pytest.raises(ValueError, match="shared storage"):
        cache_snapshot_dir("/workspace/group_share/adc-sim/users/liz78/bad_cache")
    with pytest.raises(ValueError, match="shared storage"):
        prepare_cache("/workspace/group_share/adc-sim/users/liz78/bad_cache")
    with pytest.raises(ValueError, match="shared storage|Unsafe"):
        cache_snapshot_dir("/workspace/group_share/x/../bad")


def test_cache_snapshot_dir_deterministic(tmp_path):
    p1 = cache_snapshot_dir(tmp_path)
    p2 = cache_snapshot_dir(tmp_path)
    assets = load_dl3dv_assets()
    assert p1 == p2 == tmp_path.resolve() / f"dl3dv_train-{assets.inventory_sha256[:16]}"


def test_done_marker_and_local_verification(tmp_path):
    import hashlib
    import json

    data = b"\x89HDF\r\n\x1a\n" + b"payload"
    path = tmp_path / "scene" / "data_3.h5"
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    entry = {"size": len(data), "etag": hashlib.md5(data).hexdigest()}
    assert not is_file_staged(path, entry)
    verify_local_file(path, entry, verify_md5=True)
    marker = path.with_name(path.name + ".done")
    marker.write_text(json.dumps({"size": len(data), "etag": entry["etag"]}), encoding="utf-8")
    assert is_file_staged(path, entry)
    # etag mismatch in marker invalidates
    marker.write_text(json.dumps({"size": len(data), "etag": "deadbeef"}), encoding="utf-8")
    assert not is_file_staged(path, entry)
    marker.write_text(json.dumps({"size": len(data), "etag": entry["etag"]}), encoding="utf-8")
    # wrong size / magic rejected
    assert not is_file_staged(path, {"size": len(data) + 1, "etag": entry["etag"]})
    path.write_bytes(b"not-hdf5")
    assert not is_file_staged(path, entry)
    path.write_bytes(data)
    # symlink rejected
    link = tmp_path / "link.h5"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="Symlink"):
        verify_local_file(link, entry)


def test_build_local_meta_real_scene_and_pairing():
    assets = load_dl3dv_assets()
    scenes = _local_train_scenes(assets, limit=1)
    if not scenes:
        pytest.skip("Local shared DL3DV dataset not mounted")
    sid = scenes[0]
    meta = build_local_meta(
        SHARED_DATASET,
        assets,
        scene_ids=[sid],
        verify_sizes=False,
        allow_symlink=True,
        write=False,
        workers=1,
    )
    rec = meta["scenes"][sid]
    assert set(rec["levels"]) == {"3", "6", "9", "24"}
    assert all(v > 0 for v in rec["levels"].values())
    assert rec["gt"] >= max(rec["levels"].values())
    assert meta["scene_count"] == 1
    assert meta["inventory_sha256"] == assets.inventory_sha256
    # Holdout scenes must be rejected by meta indexing
    with pytest.raises(ValueError, match="outside the frozen DL3DV train split"):
        build_local_meta(
            SHARED_DATASET,
            assets,
            scene_ids=[assets.difix[0]],
            verify_sizes=False,
            allow_symlink=True,
            write=False,
            workers=1,
        )


def test_decode_frame_range_matches_full_sequence():
    assets = load_dl3dv_assets()
    scenes = _local_train_scenes(assets, limit=1)
    if not scenes:
        pytest.skip("Local shared DL3DV dataset not mounted")
    sid = scenes[0]
    with h5py.File(SHARED_DATASET / sid / "data_3.h5", "r") as f:
        render_bytes = f["render_video"][()].tobytes()
    with h5py.File(SHARED_DATASET / sid / "data_gt.h5", "r") as f:
        gt_bytes = f["gt_video"][()].tobytes()

    start, count = 5, 3
    render_window = _decode_frame_range(render_bytes, start, count)
    gt_window = _decode_frame_range(gt_bytes, start, count)
    assert len(render_window) == len(gt_window) == count
    for arr in render_window + gt_window:
        assert arr.shape == (540, 960, 3) and arr.dtype == np.uint8
        assert 0 <= int(arr.min()) <= int(arr.max()) <= 255

    # Seeking must return byte-identical frames to a full sequential decode.
    container = av.open(io.BytesIO(render_bytes))
    full = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    container.close()
    for j in range(count):
        assert np.array_equal(full[start + j], render_window[j])


def test_stream_rejects_holdout_scenes():
    assets = load_dl3dv_assets()
    for bad in (assets.difix[0], assets.test[0]):
        with pytest.raises(ValueError, match="outside the frozen train split"):
            NodeDL3DVStream(
                scene_ids=[bad],
                cache_dir=SHARED_DATASET,
                resolution=(64, 64),
                pool_size=2,
                min_ready_pairs=1,
                num_worker_procs=1,
                allow_symlink=True,
            )


def test_loader_rejects_unknown_kwargs_and_group_share():
    acc = SimpleNamespace(device=torch.device("cpu"), process_index=0, num_processes=1, local_process_index=0)
    with pytest.raises(TypeError):
        NodeDL3DVDataLoader(
            accelerator=acc,
            local_batch_size=1,
            resolution=(64, 64),
            bogus_kwarg=123,
        )
    with pytest.raises(ValueError, match="shared storage"):
        NodeDL3DVDataLoader(
            accelerator=acc,
            local_batch_size=1,
            resolution=(64, 64),
            cache_root="/workspace/group_share/adc-sim/users/liz78/bad_cache",
        )


def test_live_loader_cpu_small_batch():
    assets = load_dl3dv_assets()
    scenes = _local_train_scenes(assets, limit=2)
    if len(scenes) < 2:
        pytest.skip("Local shared DL3DV dataset not mounted")
    acc = SimpleNamespace(
        device=torch.device("cpu"),
        process_index=0,
        num_processes=1,
        local_process_index=0,
    )
    loader = NodeDL3DVDataLoader(
        accelerator=acc,
        local_batch_size=2,
        resolution=(120, 208),
        preprocess_mode="resize",
        hflip_prob=0.5,
        split="train",
        cache_root="/tmp/unused-for-test",
        cache_dir=SHARED_DATASET,
        scene_ids=scenes,
        level_weights=None,
        pool_size=4,
        min_ready_pairs=2,
        num_worker_procs=2,
        frames_per_window=2,
        seed=42,
        max_steps=2,
        allow_symlink=True,
    )
    batches = list(loader)
    assert len(batches) == 2
    for batch in batches:
        assert batch["lq"].shape == (2, 3, 120, 208) and batch["lq"].dtype == torch.float32
        assert batch["hq"].shape == (2, 3, 120, 208) and batch["hq"].dtype == torch.float32
        assert float(batch["lq"].min()) >= -1.001 and float(batch["lq"].max()) <= 1.001
        assert float(batch["hq"].min()) >= -1.001 and float(batch["hq"].max()) <= 1.001
        assert batch["invalid_mask"].shape == (2, 1, 120, 208)
        assert torch.all(batch["invalid_mask"] == 0.0)
        assert batch["content_rect"].dtype == torch.int64
        assert batch["content_rect"].tolist() == [[0, 0, 208, 120]] * 2
        assert len(batch["lq_path"]) == len(batch["gt_path"]) == 2
        assert all(s in scenes for s in batch["scene_id"])
        assert all(lv in {"3", "6", "9", "24"} for lv in batch["level"])
        for key in (
            "batch_fresh_ratio",
            "cum_fresh_ratio",
            "oss_pairs_per_sec",
            "ready_fresh",
            "pool_filled",
        ):
            assert key in loader.last_stats
    assert loader.prefetch_thread is None
    assert loader.stream is None


def _shared_scene_ready_records(scenes):
    out = {}
    for sid in scenes:
        levels = {}
        for lvl in LEVELS:
            with h5py.File(SHARED_DATASET / sid / f"data_{lvl}.h5", "r") as h:
                levels[str(lvl)] = int(np.asarray(h.attrs["n_frames"]).reshape(-1)[0])
        with h5py.File(SHARED_DATASET / sid / "data_gt.h5", "r") as h:
            n_gt = int(np.asarray(h.attrs["n_frames"]).reshape(-1)[0])
        out[sid] = {"levels": levels, "n_gt_frames": n_gt}
    return out


def _encode_tiny_video(n_frames=24, width=64, height=48, rate=30, shade=0):
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as out:
        st = out.add_stream("libx264", rate=rate)
        st.width = width
        st.height = height
        st.pix_fmt = "yuv420p"
        st.options = {"preset": "ultrafast", "crf": "0", "g": "8"}
        for i in range(n_frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, :] = (int(shade) + i * 7) % 256
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in st.encode(frame):
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)
    return buf.getvalue()


def _make_tiny_h5_cache(tmp_path, scenes, n_frames=24):
    cache_dir = tmp_path / "tiny_cache"
    for si, sid in enumerate(scenes):
        sdir = cache_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        render_blob = _encode_tiny_video(n_frames=n_frames, shade=si * 10)
        gt_blob = _encode_tiny_video(n_frames=n_frames, shade=si * 10 + 3)
        for lvl in LEVELS:
            with h5py.File(sdir / f"data_{lvl}.h5", "w") as h:
                h.attrs["n_frames"] = n_frames
                h.create_dataset("render_video", data=np.frombuffer(render_blob, dtype=np.uint8))
        with h5py.File(sdir / "data_gt.h5", "w") as h:
            h.attrs["n_frames"] = n_frames
            h.create_dataset("gt_video", data=np.frombuffer(gt_blob, dtype=np.uint8))
    recs = {
        sid: {"levels": {str(lvl): n_frames for lvl in LEVELS}, "n_gt_frames": n_frames}
        for sid in scenes
    }
    return cache_dir, recs


def test_build_scene_ready_record_validates_pairing(tmp_path):
    sid = "synthetic_scene"
    entries = {}
    for lvl in LEVELS:
        rel = f"{sid}/data_{lvl}.h5"
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as h:
            h.attrs["n_frames"] = int(lvl) * 10
        raw = path.read_bytes()
        etag = hashlib.md5(raw).hexdigest()
        entries[rel] = {"size": len(raw), "etag": etag}
        (tmp_path / f"{rel}.done").write_text(
            json.dumps({"size": len(raw), "etag": etag}), encoding="utf-8"
        )

    def _write_gt(n_gt):
        rel = f"{sid}/data_gt.h5"
        path = tmp_path / rel
        with h5py.File(path, "w") as h:
            h.attrs["n_frames"] = int(n_gt)
        raw = path.read_bytes()
        etag = hashlib.md5(raw).hexdigest()
        entries[rel] = {"size": len(raw), "etag": etag}
        (tmp_path / f"{rel}.done").write_text(
            json.dumps({"size": len(raw), "etag": etag}), encoding="utf-8"
        )

    _write_gt(50)
    with pytest.raises(ValueError, match="GT frame count"):
        build_scene_ready_record(tmp_path, sid, entries)
    _write_gt(250)
    rec = build_scene_ready_record(tmp_path, sid, entries)
    assert rec is not None
    assert rec["levels"] == {"3": 30, "6": 60, "9": 90, "24": 240}
    assert rec["gt"] == 250 and rec["n_gt_frames"] == 250


def test_progressive_ready_records_and_wait_ready(tmp_path):
    assets = load_dl3dv_assets()
    root = tmp_path / "cache_root"
    snapshot = cache_snapshot_dir(root)
    snapshot.mkdir(parents=True)
    # A truncated trailing line from a concurrent append must be tolerated.
    (snapshot / READY_SCENES_FILENAME).write_text('{"scene_id": "broken"\n', encoding="utf-8")
    recs = _shared_scene_ready_records(assets.train[:3])

    def _writer():
        time.sleep(0.15)
        for i, sid in enumerate(assets.train[:3]):
            publish_ready_scene(snapshot, sid, recs[sid])
            write_progress(
                snapshot,
                {
                    "state": "staging",
                    "ready_scenes": i + 1,
                    "total_scenes": len(assets.train),
                    "done_files": (i + 1) * 5,
                    "downloaded_bytes": (i + 1) * 1024,
                },
            )
            time.sleep(0.1)

    th = threading.Thread(target=_writer, daemon=True)
    th.start()
    result = wait_for_ready_scenes(
        root, n_ready=2, timeout=5.0, stall_timeout=2.0, poll_interval=0.05
    )
    th.join(timeout=5.0)
    assert result["ready_scenes"] >= 2
    loaded = read_ready_scenes(snapshot, assets)
    assert set(loaded) == set(assets.train[:3])
    assert (snapshot / PROGRESS_FILENAME).is_file()

    # No progress at all must fail clearly instead of hanging until the hard timeout.
    with pytest.raises(TimeoutError, match="No DL3DV staging progress"):
        wait_for_ready_scenes(
            tmp_path / "empty_root",
            n_ready=1,
            timeout=5.0,
            stall_timeout=0.3,
            poll_interval=0.05,
        )


def test_progressive_loader_growth_and_full_switch(tmp_path):
    assets = load_dl3dv_assets()
    scenes = list(assets.train[:3])
    cache_dir, recs = _make_tiny_h5_cache(tmp_path, scenes)
    for sid in scenes[:2]:
        publish_ready_scene(cache_dir, sid, recs[sid])

    stream = NodeDL3DVStream(
        resolution=(120, 208),
        cache_dir=cache_dir,
        pool_size=32,
        min_ready_pairs=4,
        num_worker_procs=2,
        frames_per_window=2,
        worker_cache_mb=32,
        locality_burst=1,
        allow_reuse=True,
        seed=7,
    )
    try:
        assert stream.progressive is True
        assert set(stream.scenes) == set(scenes[:2])
        rows, stats = stream.acquire(2)
        # Verify slot pixels actually come from the metadata frame_idx (not shifted).
        row = rows[0]
        sdir = cache_dir / row["scene_id"]
        raw_render = _read_h5_video_bytes(
            sdir / f"data_{int(row['level'])}.h5", "render_video"
        )
        expected = _resize_chw(
            _decode_frame_range(raw_render, int(row["frame_idx"]), 1)[0], (120, 208)
        )
        lq_mem = np.memmap(
            stream.descriptor["lq_path"],
            dtype=np.uint8,
            mode="r",
            shape=stream.descriptor["img_shape"],
        )
        assert np.array_equal(lq_mem[row["slot"]], expected)
        stream.release([r["slot"] for r in rows])
        assert all(r["scene_id"] in scenes[:2] for r in rows)
        assert stats["pool_filled"] >= 4

        # Newly published ready scene must be discovered without restarting.
        publish_ready_scene(cache_dir, scenes[2], recs[scenes[2]])
        assert stream._refresh_ready_meta(min_interval=0.0) is True
        seen = set()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and scenes[2] not in seen:
            rows, _ = stream.acquire(2)
            stream.release([r["slot"] for r in rows])
            for r in rows:
                assert r["scene_id"] in scenes
                assert int(r["level"]) in set(LEVELS)
                assert r["frame_idx"] >= 0
            seen.update(r["scene_id"] for r in rows)
            time.sleep(0.01)
        assert scenes[2] in seen
        assert set(stream.scenes) == set(scenes)

        # Once the full meta + ready marker appear, switch to all 827 train scenes.
        rec = recs[scenes[0]]
        full_meta = {
            "schema": "dl3dv-h5-meta-v1",
            "inventory_sha256": assets.inventory_sha256,
            "split_sha256": assets.split_sha256,
            "levels": [str(lv) for lv in LEVELS],
            "scene_count": len(assets.train),
            "total_pairs": len(assets.train)
            * sum(int(v) for v in rec["levels"].values()),
            "scenes": {
                sid: {"levels": dict(rec["levels"]), "gt": int(rec["n_gt_frames"])}
                for sid in assets.train
            },
        }
        (cache_dir / META_FILENAME).write_text(json.dumps(full_meta), encoding="utf-8")
        (cache_dir / READY_FILENAME).write_text("{}", encoding="utf-8")
        deadline = time.monotonic() + 5.0
        while stream.progressive and time.monotonic() < deadline:
            stream._refresh_ready_meta(min_interval=0.0)
            time.sleep(0.05)
        assert stream.progressive is False
        assert len(stream.scenes) == len(assets.train)
        assert set(stream.scenes) == set(assets.train)
    finally:
        stream.close()

