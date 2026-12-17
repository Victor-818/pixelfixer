"""Single-camera SparseRecon datasets (NAS local + OSS streaming) for PixelFixer."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from .geometry import (
    DEFAULT_CANVAS_HW,
    letterbox_pair,
    normalize_canvas_hw,
    resize_pair,
    short_edge_crop_pair,
)
from .oss_cache import NodeLocalOSSCache
from .splits import (
    CAMERAS,
    CARMASK_CAMERAS,
    DEFAULT_GT25_PATH,
    DEFAULT_GT25_SHA256,
    DEFAULT_GT5_PATH,
    DEFAULT_INDEX_PATH,
    DEFAULT_INDEX_SHA256,
    LEVELS,
    load_frozen_partition,
)


def _read_rgb(path: str | Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"Failed to decode RGB image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _read_carmask(path: str | Path | None) -> np.ndarray | None:
    if path is None:
        return None
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise OSError(f"Failed to decode carmask: {path}")
    return mask


def _join_uri(base: str, rel: str) -> str:
    return base.rstrip("/") + "/" + rel.lstrip("/")


def _carmask_uri_from_gt(gt_uri: str, camera: str) -> str | None:
    if camera not in CARMASK_CAMERAS:
        return None
    marker = "/images_origin/"
    idx = gt_uri.find(marker)
    if idx < 0:
        return None
    return f"{gt_uri[:idx]}/carmask/_{camera}.png"


def _transform_pair(
    lq_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    *,
    carmask: np.ndarray | None,
    preprocess_mode: str,
    canvas_hw: tuple[int, int],
    hflip_prob: float,
    rng: random.Random,
) -> dict[str, torch.Tensor]:
    flip_h = hflip_prob > 0.0 and rng.random() < hflip_prob
    if preprocess_mode == "letterbox":
        return letterbox_pair(
            lq_rgb,
            gt_rgb,
            carmask=carmask,
            canvas_hw=canvas_hw,
            flip_h=flip_h,
        )
    if preprocess_mode == "resize":
        return resize_pair(
            lq_rgb,
            gt_rgb,
            carmask=carmask,
            canvas_hw=canvas_hw,
            flip_h=flip_h,
        )
    if preprocess_mode == "crop":
        if canvas_hw[0] != canvas_hw[1]:
            raise ValueError(f"crop mode requires square resolution, got {canvas_hw}")
        return short_edge_crop_pair(
            lq_rgb,
            gt_rgb,
            carmask=carmask,
            crop_size=canvas_hw[0],
            flip_h=flip_h,
            rng=rng,
        )
    raise ValueError(f"Unsupported preprocess_mode: {preprocess_mode!r}")


class SparseReconManifestDataset(Dataset):
    """Map-style dataset backed by local NAS SparseRecon JSONL manifests."""

    def __init__(
        self,
        manifests: Iterable[str | Path],
        resolution: int | Sequence[int] = DEFAULT_CANVAS_HW,
        *,
        preprocess_mode: str = "letterbox",
        hflip_prob: float = 0.5,
        max_retries: int = 20,
    ) -> None:
        self.canvas_hw = normalize_canvas_hw(resolution)
        self.preprocess_mode = str(preprocess_mode)
        self.hflip_prob = float(hflip_prob)
        self.max_retries = int(max_retries)
        self.rows: list[dict[str, Any]] = []
        for path in manifests:
            with Path(path).open(encoding="utf-8") as stream:
                for line_no, line in enumerate(stream, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if "lq" not in row or "gt" not in row:
                        raise ValueError(f"{path}:{line_no} missing lq/gt fields")
                    self.rows.append(row)
        if not self.rows:
            raise ValueError("SparseReconManifestDataset loaded 0 rows")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = random.Random()
        last_exc: Exception | None = None
        for retry in range(self.max_retries):
            row = self.rows[(index + retry) % len(self.rows)]
            try:
                lq_rgb = _read_rgb(row["lq"])
                gt_rgb = _read_rgb(row["gt"])
                carmask = _read_carmask(row.get("carmask"))
                sample = _transform_pair(
                    lq_rgb,
                    gt_rgb,
                    carmask=carmask,
                    preprocess_mode=self.preprocess_mode,
                    canvas_hw=self.canvas_hw,
                    hflip_prob=self.hflip_prob,
                    rng=rng,
                )
                sample["lq_path"] = str(row["lq"])
                sample["gt_path"] = str(row["gt"])
                sample["scene_id"] = str(row.get("scene_id", ""))
                sample["camera"] = str(row.get("camera", ""))
                return sample
            except (OSError, ValueError, RuntimeError) as exc:
                last_exc = exc
        raise RuntimeError(f"Failed to load manifest pair after {self.max_retries} retries") from last_exc


class SparseReconOSSDataset(IterableDataset):
    """Infinite streaming single-view OSS dataset over the frozen 957-scene train split.

    Strictly excludes all GT25 (including GT5) test scenes and dev scenes during training.
    """

    def __init__(
        self,
        *,
        split: str = "train",
        resolution: int | Sequence[int] = DEFAULT_CANVAS_HW,
        preprocess_mode: str = "letterbox",
        index_path: str | Path = DEFAULT_INDEX_PATH,
        index_sha256: str | None = DEFAULT_INDEX_SHA256,
        gt25_path: str | Path = DEFAULT_GT25_PATH,
        gt25_sha256: str | None = DEFAULT_GT25_SHA256,
        gt5_path: str | Path = DEFAULT_GT5_PATH,
        oss_cache_dir: str | Path = "/tmp/pixelfixer_oss_cache",
        oss_config_path: str | Path | None = None,
        cache_gib: float = 64.0,
        reserve_gib: float = 16.0,
        levels: Sequence[str] = LEVELS,
        level_weights: Sequence[float] | None = None,
        cameras: Sequence[str] = CAMERAS,
        frames_per_scene: int = 32,
        working_set_size: int = 64,
        prefetch_threads: int = 8,
        train_view_keep_prob: float = 0.05,
        use_carmask: bool = True,
        hflip_prob: float = 0.5,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        super().__init__()
        if split not in ("train", "dev"):
            raise ValueError(f"SparseReconOSSDataset split must be 'train' or 'dev', got {split!r}")
        self.partition = load_frozen_partition(
            index_path=index_path,
            gt25_path=gt25_path,
            gt5_path=gt5_path,
            index_sha256=index_sha256,
            gt25_sha256=gt25_sha256,
        )
        self.scenes = self.partition.train if split == "train" else self.partition.dev
        self.split = split
        self.canvas_hw = normalize_canvas_hw(resolution)
        self.preprocess_mode = str(preprocess_mode)
        self.oss_cache_dir = str(oss_cache_dir)
        self.oss_config_path = str(oss_config_path) if oss_config_path else None
        self.cache_gib = float(cache_gib)
        self.reserve_gib = float(reserve_gib)
        self.levels = tuple(levels)
        if level_weights is not None:
            weights = [float(w) for w in level_weights]
            if len(weights) != len(self.levels) or any(w < 0 for w in weights) or sum(weights) <= 0:
                raise ValueError(f"Invalid level_weights {level_weights!r} for levels {self.levels!r}")
            self.level_weights: tuple[float, ...] | None = tuple(weights)
        else:
            self.level_weights = None
        self.cameras = tuple(cameras)
        self.frames_per_scene = max(1, int(frames_per_scene))
        self.working_set_size = max(1, int(working_set_size))
        self.prefetch_threads = max(1, int(prefetch_threads))
        self.train_view_keep_prob = float(train_view_keep_prob)
        self.use_carmask = bool(use_carmask)
        self.hflip_prob = float(hflip_prob) if split == "train" else 0.0
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))

    def _make_cache(self) -> NodeLocalOSSCache:
        return NodeLocalOSSCache(
            self.oss_cache_dir,
            config_path=self.oss_config_path,
            cache_gib=self.cache_gib,
            reserve_gib=self.reserve_gib,
        )

    def _load_scene_meta(self, cache: NodeLocalOSSCache, sid: str) -> tuple[dict, str]:
        rec = self.partition.records[sid]
        cam_uri = _join_uri(self.partition.root, rec["cameras"])
        cam_path = cache.fetch(cam_uri, expected_sha256=rec["cameras_sha256"])
        assert cam_path is not None
        meta = json.loads(cam_path.read_text(encoding="utf-8"))
        scene_root_uri = cam_uri.rsplit("/", 1)[0] + "/"
        return meta, scene_root_uri

    def fetch_single_sample(
        self,
        cache: NodeLocalOSSCache,
        sid: str,
        level: str,
        camera: str,
        frame_idx: int,
        rng: random.Random,
    ) -> dict[str, Any]:
        meta, scene_root_uri = self._load_scene_meta(cache, sid)
        frame = meta["frames"][frame_idx]
        cam_rec = frame["cameras"][camera]
        lq_uri = _join_uri(scene_root_uri, cam_rec["images"][level])
        lq_sha = cam_rec["sha256"][level]
        gt_uri = cam_rec["gt_source"]

        lq_path = cache.fetch(lq_uri, expected_sha256=lq_sha)
        gt_path = cache.fetch(gt_uri, expected_sha256=None)
        assert lq_path is not None and gt_path is not None

        carmask = None
        if self.use_carmask:
            cm_uri = _carmask_uri_from_gt(gt_uri, camera)
            if cm_uri is not None:
                cm_path = cache.fetch(cm_uri, allow_missing=True)
                if cm_path is not None:
                    carmask = _read_carmask(cm_path)

        lq_rgb = _read_rgb(lq_path)
        gt_rgb = _read_rgb(gt_path)
        sample = _transform_pair(
            lq_rgb,
            gt_rgb,
            carmask=carmask,
            preprocess_mode=self.preprocess_mode,
            canvas_hw=self.canvas_hw,
            hflip_prob=self.hflip_prob,
            rng=rng,
        )
        sample["lq_path"] = lq_uri
        sample["gt_path"] = gt_uri
        sample["scene_id"] = sid
        sample["camera"] = camera
        return sample

    def __iter__(self):
        cv2.setNumThreads(1)
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1
        stream_id = self.rank * num_workers + worker_id
        rng = random.Random(f"pixelfixer-oss/{self.split}/{self.seed}/{stream_id}/{os.getpid()}")
        cache = self._make_cache()

        epoch = 0
        while True:
            # Shared epoch shuffle ensures all ranks rotate through the same active working-set
            # window of scenes, maximizing node-local disk cache hit rate while covering all 957 scenes.
            epoch_rng = random.Random(f"pixelfixer-epoch/{self.split}/{self.seed}/{epoch}")
            order = list(self.scenes)
            epoch_rng.shuffle(order)
            epoch += 1

            for win_start in range(0, len(order), self.working_set_size):
                window = order[win_start : win_start + self.working_set_size]
                # Each worker draws scenes within this shared active window in its own random order
                local_order = list(window)
                rng.shuffle(local_order)
                for sid in local_order:
                    try:
                        meta, scene_root_uri = self._load_scene_meta(cache, sid)
                    except (OSError, ValueError):
                        continue
                    frames = meta["frames"]
                    if not frames:
                        continue
                    level = (
                        rng.choices(self.levels, weights=self.level_weights, k=1)[0]
                        if self.level_weights is not None
                        else rng.choice(self.levels)
                    )
                    train_indices = set(meta["levels"][level]["training_frame_indices"])
                    novel_indices = [i for i in range(len(frames)) if i not in train_indices]
                    all_indices = list(range(len(frames)))

                    # Plan a burst of frames_per_scene samples and prefetch them concurrently
                    planned = []
                    fetch_items: list[tuple[str, str | None, bool]] = []
                    for _ in range(self.frames_per_scene):
                        camera = rng.choice(self.cameras)
                        use_train = (
                            self.train_view_keep_prob > 0.0
                            and rng.random() < self.train_view_keep_prob
                            and bool(train_indices)
                        )
                        pool = all_indices if (use_train or not novel_indices) else novel_indices
                        frame_idx = rng.choice(pool)
                        cam_rec = frames[frame_idx]["cameras"][camera]
                        lq_uri = _join_uri(scene_root_uri, cam_rec["images"][level])
                        lq_sha = cam_rec["sha256"][level]
                        gt_uri = cam_rec["gt_source"]
                        cm_uri = _carmask_uri_from_gt(gt_uri, camera) if self.use_carmask else None
                        planned.append((camera, lq_uri, gt_uri, cm_uri))
                        fetch_items.append((lq_uri, lq_sha, False))
                        fetch_items.append((gt_uri, None, False))
                        if cm_uri is not None:
                            fetch_items.append((cm_uri, None, True))

                    fetched = cache.prefetch_many(fetch_items, max_workers=self.prefetch_threads)

                    for camera, lq_uri, gt_uri, cm_uri in planned:
                        lq_path = fetched.get(lq_uri)
                        gt_path = fetched.get(gt_uri)
                        if lq_path is None or gt_path is None:
                            continue
                        cm_path = fetched.get(cm_uri) if cm_uri is not None else None
                        try:
                            carmask = _read_carmask(cm_path) if cm_path is not None else None
                            lq_rgb = _read_rgb(lq_path)
                            gt_rgb = _read_rgb(gt_path)
                            sample = _transform_pair(
                                lq_rgb,
                                gt_rgb,
                                carmask=carmask,
                                preprocess_mode=self.preprocess_mode,
                                canvas_hw=self.canvas_hw,
                                hflip_prob=self.hflip_prob,
                                rng=rng,
                            )
                            sample["lq_path"] = lq_uri
                            sample["gt_path"] = gt_uri
                            sample["scene_id"] = sid
                            sample["camera"] = camera
                            yield sample
                        except (OSError, ValueError):
                            continue


def collate_pixelfixer(batch: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "lq": torch.stack([sample["lq"] for sample in batch]),
        "hq": torch.stack([sample["hq"] for sample in batch]),
        "lq_path": [sample["lq_path"] for sample in batch],
        "gt_path": [sample["gt_path"] for sample in batch],
    }
    if "invalid_mask" in batch[0]:
        result["invalid_mask"] = torch.stack([sample["invalid_mask"] for sample in batch])
    if "content_rect" in batch[0]:
        result["content_rect"] = torch.stack([sample["content_rect"] for sample in batch])
    if "scene_id" in batch[0]:
        result["scene_id"] = [sample["scene_id"] for sample in batch]
    if "camera" in batch[0]:
        result["camera"] = [sample["camera"] for sample in batch]
    return result
