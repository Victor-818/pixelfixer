"""Build local NAS SparseRecon JSONL manifests with strict GT25/GT5 exclusion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .splits import (
    CAMERAS,
    CARMASK_CAMERAS,
    DEFAULT_GT25_PATH,
    DEFAULT_GT25_SHA256,
    LEVELS,
    assert_no_test_leakage,
    load_scene_list,
)


def build_nas_manifests(
    nas_root: str | Path,
    output_dir: str | Path,
    *,
    gt25_path: str | Path = DEFAULT_GT25_PATH,
    gt25_sha256: str | None = DEFAULT_GT25_SHA256,
    carmask_root: str | Path | None = None,
    levels: Sequence[str] = LEVELS,
    cameras: Sequence[str] = CAMERAS,
    val_scene_count: int = 4,
    include_train_views: bool = False,
) -> dict[str, object]:
    nas_root = Path(nas_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    holdout = load_scene_list(gt25_path, expected_sha256=gt25_sha256)
    scenes = sorted(
        p.name for p in nas_root.iterdir() if p.is_dir() and (p / "cameras.json").is_file()
    )
    if not scenes:
        raise ValueError(f"No valid SparseRecon scenes found under {nas_root}")
    assert_no_test_leakage(scenes, holdout)

    val_count = min(max(1, int(val_scene_count)), max(1, len(scenes) // 10))
    val_scenes = set(scenes[:val_count])
    train_scenes = [s for s in scenes if s not in val_scenes]

    train_path = output_dir / "nas_train.jsonl"
    val_path = output_dir / "nas_val.jsonl"

    stats = {
        "nas_root": str(nas_root),
        "total_scenes": len(scenes),
        "train_scenes": len(train_scenes),
        "val_scenes": sorted(val_scenes),
        "include_train_views": bool(include_train_views),
        "train_pairs": 0,
        "val_pairs": 0,
        "skipped_train_views": 0,
        "missing_files": 0,
    }

    carmask_base = Path(carmask_root) if carmask_root else None

    with train_path.open("w", encoding="utf-8") as f_train, val_path.open(
        "w", encoding="utf-8"
    ) as f_val:
        for sid in scenes:
            scene_dir = nas_root / sid
            meta = json.loads((scene_dir / "cameras.json").read_text(encoding="utf-8"))
            is_val = sid in val_scenes
            writer = f_val if is_val else f_train

            # Cache directory listings once per (subdir, cam) to avoid millions of NFS stat() calls.
            dir_cache: dict[tuple[str, str], set[str]] = {}
            for sub in ("gt", *levels):
                for cam in cameras:
                    d = scene_dir / sub / cam
                    try:
                        dir_cache[(sub, cam)] = set(p.name for p in d.iterdir())
                    except FileNotFoundError:
                        dir_cache[(sub, cam)] = set()

            carmask_files: dict[str, str | None] = {}
            for cam in cameras:
                cm = None
                if carmask_base is not None and cam in CARMASK_CAMERAS:
                    cand = carmask_base / sid / "carmask" / f"_{cam}.png"
                    if cand.is_file():
                        cm = str(cand)
                carmask_files[cam] = cm

            for frame in meta["frames"]:
                frame_idx = int(frame["index"])
                for cam in cameras:
                    cam_rec = frame["cameras"].get(cam)
                    if cam_rec is None:
                        continue
                    gt_rel = cam_rec["images"].get("gt")
                    if not gt_rel:
                        continue
                    gt_name = Path(gt_rel).name
                    if gt_name not in dir_cache[("gt", cam)]:
                        stats["missing_files"] += 1
                        continue
                    gt_file = scene_dir / gt_rel
                    carmask_file = carmask_files[cam]

                    for level in levels:
                        is_train_view = bool(cam_rec.get("train", {}).get(level, False))
                        if is_train_view and not include_train_views:
                            stats["skipped_train_views"] += 1
                            continue
                        lq_rel = cam_rec["images"].get(level)
                        if not lq_rel:
                            continue
                        if Path(lq_rel).name not in dir_cache[(level, cam)]:
                            stats["missing_files"] += 1
                            continue
                        lq_file = scene_dir / lq_rel

                        row = {
                            "lq": str(lq_file),
                            "gt": str(gt_file),
                            "scene_id": sid,
                            "camera": cam,
                            "level": level,
                            "frame_index": frame_idx,
                            "is_train_view": is_train_view,
                        }
                        if carmask_file is not None:
                            row["carmask"] = carmask_file
                        writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                        if is_val:
                            stats["val_pairs"] += 1
                        else:
                            stats["train_pairs"] += 1

    (output_dir / "nas_manifest_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build NAS SparseRecon manifests for PixelFixer")
    parser.add_argument(
        "--nas-root",
        default="/workspace/group_share/adc-sim/users/liz78/drivedata/sparserecon",
    )
    parser.add_argument("--output-dir", default="data/nas_manifests")
    parser.add_argument("--gt25-path", default=DEFAULT_GT25_PATH)
    parser.add_argument("--val-scenes", type=int, default=4)
    parser.add_argument("--include-train-views", action="store_true")
    args = parser.parse_args()
    stats = build_nas_manifests(
        args.nas_root,
        args.output_dir,
        gt25_path=args.gt25_path,
        val_scene_count=args.val_scenes,
        include_train_views=args.include_train_views,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
