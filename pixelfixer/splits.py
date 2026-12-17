"""Frozen SparseRecon scene split verification aligned with DriveFixer V3."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable

CAMERAS = ("cam0", "cam2", "cam7", "cam5", "cam3", "cam4", "cam6")
CARMASK_CAMERAS = ("cam2", "cam3", "cam4", "cam5", "cam6")
LEVELS = ("p02", "p04", "p06")

DEFAULT_INDEX_PATH = "assets/sparserecon-index.json"
DEFAULT_INDEX_SHA256 = "3381c118bd222f9d5bbd373d326c84f1deace27fcb158017b14c1ac0434d6a2b"
DEFAULT_GT25_PATH = "assets/gt25_test.txt"
DEFAULT_GT25_SHA256 = "a4420d3a2d674f96c370a32d30415c4b0665dc85eb37b6c0b8506108d56f4cdd"
DEFAULT_GT5_PATH = "assets/gt5_test.txt"
DEFAULT_GT5_SHA256 = "71feb3a939230ce3ef2894c14c7f3118ef46a7d7f92c6aa9f748a8a0ee0d13cc"

DEFAULT_DEV_SCENES = (
    "c-030a5534-1238-34dc-b26e-b727c2294287",
    "c-080a6007-9f5d-332a-926f-61432aadd064",
    "c-112ff6bd-d0a2-39ff-9e8c-452398724aa1",
    "c-2193a05b-4c03-3932-851e-fbe1fb9fa79c",
    "c-346eff54-e5f7-3855-b5be-f9f2071edc86",
    "c-3ed8cd5f-5a5e-39d9-b0dd-ee88e8826343",
    "c-3f7fcc57-184f-3121-ae3a-911dfcd09aca",
    "c-41a2690c-d0df-3024-823c-87967e6ed99d",
    "c-45565316-9e4f-3378-8a64-b1710a7a75b1",
    "c-4927c895-f839-3932-946f-c689e1332e10",
    "c-52af0528-aa47-359c-80d8-32d3add117d5",
    "c-587b3d59-8284-313d-a927-76b48672b250",
    "c-64da6ce0-ba01-34b8-8dd2-40c032f69e20",
    "c-752f16f7-eb15-3e16-ad4f-fc23144ad7b5",
    "c-7d093f34-f602-341c-8e7b-aedb09e3d891",
    "c-915a36f2-529c-3888-8a73-6dc6d7c37c04",
    "c-9a0fda36-64a5-392c-8ac4-da322d7a82af",
    "c-b1a43ae8-7628-374c-b606-b23d4df306a3",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_scene_list(path: str | Path, expected_sha256: str | None = None) -> list[str]:
    raw = Path(path).read_bytes()
    if expected_sha256 is not None:
        actual = sha256_bytes(raw)
        if actual != expected_sha256:
            raise ValueError(f"Scene list SHA256 mismatch for {path}: {actual} != {expected_sha256}")
    rows = [line.strip() for line in raw.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != len(set(rows)):
        raise ValueError(f"Duplicate scene IDs in {path}")
    return rows


def assert_no_test_leakage(scene_ids: Iterable[str], holdout_scenes: Iterable[str]) -> None:
    overlap = sorted(set(scene_ids) & set(holdout_scenes))
    if overlap:
        raise ValueError(
            f"Test scene leakage detected ({len(overlap)} scenes): {overlap[:5]}"
        )


@dataclass(frozen=True)
class FrozenPartition:
    root: str
    records: dict[str, dict]
    train: tuple[str, ...]
    dev: tuple[str, ...]
    test: tuple[str, ...]
    gt5: tuple[str, ...]
    index_sha256: str
    holdout_sha256: str


def load_frozen_partition(
    index_path: str | Path = DEFAULT_INDEX_PATH,
    gt25_path: str | Path = DEFAULT_GT25_PATH,
    gt5_path: str | Path = DEFAULT_GT5_PATH,
    *,
    index_sha256: str | None = DEFAULT_INDEX_SHA256,
    gt25_sha256: str | None = DEFAULT_GT25_SHA256,
    gt5_sha256: str | None = DEFAULT_GT5_SHA256,
    dev_scenes: Iterable[str] = DEFAULT_DEV_SCENES,
) -> FrozenPartition:
    index_raw = Path(index_path).read_bytes()
    actual_index_sha = sha256_bytes(index_raw)
    if index_sha256 is not None and actual_index_sha != index_sha256:
        raise ValueError(
            f"SparseRecon index SHA256 mismatch: {actual_index_sha} != {index_sha256}"
        )
    doc = json.loads(index_raw)
    if doc.get("schema") != "sparse-oss-delivery-v2" or doc.get("complete") is not True:
        raise ValueError("Expected complete sparse-oss-delivery-v2 index")

    records = doc["scenes"]
    gt25 = load_scene_list(gt25_path, expected_sha256=gt25_sha256)
    gt5 = load_scene_list(gt5_path, expected_sha256=gt5_sha256)
    gt25_set = set(gt25)
    gt5_set = set(gt5)
    if len(gt5_set) != 5 or not gt5_set.issubset(gt25_set):
        raise ValueError("GT25 must contain all 5 canonical GT5 scenes")
    if len(gt25_set) != 25:
        raise ValueError(f"Expected 25 unique GT25 scenes, got {len(gt25_set)}")
    if not gt25_set.issubset(records.keys()):
        missing = sorted(gt25_set - set(records.keys()))
        raise ValueError(f"GT25 scenes absent from SparseRecon index: {missing[:5]}")

    for sid, rec in records.items():
        if rec.get("complete") is not True or set(rec.get("levels", [])) != set(LEVELS):
            raise ValueError(f"Incomplete scene record in frozen index: {sid}")

    dev_list = list(dev_scenes)
    dev_set = set(dev_list)
    if len(dev_list) != len(dev_set):
        raise ValueError("Duplicate scenes in dev_scenes")
    assert_no_test_leakage(dev_set, gt25_set)
    if not dev_set.issubset(records.keys()):
        missing = sorted(dev_set - set(records.keys()))
        raise ValueError(f"Dev scenes absent from index: {missing[:5]}")

    train = tuple(sorted(set(records.keys()) - gt25_set - dev_set))
    assert_no_test_leakage(train, gt25_set)
    assert_no_test_leakage(train, dev_set)

    return FrozenPartition(
        root=doc["root"],
        records=records,
        train=train,
        dev=tuple(sorted(dev_set)),
        test=tuple(gt25),
        gt5=tuple(gt5),
        index_sha256=actual_index_sha,
        holdout_sha256=sha256_bytes(Path(gt25_path).read_bytes()),
    )
