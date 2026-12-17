"""Frozen DL3DV split, inventory and DiFix benchmark asset verification.

All assets are pinned by SHA256 under ``assets/`` (read-only copies of the
frozen split files from GS_Refiner / H3fixer).  This module enforces the zero
data-leakage contract: the 827-scene training split must be disjoint from the
26-scene DL3DV test split and from the 27 DiFix benchmark scenes.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Iterable

DEFAULT_ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"

SPLIT_FILENAME = "dl3dv_trainval_test_split_1000scenes.json"
DIFIX_SCENES_FILENAME = "dl3dv_benchmark_difix_test_scenes.txt"
DIFIX_REMAP_FILENAME = "dl3dv_difix_frame_remap.json"
INVENTORY_FILENAME = "dl3dv_oss_inventory.json"

DEFAULT_SPLIT_PATH = str(DEFAULT_ASSETS_DIR / SPLIT_FILENAME)
DEFAULT_DIFIX_SCENES_PATH = str(DEFAULT_ASSETS_DIR / DIFIX_SCENES_FILENAME)
DEFAULT_REMAP_PATH = str(DEFAULT_ASSETS_DIR / DIFIX_REMAP_FILENAME)
DEFAULT_INVENTORY_PATH = str(DEFAULT_ASSETS_DIR / INVENTORY_FILENAME)

EXPECTED_SHA256 = {
    SPLIT_FILENAME: "5978978c283afdf9f241de7809408a623763d326e677de52ddf1d74011da68a5",
    DIFIX_SCENES_FILENAME: "638379f1bd5614bdf6693ec37b6b94c0f10929277f781daf0857d81b2d76370d",
    DIFIX_REMAP_FILENAME: "ca60299c321009ec592f52c34b0e8c4f6dfbb74a48f13df9af2670c3dfb544db",
    INVENTORY_FILENAME: "f1bccd904ec4987a037d1ccb71bf41595f3b8e2d821524b575d10545f6611b8c",
}

DEFAULT_OSS_SOURCE = "oss://cloudsim-ci-sh/hf_cache/dl3dv_1000scenes_3dgs_h5/"
LEVELS = (3, 6, 9, 24)
LEVEL_FILES = {lvl: f"data_{lvl}.h5" for lvl in LEVELS}
GT_FILE = "data_gt.h5"
TRAIN_FILES = tuple([*(LEVEL_FILES[lvl] for lvl in LEVELS), GT_FILE])

EXPECTED_TRAIN_SCENES = 827
EXPECTED_TEST_SCENES = 26
EXPECTED_DIFIX_SCENES = 27


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def assert_no_dl3dv_leakage(scene_ids: Iterable[str], assets: "DL3DVAssets") -> None:
    ids = set(scene_ids)
    for name, holdout in (("DL3DV-test", assets.test), ("DiFix27", assets.difix)):
        overlap = sorted(ids & set(holdout))
        if overlap:
            raise ValueError(f"DL3DV leakage into {name} ({len(overlap)} scenes): {overlap[:5]}")


@dataclass(frozen=True)
class DL3DVAssets:
    assets_dir: Path
    train: tuple[str, ...]
    test: tuple[str, ...]
    difix: tuple[str, ...]
    remap: dict
    inventory: dict
    inventory_files: dict[str, dict]
    inventory_sha256: str
    split_sha256: str
    difix_sha256: str
    remap_sha256: str
    inventory_path: Path
    split_path: Path

    def train_file_entries(self) -> dict[str, dict]:
        """Return pinned inventory entries for the 5 training H5 files of every train scene."""
        out: dict[str, dict] = {}
        missing: list[str] = []
        for sid in self.train:
            for name in TRAIN_FILES:
                rel = f"{sid}/{name}"
                entry = self.inventory_files.get(rel)
                if entry is None:
                    missing.append(rel)
                else:
                    out[rel] = entry
        if missing:
            raise ValueError(f"Inventory missing {len(missing)} training files, e.g. {missing[:5]}")
        return out

    def train_total_bytes(self) -> int:
        return sum(int(entry["size"]) for entry in self.train_file_entries().values())


def load_dl3dv_assets(
    assets_dir: str | Path = DEFAULT_ASSETS_DIR,
    *,
    inventory_path: str | Path | None = None,
    split_path: str | Path | None = None,
    difix_scenes_path: str | Path | None = None,
    remap_path: str | Path | None = None,
    verify_hashes: bool = True,
) -> DL3DVAssets:
    root = Path(assets_dir)
    paths = {
        SPLIT_FILENAME: Path(split_path) if split_path is not None else root / SPLIT_FILENAME,
        DIFIX_SCENES_FILENAME: Path(difix_scenes_path)
        if difix_scenes_path is not None
        else root / DIFIX_SCENES_FILENAME,
        DIFIX_REMAP_FILENAME: Path(remap_path) if remap_path is not None else root / DIFIX_REMAP_FILENAME,
        INVENTORY_FILENAME: Path(inventory_path) if inventory_path is not None else root / INVENTORY_FILENAME,
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen DL3DV asset: {path}")

    hashes: dict[str, str] = {}
    for name, path in paths.items():
        actual = sha256_file(path)
        expected = EXPECTED_SHA256[name]
        if verify_hashes and actual != expected:
            raise ValueError(f"Frozen DL3DV asset SHA256 mismatch for {name} ({path}): {actual} != {expected}")
        hashes[name] = actual

    split = json.loads(paths[SPLIT_FILENAME].read_text(encoding="utf-8"))
    if set(split.keys()) != {"train", "test"}:
        raise ValueError(f"Unexpected DL3DV split buckets: {sorted(split.keys())}")
    train = split["train"]
    test = split["test"]
    if not isinstance(train, dict) or not isinstance(test, dict):
        raise ValueError("DL3DV split train/test must be objects")
    if len(train) != EXPECTED_TRAIN_SCENES or len(test) != EXPECTED_TEST_SCENES:
        raise ValueError(
            f"Unexpected DL3DV split sizes: train={len(train)} test={len(test)} "
            f"(expected {EXPECTED_TRAIN_SCENES}/{EXPECTED_TEST_SCENES})"
        )

    difix = load_scene_list(
        paths[DIFIX_SCENES_FILENAME],
        expected_sha256=EXPECTED_SHA256[DIFIX_SCENES_FILENAME] if verify_hashes else None,
    )
    if len(difix) != EXPECTED_DIFIX_SCENES:
        raise ValueError(f"Expected {EXPECTED_DIFIX_SCENES} DiFix scenes, got {len(difix)}")
    remap = json.loads(paths[DIFIX_REMAP_FILENAME].read_text(encoding="utf-8"))

    inventory = json.loads(paths[INVENTORY_FILENAME].read_text(encoding="utf-8"))
    if inventory.get("schema") != 1:
        raise ValueError(f"Unsupported inventory schema: {inventory.get('schema')!r}")
    if inventory.get("source") != DEFAULT_OSS_SOURCE:
        raise ValueError(f"Inventory source mismatch: {inventory.get('source')!r}")
    files = inventory.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Inventory has no files")
    if int(inventory.get("file_count", -1)) != len(files):
        raise ValueError("Inventory file_count does not match files length")
    validated: dict[str, dict] = {}
    total_bytes = 0
    for name, entry in files.items():
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or rel.as_posix() != name:
            raise ValueError(f"Unsafe inventory path: {name!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid inventory entry for {name}")
        size = entry.get("size")
        etag = entry.get("etag")
        if type(size) is not int or size <= 0:
            raise ValueError(f"Invalid inventory size for {name}: {size!r}")
        if not isinstance(etag, str) or not etag:
            raise ValueError(f"Missing inventory etag for {name}")
        validated[name] = {"size": size, "etag": etag}
        total_bytes += size
    if int(inventory.get("total_bytes", -1)) != total_bytes:
        raise ValueError(
            f"Inventory total_bytes mismatch: {inventory.get('total_bytes')} != {total_bytes}"
        )

    train_tuple = tuple(sorted(train))
    test_tuple = tuple(sorted(test))
    difix_tuple = tuple(difix)
    train_set = set(train_tuple)
    if train_set & set(test_tuple):
        raise ValueError("DL3DV train/test split overlap detected")
    if train_set & set(difix_tuple):
        raise ValueError("DiFix27 scenes present in DL3DV train split")
    if len(train_tuple) != len(train_set) or len(test_tuple) != len(set(test_tuple)):
        raise ValueError("Duplicate scene IDs in DL3DV split")

    assets = DL3DVAssets(
        assets_dir=root,
        train=train_tuple,
        test=test_tuple,
        difix=difix_tuple,
        remap=remap,
        inventory=inventory,
        inventory_files=validated,
        inventory_sha256=hashes[INVENTORY_FILENAME],
        split_sha256=hashes[SPLIT_FILENAME],
        difix_sha256=hashes[DIFIX_SCENES_FILENAME],
        remap_sha256=hashes[DIFIX_REMAP_FILENAME],
        inventory_path=paths[INVENTORY_FILENAME],
        split_path=paths[SPLIT_FILENAME],
    )
    # Validate training inventory coverage (raises if any train file is missing).
    entries = assets.train_file_entries()
    expected_count = len(train_tuple) * len(TRAIN_FILES)
    if len(entries) != expected_count:
        raise ValueError(f"Expected {expected_count} training files, got {len(entries)}")
    return assets
