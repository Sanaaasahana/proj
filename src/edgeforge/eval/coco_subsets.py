"""Freeze COCO images into content-hashed splits in the split registry (ADR 0018, 0026).

Every image the annotation file lists is hashed, the hashes are assigned to splits by
``assign_splits`` with a fixed salt, and the dataset is appended to the registry file.
A dataset that is already in the registry is never replaced: frozen means frozen. The
registry is validated (digests and the leakage check across all datasets) before the
file is written, and written atomically.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

from edgeforge.contracts.io import ContractError, dump_document, load_file, validate_document
from edgeforge.contracts.research import DatasetSplits, SplitRegistry, SplitRole, assign_splits
from edgeforge.eval.coco import EvaluationError
from edgeforge.eval.coco_data import CocoAnnotations, read_images

DEFAULT_FRACTIONS: Mapping[SplitRole, float] = {
    SplitRole.CALIBRATION: 0.1,
    SplitRole.TUNING: 0.2,
    SplitRole.FINAL_TEST: 0.7,
}
"""COCO val2017 is not used for training, so it has no train split."""


def parse_fractions(text: str) -> dict[SplitRole, float]:
    """Parse ``calibration=0.1,tuning=0.2,final_test=0.7``."""
    result: dict[SplitRole, float] = {}
    for part in text.split(","):
        name, sep, value = part.partition("=")
        try:
            role = SplitRole(name.strip())
            if not sep:
                raise ValueError(part)
            fraction = float(value)
        except ValueError as exc:
            msg = f"invalid fraction {part.strip()!r}; expected role=value, e.g. tuning=0.2"
            raise ValueError(msg) from exc
        if role in result:
            msg = f"{role.value} given twice"
            raise ValueError(msg)
        result[role] = fraction
    return result


def freeze_coco(
    annotations: CocoAnnotations,
    images_dir: Path,
    *,
    name: str,
    source: str,
    salt: str,
    fractions: Mapping[SplitRole, float] = DEFAULT_FRACTIONS,
) -> DatasetSplits:
    """Hash every annotated image and split the hashes."""
    if not annotations.images:
        msg = "the annotation file lists no images"
        raise EvaluationError(msg)
    hashes = [digest for _, _, digest in read_images(annotations.images, images_dir)]
    splits = assign_splits(hashes, fractions, salt=salt)
    return DatasetSplits(name=name, source=source, splits=tuple(splits[r] for r in fractions))


def add_dataset(registry_path: Path, dataset: DatasetSplits) -> SplitRegistry:
    """Append ``dataset`` to the registry file (created if missing) and return it."""
    if registry_path.exists():
        registry = load_file(SplitRegistry, registry_path)
    else:
        registry = SplitRegistry(schema_version=1)
    if registry.dataset(dataset.name) is not None:
        msg = f"dataset {dataset.name!r} is already frozen in {registry_path}; choose a new name"
        raise EvaluationError(msg)
    data = registry.model_dump(mode="json")
    data["datasets"].append(dataset.model_dump(mode="json"))
    try:
        updated = validate_document(SplitRegistry, data)
    except ContractError as exc:
        msg = f"the new dataset cannot be added: {exc}"
        raise EvaluationError(msg) from exc
    text = dump_document(updated, "yaml")
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(
        dir=registry_path.parent, prefix=".split-registry-", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as out:
            out.write(text)
        Path(temp).replace(registry_path)
    finally:
        Path(temp).unlink(missing_ok=True)
    return updated
