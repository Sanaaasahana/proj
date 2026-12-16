"""Calibration sets: built from the calibration split, pinned, checked on load."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from edgeforge.calibration import (
    CalibrationError,
    batches,
    build_calibration_set,
    load_calibration_set,
)
from edgeforge.cli import main
from edgeforge.contracts.calibration import CalibrationSet, preprocessing_digest
from edgeforge.contracts.io import ContractError, dump_document, validate_document
from edgeforge.contracts.research import (
    DatasetSplit,
    DatasetSplits,
    SplitRegistry,
    SplitRole,
    hash_file,
)
from edgeforge.contracts.zoo import ImageInput
from edgeforge.detect import prepare
from edgeforge.zoo import load_registry

IMAGE_INPUT = load_registry().model("yolox-nano").image_input  # type: ignore[union-attr]


def _small(image_input: ImageInput = IMAGE_INPUT, size: int = 32) -> ImageInput:
    data = image_input.model_dump(mode="json")
    data["preprocessing"].update(resize_width=size, resize_height=size)
    return ImageInput.model_validate(data)


SMALL = _small()


def _images(folder: Path, count: int) -> list[str]:
    """``count`` distinct random PNGs of varied sizes, plus a non-image file."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    digests = []
    for n in range(count):
        pixels = rng.integers(0, 256, size=(20 + n, 30 + 2 * n, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", pixels)
        assert ok
        path = folder / f"{n:03d}.png"
        path.write_bytes(encoded.tobytes())
        digests.append(hash_file(path))
    (folder / "notes.txt").write_text("not an image", encoding="utf-8")
    return digests


def _split(digests: list[str], role: SplitRole = SplitRole.CALIBRATION) -> DatasetSplit:
    return DatasetSplit.from_samples(role, digests)


def test_build_and_load_round_trip(tmp_path: Path) -> None:
    digests = _images(tmp_path / "images", 5)
    split = _split(digests[:4])  # the fifth image belongs to another split
    manifest = build_calibration_set(tmp_path / "images", "synthetic", split, SMALL, tmp_path / "c")
    assert manifest.shape == (4, 3, 32, 32)
    assert manifest.samples == split.samples
    assert manifest.split_digest == split.digest
    assert manifest.preprocessing_digest == preprocessing_digest(SMALL)

    loaded, data = load_calibration_set(tmp_path / "c", SMALL)
    assert loaded == manifest
    by_hash = {hash_file(p): p for p in (tmp_path / "images").glob("*.png")}
    for index, digest in enumerate(manifest.samples):
        pixels = cv2.imread(str(by_hash[digest]), cv2.IMREAD_COLOR)
        assert pixels is not None
        expected, _ = prepare(np.asarray(pixels, dtype=np.uint8), SMALL)
        np.testing.assert_array_equal(data[index], expected[0])
    assert [b.shape[0] for b in batches(data, 3)] == [3, 1]
    assert not (tmp_path / "c" / "inputs.npy.part").exists()


def test_same_inputs_give_the_same_id(tmp_path: Path) -> None:
    digests = _images(tmp_path / "images", 3)
    first = build_calibration_set(tmp_path / "images", "s", _split(digests), SMALL, tmp_path / "a")
    second = build_calibration_set(tmp_path / "images", "s", _split(digests), SMALL, tmp_path / "b")
    assert first.calibration_id == second.calibration_id
    other = build_calibration_set(
        tmp_path / "images", "s", _split(digests), _small(size=64), tmp_path / "x"
    )
    assert other.calibration_id != first.calibration_id


def test_max_samples_takes_the_first_hashes(tmp_path: Path) -> None:
    digests = _images(tmp_path / "images", 5)
    split = _split(digests)
    manifest = build_calibration_set(
        tmp_path / "images", "s", split, SMALL, tmp_path / "c", max_samples=2
    )
    assert manifest.samples == split.samples[:2]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("role", "not tuning"),
        ("max", "at least 1"),
        ("missing", "1 of 3 calibration images are not in"),
        ("occupied", "is not empty"),
    ],
)
def test_build_refusals(tmp_path: Path, change: str, message: str) -> None:
    digests = _images(tmp_path / "images", 3)
    split = _split(digests, SplitRole.TUNING if change == "role" else SplitRole.CALIBRATION)
    if change == "missing":
        sorted(tmp_path.joinpath("images").glob("*.png"))[0].unlink()
    out = tmp_path / "c"
    if change == "occupied":
        out.mkdir()
        (out / "x").write_text("x", encoding="utf-8")
    with pytest.raises(CalibrationError, match=message):
        build_calibration_set(
            tmp_path / "images",
            "s",
            split,
            SMALL,
            out,
            max_samples=0 if change == "max" else 256,
        )


def test_unreadable_image_leaves_no_partial_file(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    bad = images / "bad.png"
    bad.write_bytes(b"not a png")
    with pytest.raises(CalibrationError, match=r"bad\.png is not a readable image"):
        build_calibration_set(images, "s", _split([hash_file(bad)]), SMALL, tmp_path / "c")
    assert list((tmp_path / "c").iterdir()) == []


def test_load_detects_tampering_and_mismatch(tmp_path: Path) -> None:
    digests = _images(tmp_path / "images", 2)
    build_calibration_set(tmp_path / "images", "s", _split(digests), SMALL, tmp_path / "c")
    with pytest.raises(CalibrationError, match="different preprocessing"):
        load_calibration_set(tmp_path / "c", _small(size=64))
    data_file = tmp_path / "c" / "inputs.npy"
    raw = bytearray(data_file.read_bytes())
    raw[-1] ^= 0xFF
    data_file.write_bytes(bytes(raw))
    with pytest.raises(CalibrationError, match="calibration data has hash"):
        load_calibration_set(tmp_path / "c")
    data_file.unlink()
    with pytest.raises(CalibrationError, match="is missing"):
        load_calibration_set(tmp_path / "c")
    with pytest.raises(CalibrationError, match="cannot read the calibration manifest"):
        load_calibration_set(tmp_path / "nowhere")


def test_manifest_rules(tmp_path: Path) -> None:
    digests = _images(tmp_path / "images", 2)
    manifest = build_calibration_set(
        tmp_path / "images", "s", _split(digests), SMALL, tmp_path / "c"
    )
    data = manifest.model_dump(mode="json")
    for field, value, message in (
        ("data_sha256", "sha256:" + "1" * 64, "calibration_id does not match"),
        ("preprocessing_digest", "sha256:" + "1" * 64, "does not match image_input"),
        ("samples", list(reversed(data["samples"])), "sorted and unique"),
        ("shape", [3, 3, 32, 32], "shape has 3 samples"),
    ):
        with pytest.raises(ContractError, match=message):
            validate_document(CalibrationSet, {**data, field: value})


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    digests = _images(tmp_path / "images", 3)
    registry = SplitRegistry(
        schema_version=1,
        datasets=(
            DatasetSplits(
                name="synthetic",
                source="random PNGs",
                splits=(_split(digests[:2]), _split(digests[2:], SplitRole.FINAL_TEST)),
            ),
        ),
    )
    registry_path = tmp_path / "registry.yaml"
    registry_path.write_text(dump_document(registry, "yaml"), encoding="utf-8")
    base = ["data", "calibration", "--registry", str(registry_path), "--images"]
    base.append(str(tmp_path / "images"))
    assert main([*base, "--dataset", "synthetic", "--model", "nanodet-plus-m-320",
                 "--out", str(tmp_path / "c")]) == 0  # fmt: skip
    assert "2 samples [2, 3, 320, 320]" in capsys.readouterr().out
    contract = tmp_path / "contract.yaml"
    fixture = Path(__file__).resolve().parents[1] / "fixtures/contracts/v1/model-io-contract.yaml"
    contract.write_text(fixture.read_text(encoding="utf-8"), encoding="utf-8")
    assert main([*base, "--dataset", "synthetic", "--contract", str(contract),
                 "--out", str(tmp_path / "d"), "--max-samples", "1"]) == 0  # fmt: skip
    assert "1 samples [1, 3, 64, 64]" in capsys.readouterr().out
    for extra, message in (
        (["--dataset", "nope", "--model", "yolox-nano"], "no dataset 'nope'"),
        (["--dataset", "synthetic", "--model", "nope"], "unknown model 'nope'"),
    ):
        assert main([*base, *extra, "--out", str(tmp_path / "e")]) == 1
        assert message in capsys.readouterr().err
    yaml.safe_load(registry_path.read_text(encoding="utf-8"))
