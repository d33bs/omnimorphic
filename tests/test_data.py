import json

import numpy as np
import pytest

from omnimorphic import data


def test_prepare_image_and_checksum():
    image = np.arange(8, dtype=np.uint16).reshape(2, 2, 2)
    raw, normalized, spacing, rule = data.prepare_image(image, voxel_size_um=(2, 1, 1))
    assert raw is image
    assert normalized.dtype == np.float32
    assert normalized.min() == 0 and normalized.max() == 1
    assert spacing == (2.0, 1.0, 1.0)
    assert rule["method"] == "percentile"
    assert np.array_equal(data.prepare_image(image)[1], data.prepare_image(image)[1])
    assert data.array_checksum(image) == data.array_checksum(image.copy())
    assert data.array_checksum(image) != data.array_checksum(image.astype(np.float32))
    assert data.array_checksum(image) != data.array_checksum(image.reshape(1, 2, 4))


@pytest.mark.parametrize(
    "image,axes",
    [
        (np.empty((0, 2, 2)), "ZYX"),
        (np.ones((2, 2)), "ZYX"),
        (np.ones((2, 2, 2)), "XYZ"),
        (np.array([[[np.nan]]]), "ZYX"),
        (np.array([[[True]]]), "ZYX"),
    ],
)
def test_prepare_image_rejects_invalid(image, axes):
    with pytest.raises(ValueError):
        data.prepare_image(image, axes=axes)


def test_constant_image_and_label_validation():
    assert np.all(data.prepare_image(np.full((2, 2, 2), 7))[1] == 0)
    labels = data.prepare_labels(np.array([[[0, 1]]], dtype=np.int64), (1, 1, 2))
    assert labels.dtype == np.uint32
    for bad in [
        np.array([[[-1]]]),
        np.array([[[2**32]]]),
        np.array([[[True]]]),
        np.array([[[1.5]]]),
    ]:
        with pytest.raises(ValueError):
            data.prepare_labels(bad, bad.shape)
    with pytest.raises(ValueError):
        data.prepare_labels(labels, (2, 2, 2))


def test_read_npy_and_zarr(tmp_path):
    array = np.arange(8).reshape(2, 2, 2)
    np.save(tmp_path / "image.npy", array)
    assert np.array_equal(data.read_volume(tmp_path / "image.npy"), array)
    import zarr

    root = zarr.open_group(str(tmp_path / "image.zarr"), mode="w")
    root.create_dataset("0", data=array)
    root.attrs["multiscales"] = [{"datasets": [{"path": "0"}]}]
    assert np.array_equal(data.read_volume(tmp_path / "image.zarr"), array)
    with pytest.raises(ValueError):
        data.read_volume(tmp_path / "image.zarr", array_path="missing")


def test_manifest_split_and_provenance(tmp_path):
    rows = [
        {
            "image_id": f"i{i}",
            "specimen_id": f"s{i}",
            "split": split,
            "image": "image.npy",
            "labels": "labels.npy",
            "baseline": "baseline.npy",
            "voxel_size_um": [2, 1, 1],
            "baseline_source": "locked-model-v1",
            "baseline_exposed_specimens": [],
        }
        for i, split in enumerate(("train", "validation", "test"))
    ]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"scientific": True, "rows": rows}))
    result = data.load_manifest(path)
    assert len(result) == 3
    assert result[0].image == tmp_path / "image.npy"
    assert result[0].voxel_size_um == (2.0, 1.0, 1.0)
    rows[2]["specimen_id"] = "s0"
    path.write_text(json.dumps({"scientific": True, "rows": rows}))
    with pytest.raises(ValueError, match="specimen"):
        data.load_manifest(path)
    rows[2]["specimen_id"] = "s2"
    del rows[2]["baseline_exposed_specimens"]
    path.write_text(json.dumps({"scientific": True, "rows": rows}))
    with pytest.raises(ValueError, match="baseline"):
        data.load_manifest(path)


def test_zarr_declared_axes_conflict(tmp_path):
    import zarr

    root = zarr.open_group(str(tmp_path / "wrong.zarr"), mode="w")
    root.create_dataset("0", data=np.ones((2, 2, 2)))
    root.attrs["multiscales"] = [
        {"axes": [{"name": name} for name in "XYZ"], "datasets": [{"path": "0"}]}
    ]
    with pytest.raises(ValueError, match="axes"):
        data.read_volume(tmp_path / "wrong.zarr")
