import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import zarr

from omnimorphic import Omnimorphic


def test_round_trip_preserves_raw_image_labels_and_links(tmp_path):
    image = np.zeros((7, 9, 11), dtype=np.uint16)
    image[2:5, 2:7, 3:8] = 60000
    labels = (image > 0).astype(np.uint32) * 19
    result = Omnimorphic().predict(
        image, axes="ZYX", voxel_size_um=(2, 0.5, 0.3), initial_labels=labels
    )
    output = tmp_path / "result"
    result.save(output)
    root = zarr.open_group(output / "image.ome.zarr", mode="r")
    np.testing.assert_array_equal(root["0"][:], image)
    np.testing.assert_array_equal(root["labels/baseline/0"][:], labels)
    np.testing.assert_array_equal(root["labels/omnimorphic/0"][:], result.labels)
    assert root["labels"].attrs["labels"] == ["baseline", "omnimorphic"]
    meta = root["labels/omnimorphic"].attrs["multiscales"][0]
    assert meta["datasets"][0]["coordinateTransformations"][0]["scale"] == [2, 0.5, 0.3]
    objects = pq.read_table(output / "objects.parquet")
    assert objects["label_id"].to_pylist() == sorted(
        set(np.unique(result.labels)) - {0}
    )
    hypotheses = pq.read_table(output / "hypotheses.parquet")
    alternatives = zarr.open_group(output / "alternatives.zarr", mode="r")
    for row in hypotheses.to_pylist():
        key = row["mask_reference"].split("::", 1)[1]
        assert list(alternatives[key].shape) == [row[f"size_{a}"] for a in "zyx"]
        assert alternatives[key].attrs["axes"] == "ZYX"
    assert pq.read_table(output / "object_lineage.parquet").num_rows >= 1
    provenance = json.loads((output / "run.json").read_text())
    assert provenance["axes"] == "ZYX" and provenance["input_checksum"]
    with pytest.raises(FileExistsError):
        result.save(output)


def test_independent_ome_zarr_reader(tmp_path):
    pytest.importorskip("ome_zarr")
    from ome_zarr.io import parse_url
    from ome_zarr.reader import Reader

    raw = np.arange(315, dtype=np.uint16).reshape(5, 7, 9)
    labels = (raw > 200).astype(np.uint32)
    model = Omnimorphic().predict(raw, voxel_size_um=(2, 1, 0.5), initial_labels=labels)
    path = model.save(tmp_path / "pred") / "image.ome.zarr"
    location = parse_url(path, mode="r")
    assert location is not None
    arrays = {
        node.zarr.path.rsplit("/", 1)[-1]: node.data[0].compute()
        for node in Reader(location)()
        if node.data
    }
    np.testing.assert_array_equal(arrays["image.ome.zarr"], raw)
    np.testing.assert_array_equal(arrays["baseline"], labels)
    np.testing.assert_array_equal(arrays["omnimorphic"], model.labels)


def test_empty_pixel_space_result_has_typed_tables_and_no_micrometer_units(tmp_path):
    image = np.zeros((3, 5, 7), dtype=np.uint16)
    with pytest.warns(UserWarning, match="voxel"):
        result = Omnimorphic().predict(image)
    result.save(tmp_path / "result")
    assert not result.labels.any()
    assert result.objects.num_rows == 0 and result.hypotheses.num_rows == 0
    fields = result.objects.schema.names
    assert "volume_um3" in fields and "review_flag" in fields
    root = zarr.open_group(tmp_path / "result" / "image.ome.zarr", mode="r")
    axes = root.attrs["multiscales"][0]["axes"]
    assert [item["name"] for item in axes] == ["z", "y", "x"]
    assert all("unit" not in item for item in axes)
