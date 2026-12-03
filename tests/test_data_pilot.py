import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "data_pilot", Path(__file__).parents[1] / "scripts/data_pilot.py"
)
data_pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(data_pilot)


def fixture_file(name, array, file_id):
    stream = io.BytesIO()
    np.save(stream, array)
    payload = gzip.compress(stream.getvalue())
    return {
        "id": file_id,
        "name": name,
        "size": len(payload),
        "computed_md5": hashlib.md5(payload).hexdigest(),
        "download_url": f"https://ndownloader.figshare.com/files/{file_id}",
    }, payload


def test_plan_and_download_with_verified_pairs(tmp_path):
    files, payloads = [], {}
    for index, specimen in enumerate(("M3_005", "F24_008", "H9_002"), 1):
        for kind, array in (
            ("image", np.ones((2, 2, 2), dtype=np.uint16)),
            ("masks", np.ones((2, 2, 2), dtype=np.uint8)),
        ):
            record, payload = fixture_file(
                f"{specimen}_{kind}_0001.npy.gz", array, len(files) + 1
            )
            files.append(record)
            payloads[record["download_url"]] = payload
    metadata = {"id": 26540593, "license": {"name": "CC0"}, "files": files}
    pairs = data_pilot.plan(metadata, ["M3_005", "F24_008", "H9_002"], 100000)
    assert len(pairs) == 3
    assert not list(tmp_path.iterdir())
    data_pilot.download(pairs, tmp_path / "pilot", payloads.__getitem__)
    manifest = json.loads((tmp_path / "pilot" / "manifest.json").read_text())
    assert manifest["scientific"] is False
    assert len(manifest["rows"]) == 3
    assert manifest["rows"][0]["voxel_size_um"] is None
    assert (tmp_path / "pilot" / "ledger.json").exists()


def test_rejects_bad_metadata_and_checksum(tmp_path):
    image, payload = fixture_file("M3_005_image_0001.npy.gz", np.ones((2, 2, 2)), 1)
    mask, mask_payload = fixture_file("M3_005_masks_0001.npy.gz", np.ones((2, 2, 2)), 2)
    files = [image, mask]
    for specimen in ("F24_008", "H9_002"):
        for record in (image, mask):
            clone = dict(
                record,
                name=record["name"].replace("M3_005", specimen),
                id=len(files) + 1,
            )
            clone["download_url"] = (
                f"https://ndownloader.figshare.com/files/{clone['id']}"
            )
            files.append(clone)
    metadata = {"id": 26540593, "license": {"name": "CC0"}, "files": files}
    names = ["M3_005", "F24_008", "H9_002"]
    with pytest.raises(ValueError, match="budget"):
        data_pilot.plan(metadata, names, 1)
    pairs = data_pilot.plan(metadata, names, 100000)
    with pytest.raises(ValueError, match="MD5"):
        data_pilot.download(pairs, tmp_path / "bad", lambda _: payload[:-1] + b"x")
    assert not (tmp_path / "bad").exists()
    mask["computed_md5"] = hashlib.md5(mask_payload).hexdigest()
    with pytest.raises(ValueError, match="distinct"):
        data_pilot.plan(metadata, [names[0]] * 3, 100000)
