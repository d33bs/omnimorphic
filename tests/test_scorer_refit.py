import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
SHAPES = ((8, 44, 48), (8, 40, 40), (10, 52, 46), (9, 42, 44))  # unlike each other


def _write_frames(tmp_path, rows):
    data = tmp_path / "data"
    data.mkdir()
    for row, shape in zip(rows, SHAPES[: len(rows)], strict=True):
        z = np.indices(shape)
        blob = np.asfortranarray((sum(v**2 for v in z) < 160).astype(np.uint16) * 200)
        np.save(data / f"{row['frame']}.image.npy", blob, allow_pickle=False)
        np.save(
            data / f"{row['frame']}.masks.npy",
            (blob > 0).astype(np.uint8),
            allow_pickle=False,
        )
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps({"rows": rows}))
    return manifest, data


def _tiny_model(tmp_path):
    pytest.importorskip("torch")

    from omnimorphic.unet import Volume, save_segmenter, train_segmenter

    model, _ = train_segmenter(
        [
            Volume.from_arrays(
                np.full((8, 16, 16), 0.3, np.float32),
                np.zeros((8, 16, 16), np.uint32),
                (1.0, 1.0, 1.0),
            )
        ],
        steps=1,
        patch=(8, 16, 16),
        width=4,
        seed=0,
        batch_size=1,
    )
    weights = tmp_path / "segmenter.safetensors"
    save_segmenter(model, weights, {"steps": 1, "seed": 0})
    return weights


def _predict(tmp_path, rows, output, extra=()):
    manifest, data = _write_frames(tmp_path, rows)
    weights = _tiny_model(tmp_path)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/scorer_refit.py"),
            "predict",
            "--segmenter",
            str(weights),
            "--frames",
            str(manifest),
            "--data",
            str(data),
            "--output",
            str(output),
            *extra,
        ],
        check=True,
        timeout=240,
    )
    return manifest, data, weights


def test_predict_baselines_writes_masks_ledger_and_manifests(tmp_path):
    pytest.importorskip("torch")
    rows = [
        {"frame": "A_001", "group": "ga", "split": "train"},
        {"frame": "B_001", "group": "gb", "split": "evaluation"},
        {"frame": "C_001", "group": "gc", "split": "evaluation"},
    ]
    out = tmp_path / "out"
    _manifest, data, weights = _predict(tmp_path, rows, out)
    baselines = sorted(p.name for p in out.glob("*.baseline.npy"))
    assert baselines == [
        "A_001.baseline.npy",
        "B_001.baseline.npy",
        "C_001.baseline.npy",
    ]
    for name, row in zip(baselines, rows, strict=True):
        assert np.load(out / name).shape == SHAPES[rows.index(row)]
    ledger = dict(
        line.split()[::-1]
        for line in (out / "baselines.sha256").read_text().splitlines()
    )
    assert set(ledger) == set(baselines)
    for name in baselines:
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == ledger[name]
    train = json.loads((out / "scorer-train.json").read_text())
    assert train["scientific"] is False
    row = train["rows"][0]
    assert row["image_id"] == "A_001" and row["split"] == "train"
    assert row["specimen_id"] == "ga"
    assert row["baseline"].startswith("A_001.baseline.npy")
    assert (out / row["baseline"]).exists()
    assert row["image"].endswith("A_001.image.npy")
    assert Path(row["image"]).read_bytes() == (data / "A_001.image.npy").read_bytes()
    evaluate = json.loads((out / "scorer-eval.json").read_text())
    assert [r["image_id"] for r in evaluate["rows"]] == ["A_001", "B_001", "C_001"]
    roles = {r["image_id"]: r["split"] for r in evaluate["rows"]}
    assert roles == {"A_001": "train", "B_001": "validation", "C_001": "test"}
    assert evaluate["rows"][-1]["specimen_id"] == "gc"
    assert "segmenter" in evaluate["rows"][-1]["baseline_source"]
    assert evaluate["rows"][-1]["baseline_exposed_specimens"] == []
    assert evaluate["scientific"] is False
    assert evaluate["baseline_provenance_opt_out"] is True
    prediction = json.loads((out / "prediction.json").read_text())
    assert (
        prediction["segmenter_sha256"]
        == hashlib.sha256(weights.read_bytes()).hexdigest()
    )
    # The manifests must load directly for the CLI trainer, with per-frame paths.
    from omnimorphic.data import load_manifest

    for name in ("scorer-train.json", "scorer-eval.json"):
        for manifest_row in load_manifest(out / name):
            assert manifest_row.image.exists()
            assert manifest_row.labels.exists() and manifest_row.baseline.exists()
            image, labels, baseline, _ = manifest_row.load()
            assert image.shape == labels.shape == baseline.shape


def test_predict_labels_the_segmenter_in_the_manifests(tmp_path):
    pytest.importorskip("torch")
    rows = [
        {"frame": "A_001", "group": "ga", "split": "train"},
        {"frame": "B_001", "group": "gb", "split": "evaluation"},
        {"frame": "C_001", "group": "gc", "split": "evaluation"},
    ]
    (tmp_path / "d").mkdir()
    (tmp_path / "n").mkdir()
    default = tmp_path / "default"
    _predict(tmp_path / "d", rows, default)
    named = tmp_path / "named"
    _predict(tmp_path / "n", rows, named, ["--segmenter-name", "wide U-Net (job 144)"])

    def source(out):
        document = json.loads((out / "scorer-eval.json").read_text())
        return document["rows"][-1]["baseline_source"], document["note"]

    assert source(default)[0].startswith("job 90 U-Net segmenter (weights ")
    assert "job 90 U-Net segmenter" in source(default)[1]
    assert source(named)[0].startswith("wide U-Net (job 144) (weights ")
    assert "job 90" not in source(named)[0] + source(named)[1]
    assert "wide U-Net (job 144)" in source(named)[1]


def test_cli_train_succeeds_on_generated_manifests(tmp_path):
    pytest.importorskip("torch")
    from omnimorphic.data import load_manifest
    from omnimorphic.learning import LearnedBundle

    rows = [
        {"frame": "A_001", "group": "ga", "split": "train"},
        {"frame": "B_001", "group": "gb", "split": "evaluation"},
        {"frame": "C_001", "group": "gc", "split": "evaluation"},
    ]
    out = tmp_path / "smoke"
    _predict(tmp_path, rows, out)
    for row in load_manifest(out / "scorer-train.json"):
        assert row.image.exists() and row.baseline.exists()
    weights = tmp_path / "scorers.safetensors"
    trained = subprocess.run(
        [
            sys.executable,
            "-m",
            "omnimorphic.cli",
            "train",
            "--device",
            "cpu",
            "--manifest",
            str(out / "scorer-train.json"),
            "--steps",
            "1",
            "--width",
            "4",
            "--seed",
            "0",
            "--output",
            str(weights),
        ],
        capture_output=True,
        text=True,
        timeout=280,
        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
    )
    assert trained.returncode == 0, trained.stderr[-600:]
    LearnedBundle.load(weights, device="cpu")
    evaluated = subprocess.run(
        [
            sys.executable,
            "-m",
            "omnimorphic.cli",
            "evaluate",
            "--device",
            "cpu",
            "--engineering-only",
            "--manifest",
            str(out / "scorer-eval.json"),
            "--weights",
            str(weights),
            "--seed",
            "0",
            "--output",
            str(out / "metrics.json"),
        ],
        capture_output=True,
        text=True,
        timeout=480,
        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
    )
    assert evaluated.returncode == 0, evaluated.stderr[-600:]
    verified = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/scorer_refit.py"),
            "verify",
            "--frames",
            str(tmp_path / "inputs.json"),
            "--metrics",
            str(out / "metrics.json"),
            "--weights",
            str(weights),
            "--segmenter",
            str(tmp_path / "segmenter.safetensors"),
            "--baselines",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert verified.returncode == 0, verified.stderr[-600:]
    report = json.loads((out / "verified.json").read_text())
    assert report["frames"] == ["C_001"] and report["read_back"] == "passed"


def test_verify_rejects_metrics_that_do_not_cover_the_evaluation_frames(tmp_path):
    pytest.importorskip("torch")

    from omnimorphic.learning import TrainingVolume, train_bundle

    rows = [
        {"frame": "A_001", "group": "ga", "split": "train"},
        {"frame": "B_001", "group": "gb", "split": "evaluation"},
        {"frame": "C_001", "group": "gc", "split": "evaluation"},
    ]
    baselines = tmp_path / "baselines"
    manifest, _, weights = _predict(tmp_path, rows, baselines)
    labels = np.indices((6, 24, 24))[0] < 3
    volume = TrainingVolume(
        (labels * 0.6 + 0.2).astype(np.float32),
        labels.astype(np.uint32),
        labels.astype(np.uint32),
        (1.0, 1.0, 1.0),
        None,
    )
    bundle = train_bundle(
        [volume], validation=[], device="cpu", steps=1, width=4, seed=0
    )
    scorers = tmp_path / "scorers.safetensors"
    bundle.save(scorers)
    images = [
        {
            "image_id": "C_001",
            "specimen_id": "gc",
            "pq": 0.3,
            "fp": 1,
            "fn": 0,
            "volume_error_um3": 0.0,
            "diameter_error_um": 0.0,
        }
    ]
    methods = {
        key: {"pq": 0.3, "images": images}
        for key in ("E0", "E1", "E2", "E3", "E4", "E5")
    }
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"test": {"methods": methods}}))
    verify_args = [
        "verify",
        "--frames",
        str(manifest),
        "--metrics",
        str(metrics),
        "--weights",
        str(scorers),
        "--segmenter",
        str(weights),
        "--baselines",
        str(baselines),
    ]
    broken = json.loads(metrics.read_text())
    del broken["test"]["methods"]["E4"]
    metrics.write_text(json.dumps(broken))
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/scorer_refit.py"), *verify_args],
            check=True,
            timeout=60,
            capture_output=True,
        )
    metrics.write_text(json.dumps({"test": {"methods": methods}}))
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/scorer_refit.py"), *verify_args],
        check=True,
        timeout=60,
    )
    verified = json.loads((baselines / "verified.json").read_text())
    assert verified["frames"] == ["C_001"] and verified["read_back"] == "passed"

    # A reused baselines directory already holds a receipt; a new run must write
    # its own and must not touch (or fail on) the shared one.
    shared = (baselines / "verified.json").read_text()
    receipt = tmp_path / "run" / "verified.json"
    receipt.parent.mkdir()
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/scorer_refit.py"),
            *verify_args,
            "--receipt",
            str(receipt),
        ],
        check=True,
        timeout=60,
    )
    assert json.loads(receipt.read_text())["read_back"] == "passed"
    assert (baselines / "verified.json").read_text() == shared


def test_predict_reads_frames_across_two_data_dirs(tmp_path):
    pytest.importorskip("torch")
    rows = [
        {"frame": "A_001", "group": "ga", "split": "train"},
        {"frame": "B_001", "group": "gb", "split": "evaluation"},
        {"frame": "C_001", "group": "gc", "split": "evaluation"},
    ]
    manifest, data = _write_frames(tmp_path, rows)
    fetched = data / "fetched"
    fetched.mkdir()
    for kind in ("image", "masks"):
        (data / f"C_001.{kind}.npy").rename(fetched / f"C_001.{kind}.npy")
    weights = _tiny_model(tmp_path)
    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/scorer_refit.py"),
            "predict",
            "--segmenter",
            str(weights),
            "--frames",
            str(manifest),
            "--data",
            str(data),
            "--data",
            str(fetched),
            "--output",
            str(out),
        ],
        check=True,
        timeout=240,
    )
    manifest_rows = json.loads((out / "scorer-train.json").read_text())["rows"]
    assert manifest_rows[0]["image"].endswith("A_001.image.npy")
    eval_rows = json.loads((out / "scorer-eval.json").read_text())["rows"]
    assert eval_rows[-1]["image"].endswith("fetched/C_001.image.npy")


def test_manifest_generation_rejects_split_overlap(tmp_path):
    from omnimorphic.segmenter_pilot import pilot_rows

    manifest = tmp_path / "inputs.json"
    manifest.write_text(
        json.dumps(
            {
                "rows": [
                    {"frame": "A_001", "group": "same", "split": "train"},
                    {"frame": "B_001", "group": "same", "split": "evaluation"},
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="share a group"):
        pilot_rows(manifest)


def _eval_manifest(path):
    def row(frame, role):
        return {
            "image_id": frame,
            "specimen_id": f"group-{frame}",
            "split": role,
            "image": f"{frame}.image.npy",
            "labels": f"{frame}.masks.npy",
            "baseline": f"{frame}.baseline.npy",
        }

    rows = [
        row("A1", "train"),
        row("A2", "train"),
        row("A3", "train"),
        row("V1", "validation"),
        row("T1", "test"),
        row("T2", "test"),
        row("T3", "test"),
    ]
    path.write_text(json.dumps({"note": "n", "scientific": False, "rows": rows}))


def _smoke_eval(tmp_path, *extra):
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/scorer_refit.py"),
            "smoke-eval",
            "--eval-manifest",
            str(tmp_path / "eval.json"),
            "--output",
            str(tmp_path / "smoke.json"),
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_smoke_eval_keeps_two_train_rows_and_relabels_two_test_frames(tmp_path):
    _eval_manifest(tmp_path / "eval.json")
    result = _smoke_eval(tmp_path, "--validation", "T1", "--test", "T3")
    assert result.returncode == 0, result.stderr[-400:]
    document = json.loads((tmp_path / "smoke.json").read_text())
    roles = {row["image_id"]: row["split"] for row in document["rows"]}
    assert roles == {"A1": "train", "A2": "train", "T1": "validation", "T3": "test"}
    assert document["scientific"] is False


def test_smoke_eval_rejects_bad_requests(tmp_path):
    _eval_manifest(tmp_path / "eval.json")
    same = _smoke_eval(tmp_path, "--validation", "T1", "--test", "T1")
    assert same.returncode != 0 and "different" in same.stderr
    train = _smoke_eval(tmp_path, "--validation", "A1", "--test", "T2")
    assert train.returncode != 0 and "not an evaluation frame" in train.stderr
    missing = _smoke_eval(tmp_path, "--validation", "T1", "--test", "ZZ")
    assert missing.returncode != 0 and "not an evaluation frame" in missing.stderr


def test_smoke_eval_refuses_to_overwrite(tmp_path):
    _eval_manifest(tmp_path / "eval.json")
    assert _smoke_eval(tmp_path, "--validation", "T1", "--test", "T2").returncode == 0
    again = _smoke_eval(tmp_path, "--validation", "T1", "--test", "T2")
    assert again.returncode != 0


def test_smoke_eval_resolves_baseline_paths_against_the_source_manifest(tmp_path):
    source = tmp_path / "baselines"
    source.mkdir()
    _eval_manifest(source / "eval.json")
    output = tmp_path / "elsewhere"
    output.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/scorer_refit.py"),
            "smoke-eval",
            "--eval-manifest",
            str(source / "eval.json"),
            "--validation",
            "T1",
            "--test",
            "T3",
            "--output",
            str(output / "smoke.json"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr[-400:]
    rows = json.loads((output / "smoke.json").read_text())["rows"]
    for row in rows:
        assert Path(row["baseline"]).is_absolute()
        assert Path(row["baseline"]).parent == source.resolve()


def _train_manifest(folder, names):
    folder.mkdir()
    rows = [
        {"image_id": n, "split": "train", "baseline": f"{n}.baseline.npy"}
        for n in names
    ]
    path = folder / "scorer-train.json"
    path.write_text(json.dumps({"note": "x", "scientific": False, "rows": rows}))
    return path


def test_limit_train_runs_without_torch():
    # The helper subcommands never touch torch; only predict needs the network.
    # A fresh interpreter that refuses to import torch mirrors the torch-free
    # CI job, which failed at exactly this import of the script's module.
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                (
                    "import sys, importlib.abc",
                    "class Blocker(importlib.abc.MetaPathFinder):",
                    "    def find_spec(self, name, path=None, target=None):",
                    "        if name == 'torch' or name.startswith('torch.'):",
                    "            raise ModuleNotFoundError('torch is blocked', name=name)",
                    "sys.meta_path.insert(0, Blocker())",
                    "import importlib.util as _util",
                    f"_spec = _util.spec_from_file_location('scorer_refit', {str(ROOT / 'scripts/scorer_refit.py')!r})",
                    "_module = _util.module_from_spec(_spec)",
                    "_spec.loader.exec_module(_module)",
                )
            ),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr


def _limit(source, output, count):
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/scorer_refit.py"),
            "limit-train",
            "--manifest",
            str(source),
            "--count",
            str(count),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_limit_train_keeps_the_first_rows_with_absolute_baseline_paths(tmp_path):
    source = _train_manifest(tmp_path / "base", ["A", "B", "C"])
    result = _limit(source, tmp_path / "out.json", 2)
    assert result.returncode == 0, result.stderr[-300:]
    document = json.loads((tmp_path / "out.json").read_text())
    assert [r["image_id"] for r in document["rows"]] == ["A", "B"]
    assert document["scientific"] is False and document["note"] == "x"
    for row in document["rows"]:
        assert Path(row["baseline"]).is_absolute()
        assert Path(row["baseline"]).parent == (tmp_path / "base").resolve()


def test_limit_train_refuses_bad_counts_and_existing_output(tmp_path):
    source = _train_manifest(tmp_path / "base", ["A", "B"])
    for count in (0, 3):
        assert _limit(source, tmp_path / f"o{count}.json", count).returncode != 0
        assert not (tmp_path / f"o{count}.json").exists()
    assert _limit(source, tmp_path / "ok.json", 2).returncode == 0
    assert _limit(source, tmp_path / "ok.json", 2).returncode != 0


def test_predict_can_mark_more_evaluation_frames_as_validation(tmp_path):
    pytest.importorskip("torch")
    rows = [
        {"frame": "A_001", "group": "ga", "split": "train"},
        {"frame": "B_001", "group": "gb", "split": "evaluation"},
        {"frame": "C_001", "group": "gc", "split": "evaluation"},
        {"frame": "D_001", "group": "gd", "split": "evaluation"},
    ]
    out = tmp_path / "out"
    _predict(tmp_path, rows, out, ["--validation", "D_001"])
    evaluate = json.loads((out / "scorer-eval.json").read_text())
    roles = {r["image_id"]: r["split"] for r in evaluate["rows"]}
    assert roles == {
        "A_001": "train",
        "B_001": "validation",
        "C_001": "test",
        "D_001": "validation",
    }


def test_predict_rejects_a_validation_frame_that_is_not_an_evaluation_frame(tmp_path):
    pytest.importorskip("torch")
    rows = [
        {"frame": "A_001", "group": "ga", "split": "train"},
        {"frame": "B_001", "group": "gb", "split": "evaluation"},
        {"frame": "C_001", "group": "gc", "split": "evaluation"},
    ]
    for bad in ("A_001", "Z_999"):
        (tmp_path / bad).mkdir()
        with pytest.raises(subprocess.CalledProcessError):
            _predict(
                tmp_path / bad, rows, tmp_path / f"out-{bad}", ["--validation", bad]
            )
