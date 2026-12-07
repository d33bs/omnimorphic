import json

import numpy as np
import pytest

from omnimorphic.benchmark import run_benchmark


class Bundle:
    renderer_steps = 1

    def __init__(self):
        self.scorer_steps = {"direct": 1, "predictive": 1}
        self.seen = []

    def render(self, labels, spacing):
        return (labels > 0).astype(np.float32)

    def score(self, method, region, image, spacing):
        self.seen.append(
            (
                method,
                region.region_id,
                tuple(c.hypothesis_id for c in region.candidates),
            )
        )
        return [float(i) for i, _ in enumerate(region.candidates)], [0.0] * len(
            region.candidates
        )


def _manifest(tmp_path):
    image = np.zeros((3, 5, 9), np.float32)
    labels = np.zeros_like(image, dtype=np.uint32)
    labels[1, 2, 1:3] = 1
    labels[1, 2, 6:8] = 2
    rows = []
    for split in ("train", "validation", "test"):
        for kind, data in [("image", image), ("labels", labels), ("baseline", labels)]:
            np.save(tmp_path / f"{split}-{kind}.npy", data)
        rows.append(
            {
                "image_id": split,
                "specimen_id": split,
                "split": split,
                "image": f"{split}-image.npy",
                "labels": f"{split}-labels.npy",
                "baseline": f"{split}-baseline.npy",
                "voxel_size_um": [1, 1, 1],
                "baseline_source": "manual",
                "baseline_exposed_specimens": [],
            }
        )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"rows": rows, "scientific": False}))
    return path


def test_scientific_refusal_and_shared_candidates(tmp_path):
    path = _manifest(tmp_path)
    bundle = Bundle()
    with pytest.raises(ValueError, match="scientific"):
        run_benchmark(path, bundle)
    result = run_benchmark(path, bundle, engineering_only=True)
    assert set(result["test"]["methods"]) == {f"E{i}" for i in range(9)}
    assert result["test"]["methods"]["E0"]["pq"] == 1
    assert "local proposal oracle" in result["method_notes"]["E5"]
    direct = [ids for method, _, ids in bundle.seen if method == "direct"]
    predictive = [ids for method, _, ids in bundle.seen if method == "predictive"]
    assert direct == predictive
    json.dumps(result, allow_nan=False)


def test_progress_reports_each_stage_and_does_not_change_the_result(tmp_path):
    path = _manifest(tmp_path)
    plain = run_benchmark(path, Bundle(), engineering_only=True)
    messages = []
    reported = run_benchmark(
        path, Bundle(), engineering_only=True, progress=messages.append
    )
    assert reported == plain
    text = "\n".join(messages)
    assert "scored validation validation" in text and "scored test test" in text
    assert "chose gates" in text and "evaluated test" in text
    assert all(" s" in message for message in messages)
    scored = [m for m in messages if m.startswith("scored ")]
    assert all("regions" in m for m in scored)


def _dense_pairs(reference, prediction, valid):
    """The original all-pairs loop, kept as the oracle for the fast version."""
    from scipy.optimize import linear_sum_assignment

    ref = reference[valid]
    pred = prediction[valid]
    a = np.unique(ref[ref > 0])
    b = np.unique(pred[pred > 0])
    matrix = np.zeros((len(a), len(b)))
    for i, x in enumerate(a):
        xm = ref == x
        for j, y in enumerate(b):
            ym = pred == y
            matrix[i, j] = int(np.count_nonzero(xm & ym)) / max(
                1, int(np.count_nonzero(xm | ym))
            )
    if not matrix.size:
        return [], len(a), len(b)
    ri, pi = linear_sum_assignment(np.where(matrix > 0.5, -matrix, 1.0))
    return (
        [
            (int(a[i]), int(b[j]))
            for i, j in zip(ri, pi, strict=True)
            if matrix[i, j] > 0.5
        ],
        len(a),
        len(b),
    )


def _blobs(rng, shape, count, jitter=0):
    labels = np.zeros(shape, np.uint32)
    for n in range(1, count + 1):
        z, y, x = (rng.integers(0, s) for s in shape)
        size = rng.integers(2, 5)
        labels[z : z + 1 + size // 2, y : y + size + jitter, x : x + size + jitter] = (
            n * 7
        )  # ids are not 1..n, to catch index/id mix-ups
    return labels


@pytest.mark.parametrize("seed", range(6))
def test_fast_pairs_match_the_original_loop(seed):
    from omnimorphic.benchmark import _pairs

    rng = np.random.default_rng(seed)
    shape = (4, 24, 24)
    reference = _blobs(rng, shape, 9)
    prediction = _blobs(rng, shape, 11, jitter=1)
    prediction[reference == 14] = 21  # a near-exact overlap that must match
    valid = rng.random(shape) > 0.1
    assert _pairs(reference, prediction, valid) == _dense_pairs(
        reference, prediction, valid
    )


def test_fast_pairs_handle_empty_volumes():
    from omnimorphic.benchmark import _pairs

    empty = np.zeros((3, 8, 8), np.uint32)
    some = np.zeros_like(empty)
    some[1, 2:4, 2:4] = 5
    valid = np.ones(empty.shape, bool)
    for reference, prediction in ((empty, some), (some, empty), (empty, empty)):
        assert _pairs(reference, prediction, valid) == _dense_pairs(
            reference, prediction, valid
        )


def test_fast_pairs_run_in_a_blink_on_a_realistic_label_count():
    import time

    from omnimorphic.benchmark import _pairs

    rng = np.random.default_rng(0)
    shape = (20, 220, 220)
    reference = _blobs(rng, shape, 110)
    prediction = _blobs(rng, shape, 130, jitter=1)
    valid = np.ones(shape, bool)
    started = time.perf_counter()
    _pairs(reference, prediction, valid)
    assert time.perf_counter() - started < 1.0


def test_diagnostics_record_every_candidate_and_do_not_change_the_result(tmp_path):
    path = _manifest(tmp_path)
    plain = run_benchmark(path, Bundle(), engineering_only=True)
    records = []
    recorded = run_benchmark(path, Bundle(), engineering_only=True, diagnostics=records)
    assert recorded == plain
    assert {r["split"] for r in records} == {"validation", "test"}
    for record in records:
        assert record["image_id"] in {"validation", "test"}
        first = record["candidates"][0]
        assert first["action"] == "keep"
        for candidate in record["candidates"]:
            assert 0.0 <= candidate["truth_pq"] <= 1.0
            assert set(candidate["scores"]) == {f"E{i}" for i in range(1, 9)}
            assert set(candidate["decisions"]) == {f"E{i}" for i in range(1, 9)}
    json.dumps(records, allow_nan=False)


def test_diagnostic_decisions_match_what_the_benchmark_applied(tmp_path):
    path = _manifest(tmp_path)
    records = []
    result = run_benchmark(path, Bundle(), engineering_only=True, diagnostics=records)
    for method in ("E1", "E2", "E3", "E4", "E5"):
        accepted = {"split": 0, "merge": 0}
        for record in records:
            if record["split"] != "test":
                continue
            for candidate in record["candidates"]:
                if candidate["decisions"][method] == "accepted" and (
                    candidate["action"] in accepted
                ):
                    accepted[candidate["action"]] += 1
        reported = result["test"]["methods"][method]["images"][0]
        assert accepted == {"split": reported["split"], "merge": reported["merge"]}
    # The fake scorer ranks later candidates higher, so some edit must be taken.
    taken = [
        c
        for r in records
        for c in r["candidates"]
        if c["decisions"]["E2"] == "accepted"
    ]
    assert taken and all(c["action"] != "keep" for c in taken)
    reasons = {c["decisions"]["E2"] for r in records for c in r["candidates"]}
    assert reasons <= {
        "accepted",
        "kept",
        "lower_score",
        "abstained",
        "no_change",
        "conflict",
        None,
    }


class OffsetBundle(Bundle):
    """Ranks deletes correctly but scores the right one slightly below keep."""

    def score(self, method, region, image, spacing):
        false_positive = region.region_id == "r3"  # the added object
        values = []
        for candidate in region.candidates:
            if candidate.action == "keep":
                values.append(0.0)
            elif candidate.action == "delete":
                values.append(-0.02 if false_positive else -0.5)
            else:
                values.append(-1.0)
        return values, [0.0] * len(values)


def _false_positive_manifest(tmp_path):
    path = _manifest(tmp_path)
    for split in ("train", "validation", "test"):
        baseline = np.load(tmp_path / f"{split}-baseline.npy").copy()
        baseline[1, 4, 3:5] = 3  # not in the reference: deleting it is correct
        np.save(tmp_path / f"{split}-baseline.npy", baseline)
    return path


def test_calibration_is_off_by_default_and_leaves_settings_alone(tmp_path):
    result = run_benchmark(_manifest(tmp_path), Bundle(), engineering_only=True)
    for method in ("E1", "E2", "E3", "E4", "E5"):
        assert "action_bias" not in result["settings"][method]


def test_calibration_fits_biases_on_validation_for_every_scored_method(tmp_path):
    path = _false_positive_manifest(tmp_path)
    plain = run_benchmark(path, OffsetBundle(), engineering_only=True)
    calibrated = run_benchmark(
        path, OffsetBundle(), engineering_only=True, calibrate_actions=True
    )
    for method in ("E1", "E2", "E3", "E4"):
        assert set(calibrated["settings"][method]["action_bias"]) == {
            "delete",
            "grow",
            "erode",
            "merge",
            "split",
        }
    assert "action_bias" not in calibrated["settings"]["E5"]
    # Deleting the false positive raises validation PQ, so E4 takes a delete bias
    # that lifts its -0.02 gap over the gate, and the test frame improves.
    assert calibrated["settings"]["E4"]["action_bias"]["delete"] == 0.025
    assert (
        calibrated["test"]["methods"]["E4"]["pq"] > plain["test"]["methods"]["E4"]["pq"]
    )
    assert calibrated["test"]["methods"]["E0"] == plain["test"]["methods"]["E0"]
    json.dumps(calibrated, allow_nan=False)


def test_calibration_changes_nothing_when_no_offset_helps(tmp_path):
    path = _manifest(tmp_path)
    plain = run_benchmark(path, Bundle(), engineering_only=True)
    calibrated = run_benchmark(
        path, Bundle(), engineering_only=True, calibrate_actions=True
    )
    for method in ("E1", "E2", "E3", "E4"):
        assert set(calibrated["settings"][method]["action_bias"].values()) == {0.0}
    assert calibrated["test"] == plain["test"]
    assert calibrated["validation"] == plain["validation"]


class ResidualBundle(Bundle):
    """Scores are uninformative; the learned renderer fits the right delete best."""

    def score(self, method, region, image, spacing):
        self.seen.append(
            (
                method,
                region.region_id,
                tuple(c.hypothesis_id for c in region.candidates),
            )
        )
        residuals = []
        for candidate in region.candidates:
            if candidate.action == "keep":
                residuals.append(0.2)
            elif candidate.action == "delete" and region.region_id == "r3":
                residuals.append(0.1)  # deleting the false positive fits better
            else:
                residuals.append(0.5)
        return [0.0] * len(residuals), residuals


def test_e6_scores_candidates_by_the_learned_renderer_residual(tmp_path):
    path = _false_positive_manifest(tmp_path)
    result = run_benchmark(path, ResidualBundle(), engineering_only=True)
    methods = result["test"]["methods"]
    # E2 and E4 see only zeros and keep the baseline; E6 uses the residuals.
    assert methods["E2"]["pq"] == methods["E0"]["pq"]
    assert methods["E4"]["pq"] == methods["E0"]["pq"]
    assert methods["E6"]["pq"] > methods["E0"]["pq"]


def test_e6_adds_no_extra_scoring_pass(tmp_path):
    path = _false_positive_manifest(tmp_path)
    plain, with_e6 = Bundle(), ResidualBundle()
    run_benchmark(path, plain, engineering_only=True)
    run_benchmark(path, with_e6, engineering_only=True)
    assert len(with_e6.seen) == len(plain.seen)


def test_calibration_covers_e6_but_never_the_oracle(tmp_path):
    result = run_benchmark(
        _false_positive_manifest(tmp_path),
        ResidualBundle(),
        engineering_only=True,
        calibrate_actions=True,
    )
    assert "action_bias" in result["settings"]["E6"]
    assert "action_bias" not in result["settings"]["E5"]


def _signal_manifest(tmp_path):
    """Three blocks in the baseline; the image and reference show only two of them."""
    reference = np.zeros((5, 9, 27), np.uint32)
    reference[1:4, 2:7, 2:7] = 1
    reference[1:4, 2:7, 10:15] = 2
    baseline = reference.copy()
    baseline[1:4, 2:7, 20:25] = 3  # unsupported by the image: delete it
    image = (reference > 0).astype(np.float32)
    rows = []
    for split in ("train", "validation", "test"):
        for kind, data in [
            ("image", image),
            ("labels", reference),
            ("baseline", baseline),
        ]:
            np.save(tmp_path / f"{split}-{kind}.npy", data)
        rows.append(
            {
                "image_id": split,
                "specimen_id": split,
                "split": split,
                "image": f"{split}-image.npy",
                "labels": f"{split}-labels.npy",
                "baseline": f"{split}-baseline.npy",
                "voxel_size_um": [1, 1, 1],
                "baseline_source": "manual",
                "baseline_exposed_specimens": [],
            }
        )
    path = tmp_path / "signal.json"
    path.write_text(json.dumps({"rows": rows, "scientific": False}))
    return path


def test_local_evidence_methods_delete_the_unsupported_object_without_calibration(
    tmp_path,
):
    result = run_benchmark(_signal_manifest(tmp_path), Bundle(), engineering_only=True)
    methods = result["test"]["methods"]
    assert methods["E7"]["pq"] > methods["E0"]["pq"]
    assert methods["E8"]["pq"] > methods["E0"]["pq"]


def test_local_evidence_methods_are_calibrated_but_the_oracle_is_not(tmp_path):
    result = run_benchmark(
        _signal_manifest(tmp_path),
        Bundle(),
        engineering_only=True,
        calibrate_actions=True,
    )
    for method in ("E7", "E8"):
        assert "action_bias" in result["settings"][method]
    assert "action_bias" not in result["settings"]["E5"]
