import numpy as np
import pytest

from omnimorphic.baseline import watershed_labels
from omnimorphic.candidates import Candidate, Region, generate_candidates
from omnimorphic.metrics import instance_metrics, morphology
from omnimorphic.refine import refine_region, select_candidates
from omnimorphic.render import AnalyticRenderer, mask_features


def test_split_allocates_unused_id_below_uint32_limit():
    labels = np.zeros((5, 13, 13), dtype=np.uint32)
    labels[:, 2:6, 2:6] = np.iinfo(np.uint32).max
    labels[:, 7:11, 2:6] = np.iinfo(np.uint32).max
    labels[2, 5:8, 3:5] = np.iinfo(np.uint32).max
    splits = [
        c
        for r in generate_candidates(labels, (2, 1, 1))
        for c in r.candidates
        if c.action == "split"
    ]
    assert splits
    assert 1 in np.unique(splits[0].labels)


def test_oversized_roi_is_omitted():
    labels = np.zeros((1, 1, 101), dtype=np.uint32)
    labels[0, 0, (0, 100)] = 1
    assert generate_candidates(labels, (1, 1, 1), max_roi_voxels=100) == ()


def test_keep_winning_tie_marks_review_and_scores_must_be_finite():
    labels = np.array([[[1]]], dtype=np.uint32)
    region = Region(
        "r",
        (slice(None),) * 3,
        (Candidate("k", "keep", labels), Candidate("e", "split", labels.copy())),
    )
    result = select_candidates(
        labels, (region,), {"k": 0.0, "e": 0.0}, threshold=0, ambiguity_margin=0
    )
    assert result.chosen == {"r": "k"}
    assert result.review_regions == {"r"}
    assert result.decisions["e"] == "abstained"
    with pytest.raises(ValueError, match="finite"):
        select_candidates(
            labels, (region,), {"k": np.nan, "e": 0.0}, threshold=0, ambiguity_margin=0
        )


def test_sparse_metrics_and_morphology_exact_units():
    ref = np.array([[[1, 1, 0, 2, 2]]], dtype=np.uint32)
    pred = np.array([[[3, 3, 0, 4, 0]]], dtype=np.uint32)
    result = instance_metrics(ref, pred)
    assert (result["tp"], result["fp"], result["fn"], result["sum_iou"]) == (
        1,
        1,
        1,
        1.0,
    )
    row = morphology(ref, (2, 3, 4))[0]
    assert row["max_diameter_um"] == 4.0
    line = np.ones((1, 1, 1000), dtype=np.uint32)
    assert morphology(line, (2, 3, 4))[0]["max_diameter_um"] == 3996.0


def test_metrics_strict_cutoff_and_many_disjoint_ids():
    ref = np.arange(1, 501, dtype=np.uint32).reshape(1, 1, -1)
    assert instance_metrics(ref, ref)["tp"] == 500
    assert instance_metrics(np.array([[[1, 1]]]), np.array([[[2, 0]]]))["tp"] == 0


def test_two_merges_to_same_destination_conflict():
    baseline = np.array([[[1, 2, 3]]], dtype=np.uint32)
    roi = (slice(None),) * 3
    regions = tuple(
        Region(
            str(i),
            roi,
            (
                Candidate(f"k{i}", "keep", baseline),
                Candidate(f"m{i}", "merge", np.where(baseline == i, 1, baseline)),
            ),
        )
        for i in (2, 3)
    )
    result = select_candidates(
        baseline,
        regions,
        {"k2": 0, "k3": 0, "m2": 2, "m3": 1},
        threshold=0,
        ambiguity_margin=0,
    )
    np.testing.assert_array_equal(result.labels, [[[1, 1, 3]]])
    assert result.decisions["m3"] == "conflict"


def test_analytic_distinguishes_identical_occupancy_with_an_instance_interface():
    labels = np.ones((4, 5, 6), np.uint32)
    split = labels.copy()
    split[..., 3:] = 2
    renderer = AnalyticRenderer()
    assert np.any(renderer(labels, (2, 1, 1)) > renderer(split, (2, 1, 1)))


def test_baseline_and_candidates_deterministic():
    image = np.zeros((9, 13, 13), dtype=np.float32)
    image[2:7, 2:6, 2:6] = 1
    image[2:7, 7:11, 7:11] = 1
    labels = watershed_labels(image, (2.0, 1.0, 1.0))
    assert labels.dtype == np.uint32
    assert len(np.unique(labels)) == 3
    regions = generate_candidates(labels, (2.0, 1.0, 1.0))
    repeated = generate_candidates(labels, (2.0, 1.0, 1.0))
    assert [
        (r.region_id, [c.hypothesis_id for c in r.candidates]) for r in regions
    ] == [(r.region_id, [c.hypothesis_id for c in r.candidates]) for r in repeated]
    ids = [c.hypothesis_id for r in regions for c in r.candidates]
    assert len(ids) == len(set(ids))
    assert all(r.candidates[0].action == "keep" for r in regions)


def test_split_merge_and_selection_conflict():
    labels = np.zeros((5, 11, 11), dtype=np.uint32)
    labels[:, 2:9, 2:5] = 1
    labels[:, 2:9, 6:9] = 2
    regions = generate_candidates(labels, (2.0, 1.0, 1.0))
    merges = [(r, c) for r in regions for c in r.candidates if c.action == "merge"]
    assert merges
    r, c = merges[0]
    scores = {x.hypothesis_id: 0.0 for rr in regions for x in rr.candidates}
    scores[c.hypothesis_id] = 2.0
    selected = select_candidates(
        labels, regions, scores, threshold=0.1, ambiguity_margin=0.01
    )
    assert selected.chosen[r.region_id] == c.hypothesis_id
    assert set(np.unique(selected.labels)) == {0, 1}
    clone = Region(
        "conflict",
        r.roi,
        (
            Candidate("conflict:keep", "keep", labels[r.roi].copy()),
            Candidate("conflict:edit", "merge", c.labels.copy()),
        ),
    )
    scores.update({"conflict:keep": 0.0, "conflict:edit": 1.0})
    result = select_candidates(
        labels, (*regions, clone), scores, threshold=0.1, ambiguity_margin=0.01
    )
    assert "conflict" in result.review_regions


def test_renderer_scores_and_features():
    labels = np.zeros((5, 7, 7), dtype=np.uint32)
    labels[1:4, 2:5, 2:5] = 1
    renderer = AnalyticRenderer()
    observed = renderer(labels, (2.0, 1.0, 1.0))
    assert observed.dtype == np.float32 and observed.min() >= 0 and observed.max() <= 1
    assert mask_features(labels, (2.0, 1.0, 1.0)).shape == (3, *labels.shape)
    region = Region(
        "r",
        (slice(0, 5), slice(0, 7), slice(0, 7)),
        (
            Candidate("k", "keep", labels),
            Candidate("e", "merge", np.zeros_like(labels)),
        ),
    )
    scores, residuals = refine_region(region, observed, (2.0, 1.0, 1.0), renderer)
    assert scores["k"] > scores["e"] and residuals["k"] < residuals["e"]


def test_metrics_and_units():
    ref = np.zeros((2, 3, 3), dtype=np.uint32)
    ref[:, 1, 1] = 1
    assert instance_metrics(ref, ref)["pq"] == 1.0
    assert instance_metrics(ref, ref)["detection_precision_50"] == 1.0
    row = morphology(ref, (2.0, 1.0, 1.0))[0]
    assert row["volume_voxels"] == 2 and row["volume_um3"] == 4.0
    assert row["centroid_z"] == 1.0
    assert morphology(ref, None)[0]["volume_um3"] is None


def test_anisotropic_split_reserves_unique_ids_and_keeps_singletons():
    labels = np.zeros((5, 13, 13), dtype=np.uint32)
    labels[:, 2:6, 2:6] = 1
    labels[:, 7:11, 2:6] = 1
    labels[2, 5:8, 3:5] = 1
    labels[1:4, 9:11, 9:11] = 2
    regions = generate_candidates(labels, (2.0, 1.0, 1.0))
    splits = [
        candidate
        for region in regions
        for candidate in region.candidates
        if candidate.action == "split"
    ]
    assert splits
    assert len(
        {
            int(value)
            for candidate in splits
            for value in np.unique(candidate.labels)
            if value > labels.max()
        }
    ) == len(splits)
    singleton = next(region for region in regions if region.region_id == "r2")
    assert singleton.candidates[0].action == "keep"
