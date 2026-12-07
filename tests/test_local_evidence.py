import numpy as np
import pytest

from omnimorphic.candidates import generate_candidates
from omnimorphic.refine import local_evidence


def _render(labels):
    return (labels > 0).astype(np.float32)


def _case():
    labels = np.zeros((3, 3, 14), dtype=np.uint32)
    labels[0:3, 0:3, 1:4] = 1  # supported by the image
    labels[0:3, 0:3, 9:12] = 2  # not in the image: a false positive
    observed = np.zeros(labels.shape, np.float32)
    observed[0:3, 0:3, 1:4] = 1.0
    return labels, observed, generate_candidates(labels, (1.0, 1.0, 1.0))


def _by_id(regions, labels, observed, render=_render):
    scores = {}
    for region in regions:
        scores.update(local_evidence(region, observed[region.roi], render))
    return scores


def test_keep_scores_zero_and_every_candidate_is_scored():
    labels, observed, regions = _case()
    scores = _by_id(regions, labels, observed)
    for region in regions:
        assert scores[region.candidates[0].hypothesis_id] == 0.0
        assert all(c.hypothesis_id in scores for c in region.candidates)
    assert all(np.isfinite(v) for v in scores.values())


def test_deleting_an_unsupported_object_fits_better_and_a_supported_one_worse():
    labels, observed, regions = _case()
    scores = _by_id(regions, labels, observed)
    assert scores["r2:delete"] > 0.3
    assert scores["r1:delete"] < -0.3


def test_a_candidate_that_changes_nothing_scores_zero():
    _, observed, regions = _case()
    region = regions[0]
    same = type(region.candidates[1])(
        "same", "grow", region.candidates[0].labels.copy()
    )
    clone = type(region)(region.region_id, region.roi, (region.candidates[0], same))
    assert local_evidence(clone, observed[region.roi], _render)["same"] == 0.0


def test_residual_far_from_the_edit_does_not_change_the_score():
    _, observed, regions = _case()
    noisy = observed.copy()
    noisy[0:3, 0:3, 6] = 0.7  # between the objects, outside both edit zones
    region = next(r for r in regions if r.region_id == "r2")
    before = local_evidence(region, observed[region.roi], _render)["r2:delete"]
    after = local_evidence(region, noisy[region.roi], _render)["r2:delete"]
    assert after == pytest.approx(before)
