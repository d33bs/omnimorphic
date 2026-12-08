import numpy as np

from omnimorphic.candidates import generate_candidates

SPACING = (1.0, 0.5, 0.5)


def _ball(shape, center, radius):
    grid = np.indices(shape).transpose(1, 2, 3, 0)
    return np.linalg.norm(grid - np.array(center), axis=-1) <= radius


def _volume(*balls):
    labels = np.zeros((40, 60, 60), np.uint32)
    for index, (center, radius) in enumerate(balls, 1):
        labels[_ball(labels.shape, center, radius)] = index
    return labels


def _by_id(region):
    return {c.hypothesis_id: c for c in region.candidates}


def test_no_boundary_candidates_unless_asked():
    labels = _volume(((20, 30, 30), 8))
    (region,) = generate_candidates(labels, SPACING)
    assert {c.action for c in region.candidates}.isdisjoint({"trim", "extend"})


def test_trim_and_extend_move_the_boundary_by_the_requested_distance():
    labels = _volume(((20, 30, 30), 8))
    (region,) = generate_candidates(
        labels, SPACING, halo=(2, 8, 8), boundary_offsets_um=(1.0, 2.0)
    )
    found = _by_id(region)
    keep = found["r1:keep"].labels == 1
    sizes = {}
    for name in ("trim-1.0", "trim-2.0", "extend-1.0", "extend-2.0"):
        candidate = found[f"r1:{name}"]
        assert candidate.action == name.split("-")[0]
        sizes[name] = int((candidate.labels == 1).sum())
    assert sizes["trim-2.0"] < sizes["trim-1.0"] < keep.sum() < sizes["extend-1.0"]
    assert sizes["extend-1.0"] < sizes["extend-2.0"]
    trimmed = found["r1:trim-1.0"].labels == 1
    assert not (trimmed & ~keep).any()
    extended = found["r1:extend-1.0"].labels == 1
    assert not (keep & ~extended).any()


def test_trim_distance_is_measured_in_micrometers_not_voxels():
    labels = _volume(((20, 30, 30), 9))
    kept = int((labels == 1).sum())
    fine = generate_candidates(
        labels, (1.0, 0.25, 0.25), halo=(2, 8, 8), boundary_offsets_um=(1.0,)
    )[0]
    coarse = generate_candidates(
        labels, (1.0, 0.5, 0.5), halo=(2, 8, 8), boundary_offsets_um=(1.0,)
    )[0]
    fine_left = (_by_id(fine)["r1:trim-1.0"].labels == 1).sum() / kept
    coarse_left = (_by_id(coarse)["r1:trim-1.0"].labels == 1).sum() / kept
    assert fine_left < coarse_left  # 1 um is two voxels in-plane at 0.5 um pitch


def test_extend_never_takes_voxels_from_a_neighbour():
    labels = _volume(((20, 20, 30), 7), ((20, 36, 30), 7))
    regions = {
        r.region_id: r
        for r in generate_candidates(
            labels, SPACING, halo=(2, 8, 8), boundary_offsets_um=(2.0,)
        )
    }
    region = regions["r1"]
    keep = region.candidates[0]
    extended = _by_id(region)["r1:extend-2.0"]
    assert (extended.labels == 2).sum() == (keep.labels == 2).sum() > 0
    assert (extended.labels == 1).sum() > (keep.labels == 1).sum()


def test_an_offset_that_would_erase_the_object_is_skipped():
    labels = _volume(((20, 30, 30), 3))
    (region,) = generate_candidates(
        labels, SPACING, halo=(2, 8, 8), boundary_offsets_um=(1.0, 6.0)
    )
    ids = {c.hypothesis_id for c in region.candidates}
    assert "r1:trim-1.0" in ids
    assert "r1:trim-6.0" not in ids
    assert "r1:extend-6.0" in ids


def test_halo_can_differ_per_axis_and_stays_inside_the_volume():
    labels = _volume(((20, 30, 30), 5))
    default = generate_candidates(labels, SPACING)[0].candidates[0].labels
    wide = (
        generate_candidates(labels, SPACING, halo=(2, 10, 10))[0].candidates[0].labels
    )
    assert wide.shape[0] == default.shape[0]
    assert wide.shape[1] == default.shape[1] + 16
    edge = _volume(((20, 4, 4), 3))
    clamped = (
        generate_candidates(edge, SPACING, halo=(2, 10, 10))[0].candidates[0].labels
    )
    assert clamped.shape[1] <= 4 + 3 + 11
    assert (clamped == 1).any()


def test_offsets_that_move_the_same_voxels_give_one_candidate():
    # At 1 um pitch, trims of 1.5 and 1.7 um remove exactly the same layer; two
    # identical candidates would tie and make the selector abstain.
    labels = _volume(((20, 30, 30), 8))
    (region,) = generate_candidates(
        labels,
        (1.0, 1.0, 1.0),
        halo=(2, 8, 8),
        boundary_offsets_um=(1.5, 1.7, 3.0),
    )
    moved = [c for c in region.candidates if c.action in ("trim", "extend")]
    masks = [c.labels.tobytes() for c in moved]
    assert len(masks) == len(set(masks))
    assert "r1:trim-1.5" in {c.hypothesis_id for c in moved}
    assert "r1:trim-1.7" not in {c.hypothesis_id for c in moved}
