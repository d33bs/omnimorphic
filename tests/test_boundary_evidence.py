import numpy as np
from scipy import ndimage as ndi

from omnimorphic.candidates import generate_candidates
from omnimorphic.refine import (
    BOUNDARY_HALO,
    BOUNDARY_OFFSETS_UM,
    boundary_evidence,
    refine_region,
)
from omnimorphic.render import AnalyticRenderer

SPACING = (0.5, 0.5, 0.5)
SHAPE = (48, 64, 64)
CENTER = (24, 32, 32)


def _ball(radius):
    grid = np.indices(SHAPE).transpose(1, 2, 3, 0)
    return np.linalg.norm(grid - np.array(CENTER), axis=-1) <= radius


def _image(true_radius, foreground=0.6, background=0.2):
    """What the microscope sees: the true object, blurred, at its own brightness."""
    labels = _ball(true_radius).astype(np.uint32)
    shape = AnalyticRenderer()(labels, SPACING)
    return (background + (foreground - background) * shape).astype(np.float32)


def _region(baseline_radius):
    labels = _ball(baseline_radius).astype(np.uint32)
    (region,) = generate_candidates(
        labels,
        SPACING,
        halo=BOUNDARY_HALO,
        boundary_offsets_um=BOUNDARY_OFFSETS_UM,
    )
    return region


def _scores(region, image, renderer=None):
    patch = image[region.roi]
    return boundary_evidence(region, patch, SPACING, renderer or AnalyticRenderer())


def _gaps(region, scores):
    keep = scores[region.candidates[0].hypothesis_id]
    return {
        c.hypothesis_id: scores[c.hypothesis_id] - keep for c in region.candidates[1:]
    }


def test_an_oversized_object_is_best_fixed_by_the_trim_that_matches_the_image():
    # Baseline radius 12 voxels (6 um); the image holds a 9-voxel (4.5 um) object.
    region = _region(12)
    gaps = _gaps(region, _scores(region, _image(9)))
    offsets = {i: g for i, g in gaps.items() if ":trim-" in i or ":extend-" in i}
    best = max(offsets, key=lambda i: offsets[i])
    assert ":trim-" in best
    assert gaps[best] > 0
    assert all(g < gaps[best] for i, g in offsets.items() if ":extend-" in i)
    assert float(best.split("trim-")[1]) in (1.0, 1.5, 2.0)


def test_an_undersized_object_is_best_fixed_by_an_extension():
    region = _region(9)
    gaps = _gaps(region, _scores(region, _image(12)))
    offsets = {i: g for i, g in gaps.items() if ":trim-" in i or ":extend-" in i}
    best = max(offsets, key=lambda i: offsets[i])
    assert ":extend-" in best and gaps[best] > 0


def test_a_correct_boundary_is_left_alone():
    region = _region(10)
    gaps = _gaps(region, _scores(region, _image(10)))
    for identifier, gap in gaps.items():
        if ":trim-" in identifier or ":extend-" in identifier:
            assert gap <= 1e-6, identifier


def test_a_dim_object_with_a_correct_boundary_is_not_trimmed_for_being_dim():
    # The renderer is told bright-on-dark, but this object is dim on a gray field.
    # Judged against a global brightness, shrinking it would look like an improvement.
    region = _region(10)
    dim = _image(10, foreground=0.35, background=0.30)
    gaps = _gaps(region, _scores(region, dim, AnalyticRenderer()))
    for identifier, gap in gaps.items():
        if ":trim-" in identifier or ":extend-" in identifier:
            assert gap <= 1e-6, identifier


def test_a_dim_object_with_a_wrong_boundary_still_gets_the_right_trim():
    region = _region(12)
    dim = _image(9, foreground=0.35, background=0.30)
    gaps = _gaps(region, _scores(region, dim, AnalyticRenderer()))
    offsets = {i: g for i, g in gaps.items() if ":trim-" in i or ":extend-" in i}
    best = max(offsets, key=lambda i: offsets[i])
    assert ":trim-" in best and offsets[best] > 0


def test_other_edits_keep_exactly_the_whole_patch_evidence_of_e3():
    region = _region(10)
    image = _image(10)
    renderer = AnalyticRenderer()
    scores = _scores(region, image, renderer)
    expected, _ = refine_region(region, image[region.roi], SPACING, renderer)
    for candidate in region.candidates:
        if candidate.action in ("trim", "extend"):
            continue
        assert np.isclose(
            scores[candidate.hypothesis_id], expected[candidate.hypothesis_id]
        )


def test_a_flat_image_gives_no_reason_to_move_a_boundary():
    region = _region(10)
    flat = np.full(SHAPE, 0.4, np.float32)
    flat += ndi.gaussian_filter(np.random.default_rng(0).normal(0, 0.001, SHAPE), 1)
    gaps = _gaps(region, _scores(region, flat))
    for identifier, gap in gaps.items():
        if ":trim-" in identifier or ":extend-" in identifier:
            assert abs(gap) < 0.01, identifier


def test_a_clipped_image_misplaces_the_edge_but_the_unclipped_one_does_not():
    # A very bright object saturates when the image is clipped at a low ceiling,
    # which pushes its apparent edge outward and makes a correct boundary look
    # too small. The unclipped image shows the edge where it really is.
    region = _region(10)
    bright = _image(10, foreground=3.0, background=0.2)
    clipped = np.clip(bright, 0, 1.0)

    def gaps_for(**kwargs):
        patch = clipped[region.roi]
        scores = boundary_evidence(region, patch, SPACING, AnalyticRenderer(), **kwargs)
        keep = scores[region.candidates[0].hypothesis_id]
        return {
            c.hypothesis_id: scores[c.hypothesis_id] - keep
            for c in region.candidates[1:]
            if c.action in ("trim", "extend")
        }

    misled = gaps_for()
    assert max(misled.values()) > 1e-3
    honest = gaps_for(unclipped=bright[region.roi], intensity_range=0.8)
    assert max(honest.values()) <= 1e-6


def test_the_contrast_guard_is_relative_to_the_intensity_range_it_is_given():
    region = _region(12)
    faint = _image(9, foreground=0.31, background=0.30)  # 0.01 apart
    patch = faint[region.roi]
    as_unit = boundary_evidence(region, patch, SPACING, AnalyticRenderer())
    keep = as_unit[region.candidates[0].hypothesis_id]
    assert all(
        as_unit[c.hypothesis_id] == keep
        for c in region.candidates
        if c.action in ("trim", "extend")
    )
    # The same faint object is clearly visible when the whole range is only 0.02.
    relative = boundary_evidence(
        region,
        patch,
        SPACING,
        AnalyticRenderer(),
        unclipped=patch,
        intensity_range=0.02,
    )
    assert any(
        relative[c.hypothesis_id] != keep
        for c in region.candidates
        if c.action in ("trim", "extend")
    )
