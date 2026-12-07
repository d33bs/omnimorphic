"""Render raw / initial mask / model diff panels with PyVista.

Each panel is defined once and written two ways: a static PNG (oblique and
top-down views, also the fallback when WebGL is missing) and an interactive
vtk.js scene for the report page. The look follows CytoDataFrame's 3D view: a
physically scaled image grid and contour surfaces. The raw image is lightly
smoothed for display only and drawn as two intensity surfaces, because the
vtk.js export does not carry the volume rendering. Panels are written by a
standalone, main-thread process (native VTK windows can abort when created off
the main thread on macOS). Needs the ``viz`` dependency group.
"""

import argparse
import base64
import colorsys
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy import ndimage as ndi

from omnimorphic.diffview import classify_label_diff
from omnimorphic.interactive import check_distinct_scene_ids, split_trame_export

pv.OFF_SCREEN = True
WINDOW = (1100, 520)
# Display-only settings for the raw image (see raw_for_display).
RAW_SMOOTH_SIGMA = (0.5, 2.0, 2.0)  # voxels, (z, y, x)
RAW_SURFACE_PERCENTILES = (98.5, 99.7)  # outer haze surface, inner bright surface
RAW_SURFACE_STYLE = ((200, 205, 210), 0.22), ((255, 255, 255), 0.9)  # color, opacity
MESH_REDUCTION = 0.7  # fraction of triangles removed, to keep the page small
# Highlight colors are chosen for contrast against the muted context colors:
# neon red, cyan and orange read on top of the dim gray and green.
DIFF_COLORS = {
    "initial": (46, 204, 113),
    "unchanged": (133, 145, 150),
    "removed": (255, 47, 90),  # hue 348, inside the class_pixels red bin
    "added": (0, 170, 255),  # hue 200, inside the class_pixels blue bin
    "relabelled": (255, 170, 0),  # hue 40, inside the class_pixels yellow bin
}
VARIANTS = (
    ("predictive_as_benchmarked", "Predictive scorer, as benchmarked"),
    ("predictive_without_gates", "Predictive scorer, gates removed (counterfactual)"),
    ("direct_as_benchmarked", "Direct scorer, as benchmarked"),
)
RAW_STRIDE_ABOVE = 10_000_000  # voxels in the display crop
RAW_TITLE = "Raw image: smoothed intensity surfaces"


def to_grid(
    volume: np.ndarray, spacing_zyx: tuple[float, float, float]
) -> pv.ImageData:
    """ZYX array to a PyVista grid in XYZ order with physical spacing."""
    xyz = np.ascontiguousarray(np.transpose(volume, (2, 1, 0)))
    grid = pv.ImageData()
    grid.dimensions = tuple(int(n) for n in xyz.shape)
    grid.spacing = tuple(float(s) for s in spacing_zyx[::-1])
    grid.origin = (0.0, 0.0, 0.0)
    grid.point_data["scalars"] = xyz.ravel(order="F")
    return grid


def add_levelset(
    plotter: pv.Plotter,
    volume: np.ndarray,
    level: float,
    spacing,
    color,
    opacity=1.0,
    outside: float = 0.0,
) -> bool:
    """Add the surface where ``volume`` crosses ``level``; False if there is none."""
    padded = np.pad(volume.astype(np.float32), 1, constant_values=outside)
    if not (padded.max() > level > padded.min()):
        return False
    grid = to_grid(padded, spacing)
    grid.origin = tuple(-float(s) for s in spacing[::-1])  # undo the padding shift
    mesh = grid.contour(isosurfaces=[level], scalars="scalars")
    if mesh.n_cells == 0:
        return False
    mesh = mesh.decimate(MESH_REDUCTION)
    plotter.add_mesh(
        mesh,
        color=tuple(c / 255 for c in color),
        opacity=opacity,
        smooth_shading=True,
        ambient=0.45,
        diffuse=0.6,
        specular=0.0,
    )
    return True


def add_surface(
    plotter: pv.Plotter, mask: np.ndarray, spacing, color, opacity=1.0
) -> bool:
    """Add a surface for a boolean mask; False if the mask is empty."""
    return add_levelset(plotter, mask, 0.5, spacing, color, opacity)


def add_outline(plotter: pv.Plotter, shape, spacing) -> None:
    extent = [(n - 1) * s for n, s in zip(shape[::-1], spacing[::-1], strict=True)]
    box = pv.Box(bounds=(0, extent[0], 0, extent[1], 0, extent[2]))
    plotter.add_mesh(box, style="wireframe", color="#51606a", line_width=1.0)


def raw_for_display(image: np.ndarray) -> tuple[np.ndarray, dict]:
    """Lightly smooth the raw image and pick surface levels from image statistics.

    The crop is low contrast: nuclei are only slightly brighter than the haze.
    The levels never use the masks, so the picture cannot be tuned to agree
    with them.
    """
    smooth = ndi.gaussian_filter(image.astype(np.float32), RAW_SMOOTH_SIGMA)
    levels = [float(v) for v in np.percentile(smooth, RAW_SURFACE_PERCENTILES)]
    return smooth, {
        "smoothing_sigma_voxels_zyx": list(RAW_SMOOTH_SIGMA),
        "surface_percentiles": list(RAW_SURFACE_PERCENTILES),
        "surface_levels": levels,
    }


def add_raw_surfaces(plotter, smooth: np.ndarray, info: dict, spacing) -> None:
    for level, (color, opacity) in zip(
        info["surface_levels"], RAW_SURFACE_STYLE, strict=True
    ):
        add_levelset(
            plotter,
            smooth,
            level,
            spacing,
            color,
            opacity,
            outside=float(smooth.min()),
        )


def render(draw, title: str, shape, spacing, path: Path) -> np.ndarray:
    """Draw one panel as two views: oblique 3D (left) and top-down XY (right)."""
    plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=WINDOW)
    plotter.set_background("black")
    for column in (0, 1):
        plotter.subplot(0, column)
        draw(plotter)
        add_outline(plotter, shape, spacing)
        if column == 0:
            plotter.camera_position = "iso"
            plotter.add_text(title, font_size=9, color="white", position="upper_left")
        else:
            plotter.view_xy()
            plotter.enable_parallel_projection()
            plotter.add_text(
                "top-down (XY)", font_size=9, color="white", position="upper_left"
            )
        plotter.reset_camera()
        plotter.camera.zoom(1.15)
    image = plotter.screenshot(str(path), return_img=True)
    plotter.close()
    return image


def export_interactive(
    draw, shape, spacing, path: Path, keep_alive: list
) -> tuple[str, str]:
    """Export one scene as standalone HTML; return the viewer code and scene blob.

    The plotter is appended to ``keep_alive`` and not closed. PyVista writes
    memory addresses as object ids, and freed addresses get reused by the next
    export, which would make two scenes on one page share ids.
    """
    plotter = pv.Plotter(off_screen=True)
    keep_alive.append(plotter)
    plotter.set_background("black")
    draw(plotter)
    add_outline(plotter, shape, spacing)
    plotter.camera_position = "iso"
    plotter.trame.export_html(str(path))
    exported = split_trame_export(path.read_text(encoding="utf-8"))
    archive = zipfile.ZipFile(io.BytesIO(base64.b64decode(exported.data)))
    assert "index.json" in archive.namelist(), f"{path.name}: not a vtk.js scene"
    return exported.viewer, exported.data


def class_pixels(image: np.ndarray) -> dict[str, int]:
    """Count saturated pixels by hue, so each diff color can be checked."""
    rgb = image[..., :3].astype(np.float32) / 255
    flat = rgb.reshape(-1, 3)
    hsv = np.array(
        [colorsys.rgb_to_hsv(*p) for p in flat[:: max(1, len(flat) // 200000)]]
    )
    hue, sat, val = hsv[:, 0] * 360, hsv[:, 1], hsv[:, 2]
    strong = (sat > 0.55) & (val > 0.45)
    return {
        "removed_red": int((strong & ((hue < 14) | (hue > 346))).sum()),
        "added_blue": int((strong & (hue > 195) & (hue < 235)).sum()),
        "relabelled_yellow": int((strong & (hue > 40) & (hue < 60)).sum()),
        "initial_green": int((strong & (hue > 125) & (hue < 160)).sum()),
        "sampled": len(hsv),
    }


def main(variants_dir: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    frame = json.loads(next(variants_dir.glob("*-variants.json")).read_text())
    data = np.load(variants_dir / f"{frame['frame']}-variants.npz")
    spacing = tuple(frame["spacing_zyx_um"])
    shape = tuple(frame["shape_zyx"])
    initial = data["initial"]
    smooth, raw_info = raw_for_display(data["image"])
    raw_spacing = spacing
    if smooth.size > RAW_STRIDE_ABOVE:
        # Display only: a half-resolution raw layer keeps the page small.
        smooth = np.ascontiguousarray(smooth[:, ::2, ::2])
        raw_spacing = (spacing[0], spacing[1] * 2, spacing[2] * 2)
        raw_info["display_stride_zyx"] = [1, 2, 2]

    # One definition per panel: (file stem, title, extra JSON fields, draw function).
    scenes = [
        (
            "raw",
            RAW_TITLE,
            {},
            lambda p: add_raw_surfaces(p, smooth, raw_info, raw_spacing),
        ),
        (
            "initial",
            "Initial mask",
            {
                "objects": next(iter(frame["variants"].values()))["diff"][
                    "objects_before"
                ]
            },
            lambda p: add_surface(p, initial > 0, spacing, DIFF_COLORS["initial"]),
        ),
    ]
    for key, info in frame["variants"].items():
        label = info.get("label") or dict(VARIANTS)[key]
        diff = classify_label_diff(initial, data[key])

        def draw(plotter, diff=diff):
            add_surface(
                plotter, diff.unchanged, spacing, DIFF_COLORS["unchanged"], opacity=0.35
            )
            add_surface(plotter, diff.removed, spacing, DIFF_COLORS["removed"])
            add_surface(plotter, diff.added, spacing, DIFF_COLORS["added"])
            add_surface(plotter, diff.relabelled, spacing, DIFF_COLORS["relabelled"])

        info = frame["variants"][key]
        scenes.append(
            (
                f"diff-{key}",
                f"Diff: {label}",
                {"variant": key, "pq": info["pq"], "diff": info["diff"]},
                draw,
            )
        )

    panels, viewer = [], None
    blobs: dict[str, str] = {}
    keep_alive: list = []  # see export_interactive
    for stem, title, extra, draw in scenes:
        image = render(draw, title, shape, spacing, output / f"{stem}.png")
        nonblank = float((image[..., :3].sum(axis=-1) > 30).mean())
        assert nonblank > 0.005, f"panel {stem} is blank"
        stats = class_pixels(image)
        counts = extra.get("diff")
        if counts is not None:
            # The picture must agree with the voxel counts it is drawn from.
            for count, pixels in (
                (counts["removed"], stats["removed_red"]),
                (counts["added"], stats["added_blue"]),
                (counts["relabelled"], stats["relabelled_yellow"]),
            ):
                assert (count > 0) == (pixels > 0), (
                    f"{stem}: drawn colors disagree with counts"
                )
        panel_viewer, blob = export_interactive(
            draw, shape, spacing, output / f"{stem}.export.html", keep_alive
        )
        (output / f"{stem}.export.html").unlink()  # only the scene blob is kept
        assert viewer in (None, panel_viewer), "panels exported different viewers"
        viewer = panel_viewer
        blobs[stem] = blob
        panels.append(
            {
                "file": f"{stem}.png",
                "scene": f"{stem}.scene.b64",
                "title": title,
                "nonblank": nonblank,
                **extra,
                **stats,
            }
        )
    assert viewer is not None
    check_distinct_scene_ids(blobs)  # fail before anything is written
    for stem, blob in blobs.items():
        (output / f"{stem}.scene.b64").write_text(blob)
    for plotter in keep_alive:
        plotter.close()
    (output / "viewer.js").write_text(viewer)
    summary = {
        "frame": frame["frame"],
        "spacing_zyx_um": list(spacing),
        "shape_zyx": list(shape),
        "initial_pq": frame["initial_pq"],
        "colors": DIFF_COLORS,
        "raw_display": raw_info,
        "mesh_reduction": MESH_REDUCTION,
        "viewer": "viewer.js",
        "panels": panels,
        **{
            k: frame[k]
            for k in ("full_shape_zyx", "crop_zyx", "role", "note")
            if k in frame
        },
    }
    (output / "diff-figure.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    for panel in panels:
        scene_kb = (output / panel["scene"]).stat().st_size // 1024
        print(
            panel["file"],
            f"nonblank={panel['nonblank']:.3f}",
            f"scene={scene_kb}KB",
            {
                k: v
                for k, v in panel.items()
                if k.endswith(("red", "blue", "yellow", "green"))
            },
        )
    print("viewer.js", (output / "viewer.js").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants", type=Path, required=True, help="dir from diff_variants.py"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="dir for PNGs, scene files and diff-figure.json",
    )
    args = parser.parse_args()
    main(args.variants, args.output)
