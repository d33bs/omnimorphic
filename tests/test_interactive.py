import base64
import io
import json
import zipfile

import pytest

from omnimorphic.interactive import (
    LayerScene,
    check_distinct_scene_ids,
    combine_layers,
    scene_object_ids,
    split_trame_export,
    viewer_scripts,
)

VIEWER = "window.OfflineLocalView={load:function(){}};"


def _export(viewer: str = VIEWER, blob: str = "QUJD") -> str:
    """A small page shaped like a trame-pyvista export_html file."""
    return (
        "<html><head><style>body{margin:0}</style></head><body>"
        "<script>window.global = window.global || {};</script>"
        f'<script type="module">{viewer}</script>'
        '<script> function loadDataSet() { const base64Str = "'
        f'{blob}"; OfflineLocalView.load(document.body, {{ base64Str }}); }} </script>'
        "</body></html>"
    )


def test_split_returns_viewer_code_and_data_blob():
    export = split_trame_export(_export(blob="QUJDREVG"))
    assert export.viewer == VIEWER
    assert export.data == "QUJDREVG"


def test_split_rejects_an_export_without_the_viewer():
    html = _export().replace("OfflineLocalView={", "SomethingElse={")
    with pytest.raises(ValueError, match="viewer"):
        split_trame_export(html)


def test_split_rejects_an_export_without_a_data_blob():
    html = _export().replace("const base64Str", "const other")
    with pytest.raises(ValueError, match="data"):
        split_trame_export(html)


def test_split_rejects_viewer_code_that_would_close_its_script_tag():
    with pytest.raises(ValueError, match="script"):
        split_trame_export(_export(viewer=VIEWER + 'var s="</script>";'))


SCENE = LayerScene("AAAA", {"raw": ["raw-actor"], "diff-a": ["diff-actor"]}, "outline")


def test_scripts_embed_one_viewer_and_one_layered_scene():
    out = viewer_scripts(VIEWER, SCENE)
    assert out.count(VIEWER) == 1
    assert '<script type="text/plain" id="vtk-data-overlay">AAAA</script>' in out
    assert '"raw": ["raw-actor"], "diff-a": ["diff-actor"]' in out
    assert 'type="module"' in out
    assert out.index("vtk-data-overlay") < out.index("loadDataSet") < out.index(VIEWER)


@pytest.mark.parametrize("name", ["", "a b", 'a"b', "a<b", "../x"])
def test_scripts_reject_unsafe_layer_names(name):
    with pytest.raises(ValueError, match="layer name"):
        viewer_scripts(VIEWER, SCENE._replace(layers={name: ["actor"]}))


def test_scripts_reject_data_that_is_not_base64():
    with pytest.raises(ValueError, match="base64"):
        viewer_scripts(VIEWER, SCENE._replace(data="</script><b>"))


# The real viewer injects this page-wide stylesheet, meant for a full-window app.
PAGE_WIDE_CSS = "body{margin:0}html{overflow:hidden}"


def test_scripts_do_not_let_the_viewer_lock_page_scrolling():
    viewer = f'{VIEWER}var css="{PAGE_WIDE_CSS}";'
    out = viewer_scripts(viewer, SCENE)
    assert "html{overflow" not in out
    assert "body{margin:0}" not in out  # would also reset the page's own layout
    assert VIEWER in out  # only the page-wide rules are removed


def test_scripts_zoom_the_3d_view_on_plain_mouse_wheel():
    out = viewer_scripts(VIEWER, SCENE)
    # The user asked for plain scroll-wheel zoom over the 3D view. The handler
    # cancels the event (stopPropagation) so the page does not scroll while the
    # pointer is over the view, and preventDefault() so Ctrl/Cmd does not zoom
    # the whole browser page instead.
    assert "event.stopPropagation()" in out and "event.preventDefault()" in out
    wheel = out.split("addEventListener('wheel'")[1].split("}, { capture")[0]
    assert wheel.startswith(", function (event) {")
    assert "event.preventDefault()" in wheel
    assert "if (event.deltaY) zoom(event.deltaY < 0 ? 1.12 : 1 / 1.12);" in wheel


def test_scripts_keep_the_viewers_own_scoped_overflow_rules():
    scoped = "._fullParentSize_1{position:absolute;overflow:hidden}"
    out = viewer_scripts(f'{VIEWER}var css="{scoped}{PAGE_WIDE_CSS}";', SCENE)
    assert scoped in out  # the viewer must still clip its own canvas


def make_scene(objects: dict[str, str], root: str = "root") -> str:
    """A minimal vtk.js scene archive: nested objects with an id and a type."""
    items = [{"id": key, "type": kind} for key, kind in objects.items()]
    top = {"id": root, "type": "vtkRenderWindow", "dependencies": items}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("index.json", json.dumps({"scene": top, "hashes": {}}))
    return base64.b64encode(buffer.getvalue()).decode()


def _layer_scene(name: str, content: str = "QUJD") -> str:
    outline = {"id": f"{name}-outline", "type": "vtkOpenGLActor", "properties": {}}
    body = {"id": f"{name}-surface", "type": "vtkOpenGLActor", "properties": {}}
    for actor, style in ((outline, 1), (body, 2)):
        actor["dependencies"] = [
            {
                "id": actor["id"] + "-property",
                "type": "vtkOpenGLProperty",
                "properties": {"representation": style},
            }
        ]
    renderer = {
        "id": f"{name}-renderer",
        "type": "vtkOpenGLRenderer",
        "calls": [
            ["addViewProp", [f"instance:${{{actor['id']}}}"]]
            for actor in (outline, body)
        ],
        "dependencies": [outline, body],
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "index.json",
            json.dumps(
                {
                    "scene": {
                        "id": f"{name}-window",
                        "type": "vtkRenderWindow",
                        "dependencies": [renderer],
                    },
                    "hashes": {"mesh": {"content": content}, name: {"content": "QUJD"}},
                }
            ),
        )
    return base64.b64encode(buffer.getvalue()).decode()


def test_combine_layers_uses_one_renderer_and_one_outline():
    combined = combine_layers(
        {name: _layer_scene(name) for name in ("raw", "initial", "diff")}
    )
    assert combined.layers == {
        name: [f"{name}-surface"] for name in ("raw", "initial", "diff")
    }
    assert combined.outline == "raw-outline"
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(combined.data))) as archive:
        record = json.loads(archive.read("index.json"))
    assert set(record["hashes"]) == {"mesh", "raw", "initial", "diff"}
    (renderer,) = record["scene"]["dependencies"]
    assert renderer["id"] == "raw-renderer"
    assert {actor["id"] for actor in renderer["dependencies"]} == {
        "raw-outline",
        "raw-surface",
        "initial-surface",
        "diff-surface",
    }
    assert ["addViewProp", ["instance:${diff-surface}"]] in renderer["calls"]
    assert renderer["dependencies"][-1]["parent"] == "raw-renderer"


def test_combine_layers_rejects_disagreement_in_shared_array():
    with pytest.raises(ValueError, match="arrays disagree"):
        combine_layers(
            {"raw": _layer_scene("raw"), "diff": _layer_scene("diff", "REVG")}
        )


def test_combine_layers_rejects_an_unexpected_renderer_layout():
    with pytest.raises(ValueError, match="one renderer"):
        combine_layers({"raw": make_scene({"actor": "vtkActor"})})


def test_scene_object_ids_lists_every_nested_object_with_its_class():
    scene = make_scene({"a1": "vtkActor", "b2": "vtkMapper"})
    assert scene_object_ids(scene) == {
        "root": "vtkRenderWindow",
        "a1": "vtkActor",
        "b2": "vtkMapper",
    }


def test_scene_object_ids_rejects_data_that_is_not_a_scene_archive():
    with pytest.raises(ValueError, match="scene"):
        scene_object_ids(base64.b64encode(b"not a zip").decode())


def test_distinct_scene_ids_accepts_scenes_with_no_shared_objects():
    check_distinct_scene_ids(
        {
            "one": make_scene({"a1": "vtkActor"}, root="r1"),
            "two": make_scene({"a2": "vtkActor"}, root="r2"),
        }
    )


def test_distinct_scene_ids_rejects_shared_ids_and_names_the_panels():
    # The same id with a different class is the case that broke a real page.
    one = make_scene({"a1": "vtkActor"}, root="r1")
    two = make_scene({"a1": "vtkMapper"}, root="r2")
    with pytest.raises(ValueError, match=r"one.*two|two.*one") as error:
        check_distinct_scene_ids({"one": one, "two": two})
    assert "a1" in str(error.value)
