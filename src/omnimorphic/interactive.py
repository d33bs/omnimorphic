"""Combine registered PyVista surfaces in one offline vtk.js viewer.

PyVista's Trame export carries a viewer module and a base64 scene archive.
Reuse one camera and crop outline, and keep the surfaces grouped by layer.
"""

import base64
import io
import json
import re
import zipfile
from typing import NamedTuple

_NAME = re.compile(r"[A-Za-z0-9_-]+")
_BASE64 = re.compile(r"[A-Za-z0-9+/=]+")
_MODULE = re.compile(r'<script type="module">(.*?)</script>', re.DOTALL)
_BLOB = re.compile(r'const base64Str = "([^"]*)"')
# The viewer injects these page-wide rules for a full-window app. On a report page
# `html{overflow:hidden}` stops the whole page from scrolling and `body{margin:0}`
# resets the page's own layout, so both are removed. Its panel-scoped rules stay.
_PAGE_WIDE_CSS = ("html{overflow:hidden}", "body{margin:0}")


class TrameExport(NamedTuple):
    """The two parts of a trame-pyvista HTML export."""

    viewer: str  # vtk.js offline viewer, a module script body
    data: str  # the scene, base64 of a zip


def split_trame_export(html: str) -> TrameExport:
    """Return the viewer code and the scene blob from one exported page."""
    viewers = []
    for match in _MODULE.finditer(html):
        if "OfflineLocalView" not in match.group(1):
            continue
        if not html[match.end() :].lstrip().startswith("<"):
            # The first closing tag ended the match early, so code remains after it.
            raise ValueError(
                "viewer code contains a closing script tag and cannot be inlined"
            )
        viewers.append(match.group(1))
    if len(viewers) != 1:
        raise ValueError(
            f"expected one viewer script in the export, found {len(viewers)}"
        )
    viewer = viewers[0]
    blob = _BLOB.search(html)
    if blob is None or not blob.group(1):
        raise ValueError("no scene data found in the export")
    return TrameExport(viewer=viewer, data=blob.group(1))


class LayerScene(NamedTuple):
    """One render window with a crop outline and a map of layer to actor IDs."""

    data: str
    layers: dict[str, list[str]]
    outline: str


def _scene_record(data: str) -> dict:
    try:
        with zipfile.ZipFile(
            io.BytesIO(base64.b64decode(data, validate=True))
        ) as archive:
            return json.loads(archive.read("index.json"))
    except (ValueError, KeyError, zipfile.BadZipFile) as error:
        raise ValueError(f"data is not a vtk.js scene archive: {error}") from error


def _object_ids(scene: dict) -> dict[str, str]:
    found: dict[str, str] = {}

    def walk(node) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("id"), str) and isinstance(node.get("type"), str):
                found[node["id"]] = node["type"]
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(scene)
    return found


def scene_object_ids(data: str) -> dict[str, str]:
    """Map every object ID in a scene blob to its VTK class name."""
    return _object_ids(_scene_record(data)["scene"])


def _check_distinct_ids(scenes: dict[str, dict]) -> None:
    owner: dict[str, str] = {}
    for name, record in scenes.items():
        for key in _object_ids(record["scene"]):
            if key in owner:
                raise ValueError(
                    f"scenes {owner[key]!r} and {name!r} share object id {key}; "
                    "re-export with every plotter kept alive until the last export"
                )
            owner[key] = name


def check_distinct_scene_ids(data: dict[str, str]) -> None:
    """Reject reused PyVista memory addresses before combining exported scenes."""
    _check_distinct_ids({name: _scene_record(blob) for name, blob in data.items()})


def _renderer_parts(record: dict) -> tuple[dict, dict, list[dict]]:
    # An export from render_diff_figure has one renderer, one wireframe crop
    # outline and one or more surface actors. Reject unexpected export layouts.
    renderers = record["scene"].get("dependencies", [])
    if len(renderers) != 1 or renderers[0]["type"] != "vtkOpenGLRenderer":
        raise ValueError("overlay layers must each contain one renderer")
    renderer = renderers[0]
    outlines, surfaces = [], []
    for actor in renderer["dependencies"]:
        if actor["type"] != "vtkOpenGLActor":
            continue
        style = next(
            (
                item["properties"].get("representation")
                for item in actor["dependencies"]
                if item["type"] == "vtkOpenGLProperty"
            ),
            None,
        )
        if style not in (1, 2):
            raise ValueError("overlay actors must be wireframes or surfaces")
        (outlines if style == 1 else surfaces).append(actor)
    if len(outlines) != 1 or not surfaces:
        raise ValueError("overlay layers need one wireframe outline and surface actors")
    return renderer, outlines[0], surfaces


def combine_layers(data: dict[str, str]) -> LayerScene:
    """Pack registered scenes into one archive without duplicating geometry arrays."""
    if not data or not all(_NAME.fullmatch(name) for name in data):
        raise ValueError("overlay requires nonempty, safe layer names")
    records = {name: _scene_record(blob) for name, blob in data.items()}
    _check_distinct_ids(records)
    combined = next(iter(records.values()))
    target, outline, _ = _renderer_parts(combined)
    layers = {}
    for name, record in records.items():
        _, _, surfaces = _renderer_parts(record)
        layers[name] = [actor["id"] for actor in surfaces]
        if record is combined:
            continue
        for actor in surfaces:
            actor["parent"] = target["id"]
            target["dependencies"].append(actor)
            target["calls"].append(["addViewProp", [f"instance:${{{actor['id']}}}"]])
        for key, array in record["hashes"].items():
            if combined["hashes"].setdefault(key, array) != array:
                raise ValueError(f"overlay arrays disagree for hash {key}")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            zipfile.ZipInfo("index.json"),
            json.dumps(combined, separators=(",", ":")),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    return LayerScene(
        base64.b64encode(buffer.getvalue()).decode(), layers, outline["id"]
    )


# The offline module calls window.loadDataSet() as it starts. Load one scene and
# keep the poster and controls outside the node it clears.
_BOOT = """
window.global = window.global || {};
window.loadDataSet = function () {
  const ids = __LAYERS__;
  const outline = __OUTLINE__;
  const host = document.getElementById('vtk-overlay');
  const stage = document.getElementById('vtk-stage');
  const status = document.getElementById('vtk-status');
  const controls = document.getElementById('vtk-controls');
  const stills = document.getElementById('vtk-stills');
  const boxes = Array.from(controls.querySelectorAll('[data-vtk-layer]'));
  const expected = 1 + Object.values(ids).flat().length;
  const data = document.getElementById('vtk-data-overlay').textContent.trim();

  function fail() {
    stage.hidden = true;
    controls.disabled = true;
    stills.open = true;
    delete host.dataset.ready;
    status.textContent = 'Interactive 3D is unavailable. Use the still images below.';
  }
  try {
    OfflineLocalView.load(host, { base64Str: data });
  } catch (error) {
    fail();
    console.warn('Unable to load 3D layers', error);
    return;
  }
  const rw = window.global.renderWindow;
  if (!rw) { fail(); return; }
  const started = Date.now();
  const timer = setInterval(function () {
    const r = rw.getRenderers().find(renderer => renderer.getActors().length === expected);
    if (!r) {
      if (Date.now() - started > 20000) { clearInterval(timer); fail(); }
      return;
    }
    clearInterval(timer);
    try { wire(r); } catch (error) { fail(); console.warn('Unable to show 3D layers', error); }
  }, 50);

  function wire(renderer) {
    const camera = renderer.getActiveCamera();
    const actors = new Map(renderer.getActors().map(actor => [actor.get('remoteId').remoteId, actor]));
    const layers = Object.fromEntries(Object.entries(ids).map(([name, keys]) => [
      name, keys.map(key => {
        const actor = actors.get(key);
        return { actor, opacity: actor.getProperty().getOpacity() };
      }),
    ]));
    const crop = actors.get(outline);
    let direction = 'oblique';

    function render() {
      renderer.resetCameraClippingRange();
      rw.render();
    }
    function updateLayers() {
      const visible = boxes.filter(box => box.checked).map(box => box.dataset.vtkLayer);
      const multipleDiffs = visible.filter(name => name.startsWith('diff-')).length > 1;
      boxes.forEach(box => {
        const name = box.dataset.vtkLayer;
        const context = name === 'raw' || name === 'initial';
        const blend = context ? (visible.length > 1 ? 0.45 : 1) : (multipleDiffs ? 0.65 : 1);
        layers[name].forEach(({ actor, opacity }) => {
          actor.setVisibility(box.checked);
          actor.getProperty().setOpacity(opacity * blend);
        });
      });
      crop.setVisibility(visible.length > 0);
      status.textContent = visible.length ? '' : 'Select a layer to show it in 3D.';
      render();
    }
    function orient() {
      const point = camera.getFocalPoint();
      const offset = direction === 'top' ? [0, 0, camera.getDistance()] :
        Array(3).fill(camera.getDistance() / Math.sqrt(3));
      camera.setPosition(...point.map((x, i) => x + offset[i]));
      camera.setViewUp(...(direction === 'top' ? [0, 1, 0] : [0, 0, 1]));
    }
    function zoom(factor) {
      if (camera.getParallelProjection()) camera.setParallelScale(camera.getParallelScale() / factor);
      else camera.dolly(factor);
      render();
    }
    const bounds = crop.getBounds();
    function reset() {
      orient();
      renderer.resetCamera(bounds);
      render();
    }
    boxes.forEach(box => box.addEventListener('change', updateLayers));
    controls.querySelectorAll('[data-vtk-view]').forEach(button => {
      button.addEventListener('click', () => { direction = button.dataset.vtkView; orient(); render(); });
    });
    controls.querySelectorAll('[data-vtk-zoom]').forEach(button => {
      button.addEventListener('click', () => {
        const action = button.dataset.vtkZoom;
        if (action === 'reset') reset();
        else zoom(action === 'in' ? 1.2 : 1 / 1.2);
      });
    });
    host.addEventListener('wheel', function (event) {
      event.stopPropagation();
      // The user scrolls to zoom over the 3D view. preventDefault also keeps
      // Ctrl/Cmd wheel from resizing the whole browser page.
      event.preventDefault();
      if (event.deltaY) zoom(event.deltaY < 0 ? 1.12 : 1 / 1.12);
    }, { capture: true, passive: false });
    host.addEventListener('webglcontextlost', fail, true);
    updateLayers();
    reset();
    host.style.visibility = 'visible';
    controls.disabled = false;
    stills.open = false;
    host.dataset.ready = 'true';
  }
};
"""


def viewer_scripts(viewer: str, scene: LayerScene) -> str:
    """Inline a single scene and the controls for its named actor layers."""
    if not _BASE64.fullmatch(scene.data):
        raise ValueError("overlay data is not base64")
    if not all(
        _NAME.fullmatch(key) for key in (*scene.layers, scene.outline)
    ) or not all(_NAME.fullmatch(key) for ids in scene.layers.values() for key in ids):
        raise ValueError("unsafe overlay layer name or actor ID")
    block = f'<script type="text/plain" id="vtk-data-overlay">{scene.data}</script>'
    boot = _BOOT.replace("__LAYERS__", json.dumps(scene.layers)).replace(
        "__OUTLINE__", json.dumps(scene.outline)
    )
    for rule in _PAGE_WIDE_CSS:
        viewer = viewer.replace(rule, "")
    return f'{block}<script>{boot}</script><script type="module">{viewer}</script>'
