# Omnimorphic

Omnimorphic is a research prototype for refining 3D nuclear instance segmentation from single-channel fluorescence images. It starts with a watershed baseline or supplied labels, proposes local split and merge edits, and keeps the original labels where alternatives are weak, ambiguous, or conflicting. It saves alternatives and their evidence alongside the chosen mask. Scores are not probabilities.

## Quick start

```sh
uv sync --locked
uv run --locked omnimorphic demo --output runs/synthetic
uv run --locked python scripts/verify_smoke.py runs/synthetic
```

To segment a local 3D ZYX NumPy array with known voxel spacing (Z, Y, X in micrometers):

```sh
uv run --locked omnimorphic segment --image nuclei.npy \
  --initial-labels baseline.npy --axes ZYX --voxel-size-um 2.0 0.208 0.208 \
  --evidence --output runs/nuclei
```

Omit `--initial-labels` to use the internal watershed. Omit spacing for voxel coordinates and no physical morphology. TIFF and local Zarr inputs are also accepted; TIFF and NPY inputs must already be in ZYX order. Each output must be a new path.

```python
from omnimorphic import Omnimorphic

result = Omnimorphic().predict(image, voxel_size_um=(2.0, 0.208, 0.208))
result.save("runs/nuclei")
```

## Learned scoring and evaluation

```sh
uv run --locked --extra learning omnimorphic demo --learned --output runs/learned-smoke
uv run --locked --extra learning omnimorphic train --manifest splits.json \
  --steps 2 --width 4 --output runs/pilot.safetensors
uv run --locked --extra learning omnimorphic evaluate --manifest splits.json \
  --weights runs/pilot.safetensors --output runs/pilot-metrics.json
```

The smoke weights only test training, serialization, and inference. No scientifically validated weights are shipped. The trained single-channel prototype is on [Hugging Face](https://huggingface.co/d33bs/omnimorphic) with its [model card](docs/model-card.md); better image prediction has not been shown to improve segmentation. See the [model card](docs/model-card.md), [data notes](docs/data.md), [HTML reports](docs/reports.md), [output contract](docs/artifacts.md), and [SUNK runbook](docs/sunk.md). The research plan is [Omnimorphic-PLAN.md](Omnimorphic-PLAN.md).

## Development

The project follows the local CU-DBMI uv research-software template: `src` layout, `uv.lock`, setuptools-scm, Ruff, pytest, Poe tasks, pre-commit, CI, and citation metadata. The base package does not install PyTorch.

```sh
uv run --locked --extra learning --group reader poe pipeline
uv build
```

BSD-3-Clause; see [LICENSE](LICENSE). Template-derived scaffold and references are credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
