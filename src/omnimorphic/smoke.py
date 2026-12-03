"""Small synthetic pipeline and CUDA smoke; no data downloads."""

import json
import os
from pathlib import Path

import numpy as np

from . import Omnimorphic
from .render import AnalyticRenderer

SPACING = (1.0, 0.5, 0.5)


def fixture(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two touching anisotropic objects with an intentional split in the baseline."""
    z, y, x = np.indices((9, 22, 23))
    centers = (8 + seed % 2, 15 + seed % 2)
    shape = (z - 4) ** 2 + ((y - 10) * 0.5) ** 2
    reference = np.zeros(z.shape, dtype=np.uint32)
    for label, center in enumerate(centers, 1):
        reference[shape + ((x - center) * 0.5) ** 2 <= 2.25**2] = label
    baseline = reference.copy()
    baseline[(reference == 1) & (y > 10)] = 3
    expected = AnalyticRenderer()(reference, SPACING)
    data = np.clip(
        expected + np.random.default_rng(seed).normal(0, 0.008, z.shape), 0, 1
    )
    return np.rint(data * 65535).astype(np.uint16), reference, baseline


def require_sunk_cuda() -> None:
    """Reject CUDA workloads outside the approved node allocation."""
    if not os.getenv("SLURM_JOB_ID") or os.getenv("SLURMD_NODENAME") != "b300-135-019":
        raise RuntimeError("CUDA requires a Slurm allocation on b300-135-019")


def run_smoke(output: Path, *, device: str, learned: bool) -> Path:
    """Write a fresh synthetic example; CUDA mode enforces the approved allocation."""
    if device == "cuda":
        require_sunk_cuda()
        if not learned:
            raise ValueError("CUDA requires --learned")
    output.mkdir(parents=True, exist_ok=False)
    image, reference, baseline = fixture(2)
    np.save(output / "image.npy", image, allow_pickle=False)
    np.save(output / "reference.npy", reference, allow_pickle=False)
    np.save(output / "baseline.npy", baseline, allow_pickle=False)
    result = Omnimorphic().predict(
        image,
        voxel_size_um=SPACING,
        initial_labels=baseline,
        image_id="synthetic-test",
        include_evidence=True,
    )
    result.save(output / "analytic")
    summary = {
        "kind": "synthetic_engineering_smoke",
        "device": device,
        "node": os.getenv("SLURMD_NODENAME"),
        "job_id": os.getenv("SLURM_JOB_ID"),
        "hypotheses": result.hypotheses.num_rows,
    }
    if learned:
        import torch

        from .data import prepare_image
        from .learning import TrainingVolume, train_bundle

        torch.set_num_threads(1)
        if device == "cuda":
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Expected exactly one usable CUDA device")
            if "B300" not in torch.cuda.get_device_name(0):
                raise RuntimeError("Expected an NVIDIA B300")
            value = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda")
            summary.update(
                {
                    "gpu": torch.cuda.get_device_name(0),
                    "gpu_count": torch.cuda.device_count(),
                    "cuda_probe": (value @ value).cpu().tolist(),
                    "cuda": torch.version.cuda,
                    "torch": str(torch.__version__),
                }
            )

        def volume(seed):
            raw, ref, base = fixture(seed)
            return TrainingVolume(
                prepare_image(raw, voxel_size_um=SPACING)[1], ref, base, SPACING
            )

        bundle = train_bundle(
            [volume(0)], validation=[volume(1)], width=4, steps=2, device=device
        )
        gradients = [
            bundle.renderer_gradient_norm,
            *bundle.scorer_gradient_norm.values(),
        ]
        if not all(np.isfinite(value) and value > 0 for value in gradients):
            raise RuntimeError(
                "Smoke training did not exercise each model with finite gradients"
            )
        bundle.save(output / "smoke-weights.safetensors")
        reload = Omnimorphic.from_pretrained(
            output / "smoke-weights.safetensors", device=device
        )
        learned_result = reload.predict(
            image,
            voxel_size_um=SPACING,
            initial_labels=baseline,
            image_id="synthetic-test",
            include_evidence=True,
        )
        learned_result.save(output / "predictive")
        summary.update(
            {
                "gradients": gradients,
                "learned_hypotheses": learned_result.hypotheses.num_rows,
                "peak_cuda_bytes": torch.cuda.max_memory_allocated()
                if device == "cuda"
                else None,
            }
        )
    (output / "smoke.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return output
