"""Learned observation rendering and matched local candidate ranking."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter
from torch import nn
from torch.nn import functional as F

from omnimorphic.candidates import Region, generate_candidates
from omnimorphic.render import AnalyticRenderer


def _features(labels: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    try:
        from omnimorphic.render import mask_features
    except ImportError:
        occupied = labels != 0
        edge = occupied & ~binary_erosion(occupied)
        inside = distance_transform_edt(occupied, sampling=spacing)
        outside = distance_transform_edt(~occupied, sampling=spacing)
        return np.stack((occupied, edge, np.tanh((inside - outside) / 4))).astype(
            np.float32
        )
    return np.asarray(mask_features(labels, spacing), dtype=np.float32)


def _analytic(
    labels: np.ndarray,
    spacing: tuple[float, float, float],
    renderer: AnalyticRenderer | None = None,
) -> np.ndarray:
    try:
        from omnimorphic.render import AnalyticRenderer
    except ImportError:
        return gaussian_filter(
            (labels != 0).astype(np.float32), sigma=tuple(1 / x for x in spacing)
        )
    return np.asarray(
        (renderer or AnalyticRenderer())(labels, spacing), dtype=np.float32
    )


def _spacing(
    spacing: tuple[float, float, float], shape: tuple[int, int, int]
) -> torch.Tensor:
    return torch.tensor(np.log1p(spacing), dtype=torch.float32)[
        None, :, None, None, None
    ].expand(1, 3, *shape)


def _tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(array, dtype=np.float32).copy())[None, None]


class ResidualRenderer(nn.Module):
    """Short range, bounded correction of an analytic mask rendering."""

    def __init__(self, width: int = 96, blocks: int = 4, amplitude: float = 0.25):
        super().__init__()
        self.width, self.blocks, self.amplitude = width, blocks, amplitude
        self.entry = nn.Conv3d(6, width, 3, padding=1)
        self.layers = nn.ModuleList(
            nn.Conv3d(width, width, 3, padding=1) for _ in range(blocks)
        )
        self.exit = nn.Conv3d(width, 1, 1)

    def forward(
        self, features: torch.Tensor, spacing: torch.Tensor, analytic: torch.Tensor
    ) -> torch.Tensor:
        x = F.relu(self.entry(torch.cat((features, spacing), dim=1)))
        for layer in self.layers:
            x = x + F.relu(layer(x)) / max(1, self.blocks)
        return (analytic + self.amplitude * torch.tanh(self.exit(x))).clamp(0, 1)


class CandidateScorer(nn.Module):
    """Identical architecture for direct and predictive inputs."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(10, width, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(width, width, 3, padding=1),
            nn.ReLU(),
            nn.Linear(width, 1),
        )

    def forward(
        self,
        image: torch.Tensor,
        features: torch.Tensor,
        spacing: torch.Tensor,
        auxiliary: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        valid = (
            image.isfinite()
            & features.isfinite().all(dim=1, keepdim=True)
            & spacing.isfinite().all(dim=1, keepdim=True)
            & auxiliary.isfinite().all(dim=1, keepdim=True)
        )
        if valid_mask is not None:
            valid = valid & valid_mask.bool()
        inputs = torch.cat((image, features, spacing, auxiliary), dim=1)
        layers = list(self.net.children())
        x = torch.where(valid, inputs, 0)
        for layer in layers[:4]:
            x = layer(x)
            x = torch.where(valid, x, 0)
        pooled = x.sum(dim=(2, 3, 4)) / valid.sum(dim=(2, 3, 4)).clamp_min(1)
        return layers[-1](pooled).flatten()


@dataclass
class TrainingVolume:
    image: np.ndarray
    labels: np.ndarray
    baseline: np.ndarray
    spacing: tuple[float, float, float]
    valid: np.ndarray | None = None

    def __post_init__(self) -> None:
        if (
            self.image.ndim != 3
            or self.image.shape != self.labels.shape
            or self.image.shape != self.baseline.shape
        ):
            raise ValueError("image, labels and baseline must be aligned 3D arrays")
        if self.valid is not None and self.valid.shape != self.image.shape:
            raise ValueError("valid mask shape must match image")
        if len(self.spacing) != 3 or any(x <= 0 for x in self.spacing):
            raise ValueError("spacing must contain three positive values")


def _quality(
    reference: np.ndarray, candidate: np.ndarray, valid: np.ndarray | None
) -> float:
    try:
        from omnimorphic.metrics import instance_metrics
    except ImportError:
        mask = np.ones(reference.shape, bool) if valid is None else valid
        intersection = np.count_nonzero((reference == candidate) & mask)
        return float(intersection) / float(max(1, np.count_nonzero(mask)))
    result = instance_metrics(reference, candidate, valid=valid)
    return float(result["pq"] if isinstance(result, dict) else result.pq)


def _aux(prediction: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    residual = image - prediction
    return torch.cat((prediction, residual, residual.abs()), dim=1)


class LearnedBundle:
    def __init__(
        self,
        renderer: ResidualRenderer,
        direct: CandidateScorer,
        predictive: CandidateScorer,
        *,
        device: str = "cpu",
        use_analytic: bool = False,
        analytic_renderer: AnalyticRenderer | None = None,
    ):
        self.renderer = renderer.to(device).eval()
        self.scorers = {
            "direct": direct.to(device).eval(),
            "predictive": predictive.to(device).eval(),
        }
        self.device = device
        self.use_analytic = use_analytic
        self.analytic_renderer = analytic_renderer or AnalyticRenderer()
        self.candidate_provenance = {"real_baseline": 0, "clean": 0, "synthetic": 0}
        self.renderer_steps = 0
        self.scorer_steps = {"direct": 0, "predictive": 0}
        self.renderer_gradient_norm = 0.0
        self.scorer_gradient_norm = {"direct": 0.0, "predictive": 0.0}
        self.validation_reconstruction = None

    def _render_tensor(
        self, labels: np.ndarray, spacing: tuple[float, float, float]
    ) -> torch.Tensor:
        analytic = _tensor(_analytic(labels, spacing, self.analytic_renderer)).to(
            self.device
        )
        if self.use_analytic:
            return analytic
        features = torch.from_numpy(_features(labels, spacing))[None].to(self.device)
        return self.renderer(
            features, _spacing(spacing, labels.shape).to(self.device), analytic
        )

    @torch.no_grad()
    def render(
        self, labels: np.ndarray, spacing: tuple[float, float, float]
    ) -> np.ndarray:
        return self._render_tensor(labels, spacing)[0, 0].cpu().numpy()

    @torch.no_grad()
    def score(
        self,
        method: str,
        region: Region,
        observed_patch: np.ndarray,
        spacing: tuple[float, float, float],
    ) -> tuple[list[float], list[float]]:
        if method not in self.scorers:
            raise ValueError("method must be direct or predictive")
        image = _tensor(
            np.nan_to_num(observed_patch, nan=0.0, posinf=1.0, neginf=0.0)
        ).to(self.device)
        spac = _spacing(spacing, observed_patch.shape).to(self.device)
        scores, residuals = [], []
        for candidate in region.candidates:
            labels = candidate.labels
            if labels.shape != observed_patch.shape:
                raise ValueError("candidate labels must match observed patch")
            features = torch.from_numpy(_features(labels, spacing))[None].to(
                self.device
            )
            prediction = self._render_tensor(labels, spacing)
            auxiliary = (
                torch.zeros_like(_aux(prediction, image))
                if method == "direct"
                else _aux(prediction, image)
            )
            scores.append(
                float(self.scorers[method](image, features, spac, auxiliary).item())
            )
            residuals.append(float((image - prediction).abs().mean().item()))
        return scores, residuals

    @torch.no_grad()
    def _reconstruction_errors(
        self, volumes, seed: int, crops: int = 3
    ) -> tuple[list[float], list[float]]:
        """Masked L1 of the rendered image against the observed one, per crop."""
        learned_errors, analytic_errors = [], []
        for index, volume in enumerate(volumes):
            for window in _observation_crops(volume, seed + index, limit=crops):
                crop = _window(window)
                valid = (
                    np.ones(volume.image[crop].shape, bool)
                    if volume.valid is None
                    else volume.valid[crop].astype(bool)
                )
                if not valid.any():
                    continue
                labels = volume.labels[crop]
                base = _analytic(labels, volume.spacing, self.analytic_renderer)
                prediction = self.renderer(
                    torch.from_numpy(_features(labels, volume.spacing))[None].to(
                        self.device
                    ),
                    _spacing(volume.spacing, labels.shape).to(self.device),
                    _tensor(base).to(self.device),
                )
                learned_errors.append(
                    _masked_l1(
                        prediction[0, 0].cpu().numpy(), volume.image[crop], valid
                    )
                )
                analytic_errors.append(_masked_l1(base, volume.image[crop], valid))
        return learned_errors, analytic_errors

    def reconstruction(self, volumes, seed: int) -> dict:
        """Compare the learned and analytic renderers on reference masks.

        Read only: it does not change which renderer the bundle uses.
        """
        if not len(volumes):
            raise ValueError(
                "reconstruction needs at least one volume; no volume given"
            )
        learned, analytic = self._reconstruction_errors(volumes, seed)
        if not learned:
            raise ValueError("reconstruction needs at least one valid voxel")
        return {
            "learned_l1": float(np.mean(learned)),
            "analytic_l1": float(np.mean(analytic)),
            "crops": len(learned),
            "volumes": len(volumes),
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        tensors = {}
        for prefix, model in [("renderer", self.renderer), *self.scorers.items()]:
            tensors.update(
                {
                    f"{prefix}.{key}": value.detach().cpu().contiguous()
                    for key, value in model.state_dict().items()
                }
            )
        metadata = {
            "width": str(self.renderer.width),
            "blocks": str(self.renderer.blocks),
            "amplitude": str(self.renderer.amplitude),
            "use_analytic": str(self.use_analytic),
            "analytic": json.dumps(vars(self.analytic_renderer)),
            "candidate_provenance": json.dumps(self.candidate_provenance),
            "normalization": "input image is float32 in [0,1]; no per-candidate fitting",
            "renderer_steps": str(self.renderer_steps),
            "scorer_steps": json.dumps(self.scorer_steps),
            "validation_reconstruction": json.dumps(self.validation_reconstruction),
        }
        save_file(tensors, str(path), metadata=metadata)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> LearnedBundle:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
        width = int(metadata["width"])
        bundle = cls(
            ResidualRenderer(
                width, int(metadata["blocks"]), float(metadata["amplitude"])
            ),
            CandidateScorer(width),
            CandidateScorer(width),
            device=device,
            use_analytic=metadata["use_analytic"] == "True",
            analytic_renderer=AnalyticRenderer(
                **(
                    {"interface_attenuation": 0.0}
                    | json.loads(metadata.get("analytic", "{}"))
                )
            ),
        )
        tensors = load_file(str(path), device="cpu")
        for prefix, model in [("renderer", bundle.renderer), *bundle.scorers.items()]:
            model.load_state_dict(
                {
                    key[len(prefix) + 1 :]: value
                    for key, value in tensors.items()
                    if key.startswith(prefix + ".")
                }
            )
        bundle.candidate_provenance = json.loads(
            metadata.get("candidate_provenance", "{}")
        )
        bundle.renderer_steps = int(metadata["renderer_steps"])
        bundle.scorer_steps = json.loads(metadata["scorer_steps"])
        bundle.validation_reconstruction = json.loads(
            metadata["validation_reconstruction"]
        )
        return bundle


PATCH_SHAPE = (32, 96, 96)


def _observation_crops(volume: TrainingVolume, seed: int, limit: int = 8) -> tuple:
    """Seeded, bounded crops near annotated voxels (or valid background)."""
    eligible = (
        (volume.labels > 0)
        if volume.valid is None
        else (volume.labels > 0) & volume.valid
    )
    flat = np.flatnonzero(eligible)
    if not flat.size and volume.valid is not None:
        flat = np.flatnonzero(volume.valid)
    if not flat.size:
        return (
            tuple(
                (0, min(n, cap))
                for n, cap in zip(volume.image.shape, PATCH_SHAPE, strict=True)
            ),
        )
    rng = np.random.default_rng(seed)
    indices = rng.choice(flat.size, size=min(limit, flat.size), replace=False)
    centers = np.unravel_index(flat[indices], volume.image.shape)
    return tuple(
        dict.fromkeys(
            tuple(
                (sl.start, sl.stop)
                for sl in _crops(
                    volume.image.shape,
                    (slice(z, z + 1), slice(y, y + 1), slice(x, x + 1)),
                )
            )
            for z, y, x in zip(*centers, strict=True)
        )
    )


def _window(crop):
    return tuple(slice(*bounds) for bounds in crop)


def _crops(shape: tuple[int, int, int], roi: tuple[slice, slice, slice]):
    """Deterministic bounded crop containing the center of a proposal."""
    return tuple(
        slice(
            max(0, min((sl.start + sl.stop - cap) // 2, size - cap)),
            min(size, max(0, min((sl.start + sl.stop - cap) // 2, size - cap)) + cap),
        )
        for sl, size, cap in zip(roi, shape, PATCH_SHAPE, strict=True)
    )


def _patches(volume: TrainingVolume):
    """Real baseline proposals plus clean and synthetic training-only controls.

    Synthetic candidates split a reference object through the same proposal
    generator. They never replace the real baseline candidate set.
    """
    regions = list(generate_candidates(volume.baseline, volume.spacing))
    clean = generate_candidates(volume.labels, volume.spacing)
    regions.extend(clean[:2])
    for region in regions:
        crop = _crops(volume.image.shape, region.roi)
        local = tuple(
            slice(
                crop[d].start - region.roi[d].start, crop[d].stop - region.roi[d].start
            )
            for d in range(3)
        )
        # Large ROIs can extend beyond the bounded crop; take the intersection.
        intersection = tuple(
            slice(
                max(crop[d].start, region.roi[d].start),
                min(crop[d].stop, region.roi[d].stop),
            )
            for d in range(3)
        )
        if any(sl.start >= sl.stop for sl in intersection):
            continue
        local = tuple(
            slice(
                intersection[d].start - region.roi[d].start,
                intersection[d].stop - region.roi[d].start,
            )
            for d in range(3)
        )
        within = tuple(
            slice(
                intersection[d].start - crop[d].start,
                intersection[d].stop - crop[d].start,
            )
            for d in range(3)
        )
        labels = []
        for candidate in region.candidates:
            patch = (
                volume.baseline[crop].copy()
                if region in regions[: len(regions) - len(clean[:2])]
                else volume.labels[crop].copy()
            )
            patch[within] = candidate.labels[local]
            labels.append((patch, candidate.action))
        if labels:
            is_clean = region in regions[len(regions) - len(clean[:2]) :]
            if is_clean and len(labels) > 1:
                yield crop, labels[:1], "clean"
                yield crop, labels, "synthetic"
            else:
                yield crop, labels, "clean" if is_clean else "real_baseline"


def _pair_weights(actions, delete_weight: float) -> list[float]:
    """Ranking weight per candidate pair: pairs touching a delete get boosted."""
    if delete_weight < 1:
        raise ValueError("delete weight must be at least 1")
    return [
        delete_weight if ("delete" in (actions[i], actions[j])) else 1.0
        for i in range(len(actions))
        for j in range(i + 1, len(actions))
    ]


def _masked_l1(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    return float(np.abs(a - b)[valid].mean())


def _training_signature(
    train, validation, device, width, seed, learning_rate, tie_tolerance, delete_weight
):
    digest = hashlib.sha256()
    digest.update(
        repr(
            (device, width, seed, learning_rate, tie_tolerance, delete_weight)
        ).encode()
    )
    for group in (train, validation or ()):
        digest.update(str(len(group)).encode())
        for volume in group:
            digest.update(repr(volume.spacing).encode())
            for array in (volume.image, volume.labels, volume.baseline, volume.valid):
                if array is None:
                    digest.update(b"none")
                else:
                    array = np.ascontiguousarray(array)
                    digest.update(repr((array.shape, array.dtype.str)).encode())
                    digest.update(array.tobytes())
    return digest.hexdigest()


def _atomic_checkpoint(path: Path, state: dict) -> None:
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def train_bundle(
    train: list[TrainingVolume] | tuple[TrainingVolume, ...],
    *,
    device: str = "cpu",
    steps: int = 2,
    width: int = 4,
    seed: int = 0,
    validation: list[TrainingVolume] | tuple[TrainingVolume, ...] | None = None,
    checkpoint: Path | None = None,
    checkpoint_interval: int = 1,
    resume: bool = False,
    learning_rate: float = 1e-3,
    tie_tolerance: float = 0.01,
    delete_weight: float = 1.0,
) -> LearnedBundle:
    if not train or steps < 0 or width < 1 or checkpoint_interval < 1:
        raise ValueError(
            "nonempty train, nonnegative steps and positive width required"
        )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    analytic = AnalyticRenderer()
    # Fit shared appearance once from valid training voxels. Validation is read only.
    foreground, background = [], []
    for volume in train:
        valid = (
            np.ones(volume.image.shape, bool)
            if volume.valid is None
            else volume.valid.astype(bool)
        )
        foreground.extend(volume.image[valid & (volume.labels > 0)].tolist())
        background.extend(volume.image[valid & (volume.labels == 0)].tolist())
    if foreground:
        analytic.foreground = float(np.clip(np.mean(foreground), 0, 1))
    if background:
        analytic.background = float(np.clip(np.mean(background), 0, 1))
    renderer = ResidualRenderer(width).to(device)
    direct = CandidateScorer(width).to(device)
    predictive = CandidateScorer(width).to(device)
    bundle = LearnedBundle(
        renderer, direct, predictive, device=device, analytic_renderer=analytic
    )
    ropt = torch.optim.Adam(renderer.parameters(), lr=learning_rate)
    scorer_optimizers = {
        name: torch.optim.Adam(scorer.parameters(), lr=learning_rate)
        for name, scorer in bundle.scorers.items()
    }
    signature = _training_signature(
        train,
        validation,
        device,
        width,
        seed,
        learning_rate,
        tie_tolerance,
        delete_weight,
    )
    state = None
    start = 0
    if resume:
        if checkpoint is None or not Path(checkpoint).exists():
            raise FileNotFoundError(checkpoint)
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state.get("version") != 1 or state.get("signature") != signature:
            raise ValueError("checkpoint settings or inputs are incompatible")
        renderer.load_state_dict(state["renderer"])
        ropt.load_state_dict(state["renderer_optimizer"])
        start = int(state["renderer_step"])
        if start > steps:
            raise ValueError("checkpoint renderer progress exceeds requested steps")
        for name, scorer in bundle.scorers.items():
            scorer.load_state_dict(state["scorers"][name])
            scorer_optimizers[name].load_state_dict(state["scorer_optimizers"][name])
        random.setstate(state["python_rng"])
        numpy_rng = state["numpy_rng"]
        np.random.set_state(
            (numpy_rng[0], np.asarray(numpy_rng[1], dtype=np.uint32), *numpy_rng[2:])
        )
        torch.set_rng_state(state["rng"].cpu())
        if torch.cuda.is_available() and "cuda_rng" in state:
            torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda_rng"]])
    progress = {"renderer": start, "direct": 0, "predictive": 0}
    if state is not None and start == steps:
        progress.update(state["progress"])
    elif state is not None:
        # A changed renderer invalidates both scorer targets and predictions.
        for name, scorer in bundle.scorers.items():
            scorer.load_state_dict(state["initial_scorers"][name])
            scorer_optimizers[name] = torch.optim.Adam(
                scorer.parameters(), lr=learning_rate
            )
    initial_scorers = (
        state["initial_scorers"]
        if state is not None
        else {
            name: {key: value.clone() for key, value in scorer.state_dict().items()}
            for name, scorer in bundle.scorers.items()
        }
    )

    def save_progress(force=False):
        if checkpoint is None:
            return
        if not force and sum(progress.values()) % checkpoint_interval:
            return
        _atomic_checkpoint(
            Path(checkpoint),
            {
                "version": 1,
                "signature": signature,
                "progress": progress.copy(),
                "renderer_step": progress["renderer"],
                "renderer": renderer.state_dict(),
                "renderer_optimizer": ropt.state_dict(),
                "scorers": {
                    name: scorer.state_dict() for name, scorer in bundle.scorers.items()
                },
                "initial_scorers": initial_scorers,
                "scorer_optimizers": {
                    name: optimizer.state_dict()
                    for name, optimizer in scorer_optimizers.items()
                },
                "python_rng": random.getstate(),
                "numpy_rng": (
                    np.random.get_state()[0],
                    np.random.get_state()[1].tolist(),
                    *np.random.get_state()[2:],
                ),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else [],
            },
        )

    train_crops = [
        _observation_crops(volume, seed + index) for index, volume in enumerate(train)
    ]
    for step in range(start, steps):
        index = step % len(train)
        volume, crops = train[index], train_crops[index]
        crop = _window(crops[(step // len(train)) % len(crops)])
        reference = volume.labels[crop]
        observed = volume.image[crop]
        valid_np = (
            np.ones(observed.shape, bool)
            if volume.valid is None
            else volume.valid[crop].astype(bool)
        )
        if not valid_np.any():
            progress["renderer"] = step + 1
            save_progress()
            continue
        image = _tensor(observed).to(device)
        valid = _tensor(valid_np).to(device)
        feat = torch.from_numpy(_features(reference, volume.spacing))[None].to(device)
        base = _tensor(_analytic(reference, volume.spacing, analytic)).to(device)
        spac = _spacing(volume.spacing, observed.shape).to(device)
        renderer.train()
        ropt.zero_grad()
        predicted = renderer(feat, spac, base)
        loss = ((predicted - image).abs() * valid).sum() / valid.sum()
        for d in (2, 3, 4):
            if image.shape[d] < 2:
                continue
            adjacent = valid.narrow(d, 0, valid.shape[d] - 1) * valid.narrow(
                d, 1, valid.shape[d] - 1
            )
            loss = loss + 0.1 * (
                (predicted.diff(dim=d) - image.diff(dim=d)).abs() * adjacent
            ).sum() / adjacent.sum().clamp_min(1)
        loss.backward()
        bundle.renderer_gradient_norm = sum(
            float(p.grad.abs().sum())
            for p in renderer.parameters()
            if p.grad is not None
        )
        ropt.step()
        progress["renderer"] = step + 1
        save_progress()
    renderer.eval()
    for parameter in renderer.parameters():
        parameter.requires_grad_(False)
    bundle.renderer_steps = steps
    if validation:
        learned_errors, analytic_errors = bundle._reconstruction_errors(
            validation, seed
        )
        if learned_errors:
            bundle.validation_reconstruction = {
                "learned_l1": float(np.mean(learned_errors)),
                "analytic_l1": float(np.mean(analytic_errors)),
            }
            bundle.use_analytic = (
                bundle.validation_reconstruction["learned_l1"]
                >= bundle.validation_reconstruction["analytic_l1"]
            )
    for volume in train:
        for _, candidates, provenance in _patches(volume):
            bundle.candidate_provenance[provenance] += len(candidates)
    # Both scorers traverse the same patches and targets. The renderer choice is frozen.
    volume_patches = {id(volume): list(_patches(volume)) for volume in train}
    for name, scorer in bundle.scorers.items():
        optimizer = scorer_optimizers[name]
        for step in range(progress[name], steps):
            volume = train[step % len(train)]
            available = volume_patches[id(volume)]
            if not available:
                progress[name] = step + 1
                save_progress()
                continue
            crop, candidates, _ = available[step % len(available)]
            valid_np = (
                np.ones(volume.image[crop].shape, bool)
                if volume.valid is None
                else volume.valid[crop].astype(bool)
            )
            if not valid_np.any():
                progress[name] = step + 1
                save_progress()
                continue
            image = _tensor(volume.image[crop] * valid_np).to(device)
            spac = _spacing(volume.spacing, volume.image[crop].shape).to(device)
            scores, qualities, actions = [], [], []
            scorer.train()
            optimizer.zero_grad()
            for labels, action in candidates:
                actions.append(action)
                feat = torch.from_numpy(_features(labels, volume.spacing))[None].to(
                    device
                )
                feat = feat * _tensor(valid_np).to(device)
                with torch.no_grad():
                    prediction = bundle._render_tensor(
                        labels, volume.spacing
                    ) * _tensor(valid_np).to(device)
                aux = (
                    torch.zeros_like(_aux(prediction, image))
                    if name == "direct"
                    else _aux(prediction, image)
                )
                scores.append(
                    scorer(image, feat, spac, aux, _tensor(valid_np).to(device))
                )
                qualities.append(_quality(volume.labels[crop], labels, valid_np))
            pair_weights = _pair_weights(actions, delete_weight)
            values = torch.cat(scores)
            target = torch.tensor(qualities, dtype=torch.float32, device=device)
            loss = F.mse_loss(values, target)
            terms, weights, index = [], [], 0
            for i in range(len(qualities)):
                for j in range(i + 1, len(qualities)):
                    if abs(qualities[i] - qualities[j]) > tie_tolerance:
                        terms.append(
                            F.softplus(
                                -np.sign(qualities[j] - qualities[i])
                                * (values[j] - values[i])
                            )
                        )
                        weights.append(pair_weights[index])
                    index += 1
            if terms:
                loss = loss + torch.stack(terms).mul(
                    torch.tensor(weights, device=device)
                ).sum() / len(terms)
            loss.backward()
            bundle.scorer_gradient_norm[name] = sum(
                float(p.grad.abs().sum())
                for p in scorer.parameters()
                if p.grad is not None
            )
            optimizer.step()
            scorer.eval()
            progress[name] = step + 1
            save_progress()
        bundle.scorer_steps[name] = steps
    save_progress(force=True)
    return bundle
