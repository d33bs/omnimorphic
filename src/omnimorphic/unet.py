"""A small anisotropic 3D U-Net that predicts foreground and a normalized distance map.

It is trained on the xy-downsampled volumes from ``segmenter`` and read out with
``instances_from_prediction``. This is the segmenter baseline for the headroom
test. It is deliberately simple, so its errors are realistic and not tuned away.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from .segmenter import distance_targets

POOLS = ((1, 2, 2), (2, 2, 2), (2, 2, 2))
MULTIPLE = (4, 8, 8)  # patch sizes must divide by the product of POOLS per axis
MAX_POINTS = 50_000


@dataclass(eq=False, frozen=True)
class Volume:
    """One training volume at the network's resolution, with its targets."""

    image: np.ndarray
    foreground: np.ndarray
    distance: np.ndarray
    points: np.ndarray
    spacing: tuple[float, float, float]

    @classmethod
    def from_arrays(
        cls,
        image: np.ndarray,
        labels: np.ndarray,
        spacing: tuple[float, float, float],
    ) -> "Volume":
        foreground = (np.asarray(labels) > 0).astype(np.float32)
        points = np.argwhere(foreground > 0)
        if len(points) > MAX_POINTS:
            points = points[:: len(points) // MAX_POINTS + 1]
        return cls(
            np.asarray(image, dtype=np.float32),
            foreground,
            distance_targets(labels, spacing),
            points,
            spacing,
        )


def _block(inputs: int, outputs: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for size in (inputs, outputs):
        layers += [
            nn.Conv3d(size, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(math.gcd(4, outputs), outputs),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers)


class UNet3D(nn.Module):
    """Three pooling levels. Output channel 0 is the foreground logit, 1 the distance logit."""

    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.width = width
        sizes = (width, 2 * width, 4 * width, 8 * width)
        self.encoders = nn.ModuleList(
            _block(a, b) for a, b in zip((1, *sizes[:2], sizes[2]), sizes, strict=True)
        )
        self.pools = nn.ModuleList(nn.MaxPool3d(p) for p in POOLS)
        self.ups = nn.ModuleList(
            nn.ConvTranspose3d(sizes[i + 1], sizes[i], POOLS[i], stride=POOLS[i])
            for i in range(3)
        )
        self.decoders = nn.ModuleList(_block(2 * sizes[i], sizes[i]) for i in range(3))
        self.head = nn.Conv3d(sizes[0], 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if any(n % m for n, m in zip(x.shape[2:], MULTIPLE, strict=True)):
            raise ValueError(f"input sizes must be multiples of {MULTIPLE}")
        skips = []
        for index, encoder in enumerate(self.encoders[:-1]):
            x = encoder(x)
            skips.append(x)
            x = self.pools[index](x)
        x = self.encoders[-1](x)
        for index in (2, 1, 0):
            x = self.ups[index](x)
            x = self.decoders[index](torch.cat([x, skips[index]], dim=1))
        return self.head(x)


def sample_patch(
    volume: Volume,
    patch: tuple[int, int, int],
    rng: np.random.Generator,
    foreground_bias: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random augmented patch. With probability ``foreground_bias`` it is centred on an object."""
    arrays = [volume.image, volume.foreground, volume.distance]
    pads = [(0, max(0, p - n)) for p, n in zip(patch, volume.image.shape, strict=True)]
    if any(after for _, after in pads):
        arrays = [np.pad(a, pads, mode="edge") for a in arrays]
    shape = arrays[0].shape
    if len(volume.points) and rng.random() < foreground_bias:
        center = volume.points[rng.integers(len(volume.points))]
    else:
        center = np.array([rng.integers(n) for n in shape])
    start = [
        int(np.clip(c - p // 2, 0, n - p))
        for c, p, n in zip(center, patch, shape, strict=True)
    ]
    window = tuple(slice(s, s + p) for s, p in zip(start, patch, strict=True))
    image, foreground, distance = (a[window] for a in arrays)
    for axis in range(3):
        if rng.random() < 0.5:
            image, foreground, distance = (
                np.flip(a, axis) for a in (image, foreground, distance)
            )
    image = np.clip(image * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05), 0, 1)
    return (
        np.ascontiguousarray(image, dtype=np.float32),
        np.ascontiguousarray(foreground, dtype=np.float32),
        np.ascontiguousarray(distance, dtype=np.float32),
    )


def _loss(out: torch.Tensor, foreground: torch.Tensor, distance: torch.Tensor):
    logit = out[:, 0]
    probability = torch.sigmoid(logit)
    overlap = (probability * foreground).sum()
    dice = 1 - (2 * overlap + 1) / (probability.sum() + foreground.sum() + 1)
    return (
        F.binary_cross_entropy_with_logits(logit, foreground)
        + dice
        + F.mse_loss(torch.sigmoid(out[:, 1]), distance)
    )


def train_segmenter(
    volumes: list[Volume],
    *,
    steps: int,
    patch: tuple[int, int, int] = (32, 128, 128),
    batch_size: int = 4,
    width: int = 8,
    lr: float = 2e-3,
    seed: int = 0,
    device: str = "cpu",
    amp: bool = False,
    foreground_bias: float = 0.7,
) -> tuple[UNet3D, list[float]]:
    """Train from scratch on random patches. Returns the model and the loss per step."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = UNet3D(width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history: list[float] = []
    model.train()
    for _ in range(steps):
        batch = [
            sample_patch(
                volumes[int(rng.integers(len(volumes)))], patch, rng, foreground_bias
            )
            for _ in range(batch_size)
        ]
        image, foreground, distance = (
            torch.from_numpy(np.stack(a)).to(device) for a in zip(*batch, strict=True)
        )
        with torch.autocast(
            device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp
        ):
            out = model(image[:, None])
        loss = _loss(out.float(), foreground, distance)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return model, history


def _starts(size: int, patch: int, stride: int) -> list[int]:
    if size <= patch:
        return [0]
    starts = list(range(0, size - patch + 1, stride))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts


def predict_volume(
    model: UNet3D,
    image: np.ndarray,
    *,
    patch: tuple[int, int, int] = (32, 128, 128),
    overlap: float = 0.5,
    device: str = "cpu",
    batch_size: int = 4,
    amp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window foreground probability and distance map for a whole volume."""
    model = model.to(device).eval()
    image = np.asarray(image, dtype=np.float32)
    shape = image.shape
    pads = [(0, max(0, p - n)) for p, n in zip(patch, shape, strict=True)]
    padded = np.pad(image, pads, mode="edge") if any(a for _, a in pads) else image
    strides = [max(1, int(p * (1 - overlap))) for p in patch]
    corners = [
        (z, y, x)
        for z in _starts(padded.shape[0], patch[0], strides[0])
        for y in _starts(padded.shape[1], patch[1], strides[1])
        for x in _starts(padded.shape[2], patch[2], strides[2])
    ]
    total = np.zeros((2, *padded.shape), dtype=np.float32)
    count = np.zeros(padded.shape, dtype=np.float32)
    with torch.no_grad():
        for first in range(0, len(corners), batch_size):
            group = corners[first : first + batch_size]
            tiles = np.stack(
                [
                    padded[z : z + patch[0], y : y + patch[1], x : x + patch[2]]
                    for z, y, x in group
                ]
            )
            tensor = torch.from_numpy(tiles)[:, None].to(device)
            with torch.autocast(
                device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp
            ):
                out = model(tensor)
            probability = torch.sigmoid(out.float()).cpu().numpy()
            for (z, y, x), result in zip(group, probability, strict=True):
                window = (
                    slice(z, z + patch[0]),
                    slice(y, y + patch[1]),
                    slice(x, x + patch[2]),
                )
                total[(slice(None), *window)] += result
                count[window] += 1
    mean = total / count
    crop = tuple(slice(0, n) for n in shape)
    return mean[0][crop], mean[1][crop]


def save_segmenter(model: UNet3D, path: str | Path, receipt: dict) -> None:
    """Write weights (safetensors) and a JSON receipt beside them."""
    path = Path(path)
    state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
    }
    save_file(state, str(path))
    receipt = {**receipt, "width": model.width}
    path.with_suffix(".json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )


def load_segmenter(path: str | Path, device: str = "cpu") -> tuple[UNet3D, dict]:
    """Reload weights and the receipt written by ``save_segmenter``."""
    path = Path(path)
    receipt = json.loads(path.with_suffix(".json").read_text())
    model = UNet3D(int(receipt["width"]))
    model.load_state_dict(load_file(str(path)))
    return model.to(device).eval(), receipt
