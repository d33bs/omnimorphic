"""Image-independent analytic observation model."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


def mask_features(
    labels: np.ndarray, spacing: tuple[float, float, float]
) -> np.ndarray:
    """Return occupancy, instance boundary, and signed distance in micrometers."""
    labels = np.asarray(labels)
    occupied = labels > 0
    boundary = np.zeros(labels.shape, dtype=bool)
    for axis in range(3):
        first = [slice(None)] * 3
        second = [slice(None)] * 3
        first[axis] = slice(1, None)
        second[axis] = slice(None, -1)
        difference = labels[tuple(first)] != labels[tuple(second)]
        boundary[tuple(first)] |= difference
        boundary[tuple(second)] |= difference
    signed = ndi.distance_transform_edt(
        occupied, sampling=spacing
    ) - ndi.distance_transform_edt(~occupied, sampling=spacing)
    return np.stack(
        (
            occupied.astype(np.float32),
            boundary.astype(np.float32),
            signed.astype(np.float32),
        )
    )


@dataclass
class AnalyticRenderer:
    sigma_um: float | tuple[float, float, float] = 1.0
    foreground: float = 1.0
    background: float = 0.0
    interface_attenuation: float = 0.35

    def __call__(
        self, labels: np.ndarray, spacing: tuple[float, float, float]
    ) -> np.ndarray:
        sigma = (
            (self.sigma_um,) * 3
            if isinstance(self.sigma_um, (int, float))
            else self.sigma_um
        )
        labels = np.asarray(labels)
        occupied = labels > 0
        interface = np.zeros(labels.shape, dtype=bool)
        for axis in range(3):
            left = [slice(None)] * 3
            right = [slice(None)] * 3
            left[axis], right[axis] = slice(None, -1), slice(1, None)
            left, right = tuple(left), tuple(right)
            contact = occupied[left] & occupied[right] & (labels[left] != labels[right])
            interface[left] |= contact
            interface[right] |= contact
        emission = occupied.astype(np.float32)
        emission[interface] *= 1 - self.interface_attenuation
        blurred = ndi.gaussian_filter(
            emission,
            sigma=tuple(s / pitch for s, pitch in zip(sigma, spacing, strict=True)),
        )
        values = self.background + (self.foreground - self.background) * blurred
        return np.clip(values, 0, 1).astype(np.float32)

    def fit(
        self,
        labels: np.ndarray,
        observed: np.ndarray,
        spacing: tuple[float, float, float],
    ) -> "AnalyticRenderer":
        """Fit global intensities on training data only; retain the fixed blur."""
        del spacing
        mask = np.asarray(labels) > 0
        image = np.asarray(observed)
        if np.any(mask):
            self.foreground = float(np.clip(np.mean(image[mask]), 0, 1))
        if np.any(~mask):
            self.background = float(np.clip(np.mean(image[~mask]), 0, 1))
        return self
