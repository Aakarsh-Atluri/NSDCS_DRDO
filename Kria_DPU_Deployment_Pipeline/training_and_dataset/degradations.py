"""
degradations.py — Physically-Motivated Synthetic Degradation Engine
====================================================================

Core module implementing four physically-motivated synthetic degradation
models for multi-spectral imagery, plus compound degradation pipelines.
Designed for generating paired training data for Restormer image
restoration networks.

Degradation Models
------------------
1. **Fog / Haze** — Koschmieder atmospheric scattering model
2. **Atmospheric Turbulence** — Multi-scale displacement fields
3. **Vibration / Motion Blur** — Random-trajectory convolution kernels
4. **Low-Light + Sensor Noise** — Poisson-Gaussian noise model

Each degradation supports three severity tiers: *mild*, *moderate*, *severe*.
All public methods accept ``uint8`` images and return ``uint8`` images.
Reproducibility is ensured via a configurable NumPy random seed.

Usage
-----
>>> from pipeline.degradations import DegradationEngine
>>> engine = DegradationEngine(seed=42)
>>> hazy = engine.apply_fog(image, severity='moderate', is_thermal=False)
>>> all_variants = engine.apply_all(image)

References
----------
- Koschmieder, H. (1924). *Theorie der horizontalen Sichtweite*.
- Zhu, Q. et al. (2015). A fast single image haze removal algorithm
  using color attenuation prior. *IEEE TIP*.
- Anantrasirichai, N. et al. (2013). Atmospheric turbulence mitigation
  using complex wavelet-based image fusion. *IEEE TIP*.

Author : NSDCS Pipeline
License: MIT
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Severity parameter dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FogParams:
    """Parameters for the Koschmieder fog/haze model.

    Attributes
    ----------
    beta_range : tuple[float, float]
        Scattering coefficient range ``(min, max)`` for the extinction
        term ``t(x) = exp(-beta * d(x))``.
    airlight : float
        Global atmospheric light intensity *A* in ``[0, 1]``.
    """
    beta_range: tuple[float, float]
    airlight: float


@dataclass(frozen=True)
class TurbulenceParams:
    """Parameters for multi-scale atmospheric turbulence warping.

    Attributes
    ----------
    amplitude : float
        Peak displacement in pixels.
    blur_sigma : float
        Gaussian blur applied to the final warped image (simulates
        atmospheric blur accompanying tilt/shift).
    """
    amplitude: float
    blur_sigma: float


@dataclass(frozen=True)
class VibrationBlurParams:
    """Parameters for random-trajectory motion-blur kernels.

    Attributes
    ----------
    kernel_size : int
        Spatial extent of the blur kernel (odd integer).
    n_steps : int
        Number of random-walk steps used to draw the motion trajectory.
    """
    kernel_size: int
    n_steps: int


@dataclass(frozen=True)
class LowLightParams:
    """Parameters for the Poisson-Gaussian low-light noise model.

    Attributes
    ----------
    gamma : float
        Gamma exponent for brightness reduction (>1 ⇒ darker).
    read_noise_sigma : float
        Standard deviation of additive Gaussian read noise, expressed
        on the ``[0, 1]`` floating-point scale.
    """
    gamma: float
    read_noise_sigma: float


# ---------------------------------------------------------------------------
# Pre-defined severity presets
# ---------------------------------------------------------------------------

FOG_PRESETS: dict[str, FogParams] = {
    "mild":     FogParams(beta_range=(0.3, 0.6), airlight=0.75),
    "moderate": FogParams(beta_range=(0.6, 1.0), airlight=0.80),
    "severe":   FogParams(beta_range=(1.0, 1.5), airlight=0.85),
}

TURBULENCE_PRESETS: dict[str, TurbulenceParams] = {
    "mild":     TurbulenceParams(amplitude=2.0,  blur_sigma=0.4),
    "moderate": TurbulenceParams(amplitude=4.0,  blur_sigma=0.8),
    "severe":   TurbulenceParams(amplitude=7.0, blur_sigma=1.2),
}

VIBRATION_BLUR_PRESETS: dict[str, VibrationBlurParams] = {
    "mild":     VibrationBlurParams(kernel_size=7,  n_steps=40),
    "moderate": VibrationBlurParams(kernel_size=11, n_steps=60),
    "severe":   VibrationBlurParams(kernel_size=15, n_steps=80),
}

LOW_LIGHT_PRESETS: dict[str, LowLightParams] = {
    "mild":     LowLightParams(gamma=1.5, read_noise_sigma=5.0 / 255.0),
    "moderate": LowLightParams(gamma=1.8, read_noise_sigma=8.0 / 255.0),
    "severe":   LowLightParams(gamma=2.2, read_noise_sigma=13.0 / 255.0),
}

VALID_SEVERITIES = ("mild", "moderate", "severe")

# Pre-defined compound degradation recipes for reproducibility.
# Each recipe is a list of ``(degradation_name, severity)`` tuples.
COMPOUND_RECIPES: dict[str, list[tuple[str, str]]] = {
    "urban_haze_night": [
        ("fog", "moderate"),
        ("low_light", "mild"),
    ],
    "aerial_turbulence": [
        ("turbulence", "severe"),
        ("vibration_blur", "mild"),
    ],
    "surveillance_harsh": [
        ("low_light", "severe"),
        ("fog", "mild"),
        ("vibration_blur", "moderate"),
    ],
    "mobile_sensor": [
        ("vibration_blur", "moderate"),
        ("low_light", "moderate"),
    ],
    "extreme_weather": [
        ("fog", "severe"),
        ("turbulence", "moderate"),
        ("low_light", "mild"),
    ],
}


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _validate_image(image: np.ndarray) -> None:
    """Raise ``ValueError`` if *image* is not a valid uint8 array.

    Parameters
    ----------
    image : np.ndarray
        Input image to validate.

    Raises
    ------
    ValueError
        If *image* is not 2-D or 3-D, or not ``uint8``.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected np.ndarray, got {type(image).__name__}")
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got dtype={image.dtype}")
    if image.ndim not in (2, 3):
        raise ValueError(
            f"Expected 2-D or 3-D image, got ndim={image.ndim}"
        )


def _validate_severity(severity: str) -> None:
    """Raise ``ValueError`` if *severity* is not a recognised tier.

    Parameters
    ----------
    severity : str
        Must be one of ``'mild'``, ``'moderate'``, ``'severe'``.
    """
    if severity not in VALID_SEVERITIES:
        raise ValueError(
            f"severity must be one of {VALID_SEVERITIES}, got '{severity}'"
        )


def _to_float(image: np.ndarray) -> np.ndarray:
    """Convert a ``uint8`` image to ``float64`` in ``[0, 1]``."""
    return image.astype(np.float64) / 255.0


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Clip and convert a float image to ``uint8``."""
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Core degradation engine
# ---------------------------------------------------------------------------

class DegradationEngine:
    """Synthetic degradation engine for multi-spectral imagery.

    Implements four physically-motivated degradation models and a
    compound-degradation pipeline.  All public methods accept and return
    ``uint8`` NumPy arrays.

    Parameters
    ----------
    seed : int, optional
        Random seed for reproducibility (default ``42``).

    Examples
    --------
    >>> import numpy as np
    >>> from pipeline.degradations import DegradationEngine
    >>> engine = DegradationEngine(seed=0)
    >>> img = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
    >>> foggy = engine.apply_fog(img, severity='moderate')
    >>> foggy.dtype
    dtype('uint8')
    """

    def __init__(self, seed: int = 42) -> None:
        self._seed = seed
        self._rng = np.random.RandomState(seed)
        logger.info("DegradationEngine initialised with seed=%d", seed)

    # ------------------------------------------------------------------
    # Public property
    # ------------------------------------------------------------------

    @property
    def seed(self) -> int:
        """Return the random seed used by this engine."""
        return self._seed

    def reset_rng(self, seed: Optional[int] = None) -> None:
        """Re-seed the internal random number generator.

        Parameters
        ----------
        seed : int, optional
            New seed.  If ``None``, re-uses the original seed.
        """
        if seed is not None:
            self._seed = seed
        self._rng = np.random.RandomState(self._seed)
        logger.debug("RNG reset with seed=%d", self._seed)

    # ==================================================================
    #  1. Fog / Haze  —  Koschmieder atmospheric scattering
    # ==================================================================

    def _generate_depth_map(
        self,
        height: int,
        width: int,
    ) -> np.ndarray:
        """Create a synthetic depth map with a randomised focal point.

        The depth map is built from the Euclidean distance to a
        randomly-placed centre point, normalised to ``[0, 1]`` and
        perturbed with Gaussian spatial variation to avoid perfect
        radial symmetry.

        Parameters
        ----------
        height, width : int
            Spatial dimensions of the output map.

        Returns
        -------
        np.ndarray
            Depth map of shape ``(height, width)`` with values in
            ``[0, 1]``, dtype ``float64``.
        """
        # Random centre point for the depth focal point
        cy = self._rng.uniform(0.2, 0.8) * height
        cx = self._rng.uniform(0.2, 0.8) * width

        yy, xx = np.meshgrid(
            np.arange(height, dtype=np.float64),
            np.arange(width, dtype=np.float64),
            indexing="ij",
        )
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        max_dist = np.sqrt(height ** 2 + width ** 2) / 2.0
        depth = dist / (max_dist + 1e-8)

        # Add Gaussian spatial variation for realism
        noise = self._rng.randn(height, width) * 0.1
        noise = ndimage.gaussian_filter(noise, sigma=min(height, width) / 8.0)
        depth = np.clip(depth + noise, 0.0, 1.0)

        return depth

    def apply_fog(
        self,
        image: np.ndarray,
        severity: str = "moderate",
        is_thermal: bool = False,
    ) -> np.ndarray:
        """Apply Koschmieder atmospheric scattering (fog/haze).

        Implements the model::

            I(x) = J(x) · t(x)  +  A · (1 − t(x))

        where ``t(x) = exp(−β · d(x))`` is the transmission map,
        ``d(x)`` is a synthetic depth map, ``β`` is the scattering
        coefficient, and ``A`` is the global atmospheric light.

        Parameters
        ----------
        image : np.ndarray
            Input ``uint8`` image (H×W or H×W×C).
        severity : str
            One of ``'mild'``, ``'moderate'``, ``'severe'``.
        is_thermal : bool
            If ``True``, reduce ``β`` by 50 % because thermal IR
            radiation penetrates fog more effectively than visible
            light.

        Returns
        -------
        np.ndarray
            Degraded ``uint8`` image with fog/haze overlay.
        """
        _validate_image(image)
        _validate_severity(severity)

        params = FOG_PRESETS[severity]
        beta = self._rng.uniform(*params.beta_range)
        airlight = params.airlight

        if is_thermal:
            beta *= 0.5
            logger.debug(
                "Thermal mode: β reduced to %.3f for fog severity=%s",
                beta, severity,
            )

        h, w = image.shape[:2]
        depth = self._generate_depth_map(h, w)

        # Transmission map
        transmission = np.exp(-beta * depth)  # shape (H, W)

        img_f = _to_float(image)

        if img_f.ndim == 3:
            transmission = transmission[:, :, np.newaxis]

        foggy = img_f * transmission + airlight * (1.0 - transmission)

        logger.info(
            "Applied fog: severity=%s, beta=%.3f, A=%.2f, thermal=%s",
            severity, beta, airlight, is_thermal,
        )
        return _to_uint8(foggy)

    # ==================================================================
    #  2. Atmospheric Turbulence  —  Multi-scale displacement fields
    # ==================================================================

    def _generate_displacement_field(
        self,
        height: int,
        width: int,
        amplitude: float,
        n_scales: int = 3,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build spatially-correlated random displacement fields.

        Three scale layers with increasing spatial correlation
        (Gaussian-filtered random noise at growing filter sizes) are
        summed to produce the final displacement.

        Parameters
        ----------
        height, width : int
            Image dimensions.
        amplitude : float
            Peak displacement in pixels.
        n_scales : int
            Number of spatial-correlation scales (default ``3``).

        Returns
        -------
        flow_y, flow_x : np.ndarray
            Displacement fields of shape ``(H, W)``, dtype ``float64``.
        """
        flow_y = np.zeros((height, width), dtype=np.float64)
        flow_x = np.zeros((height, width), dtype=np.float64)

        for scale_idx in range(n_scales):
            # Increasing correlation length across scales
            sigma_spatial = min(height, width) * (0.02 * (2 ** scale_idx))
            scale_amplitude = amplitude / (2 ** scale_idx)

            noise_y = self._rng.randn(height, width)
            noise_x = self._rng.randn(height, width)

            # Spatially correlate via Gaussian filtering
            smooth_y = ndimage.gaussian_filter(noise_y, sigma=sigma_spatial)
            smooth_x = ndimage.gaussian_filter(noise_x, sigma=sigma_spatial)

            # Normalise to [-1, 1] then scale
            max_abs_y = np.abs(smooth_y).max() + 1e-8
            max_abs_x = np.abs(smooth_x).max() + 1e-8

            flow_y += (smooth_y / max_abs_y) * scale_amplitude
            flow_x += (smooth_x / max_abs_x) * scale_amplitude

        return flow_y, flow_x

    def apply_turbulence(
        self,
        image: np.ndarray,
        severity: str = "moderate",
    ) -> np.ndarray:
        """Apply atmospheric turbulence via multi-scale displacement.

        Generates spatially-correlated random displacement fields at
        three spatial scales and warps the image using
        ``scipy.ndimage.map_coordinates``.  A final Gaussian blur
        emulates the seeing-limited PSF broadening that accompanies
        atmospheric tilt.

        Parameters
        ----------
        image : np.ndarray
            Input ``uint8`` image (H×W or H×W×C).
        severity : str
            One of ``'mild'``, ``'moderate'``, ``'severe'``.

        Returns
        -------
        np.ndarray
            Warped ``uint8`` image.
        """
        _validate_image(image)
        _validate_severity(severity)

        params = TURBULENCE_PRESETS[severity]
        h, w = image.shape[:2]

        flow_y, flow_x = self._generate_displacement_field(
            h, w, params.amplitude,
        )

        # Build coordinate grids for remapping
        yy, xx = np.meshgrid(
            np.arange(h, dtype=np.float64),
            np.arange(w, dtype=np.float64),
            indexing="ij",
        )
        map_y = yy + flow_y
        map_x = xx + flow_x

        img_f = _to_float(image)

        if img_f.ndim == 2:
            warped = ndimage.map_coordinates(
                img_f, [map_y, map_x], order=1, mode="reflect",
            )
        else:
            channels = []
            for c in range(img_f.shape[2]):
                ch = ndimage.map_coordinates(
                    img_f[:, :, c], [map_y, map_x],
                    order=1, mode="reflect",
                )
                channels.append(ch)
            warped = np.stack(channels, axis=-1)

        # Atmospheric blur (seeing-limited PSF broadening)
        if params.blur_sigma > 0:
            if warped.ndim == 2:
                warped = ndimage.gaussian_filter(warped, sigma=params.blur_sigma)
            else:
                for c in range(warped.shape[2]):
                    warped[:, :, c] = ndimage.gaussian_filter(
                        warped[:, :, c], sigma=params.blur_sigma,
                    )

        logger.info(
            "Applied turbulence: severity=%s, amplitude=%.1f px, "
            "blur_sigma=%.2f",
            severity, params.amplitude, params.blur_sigma,
        )
        return _to_uint8(warped)

    # ==================================================================
    #  3. Vibration / Motion Blur  —  Random trajectory kernels
    # ==================================================================

    def _generate_trajectory_kernel(
        self,
        kernel_size: int,
        n_steps: int,
        damping: float = 0.8,
    ) -> np.ndarray:
        """Create a motion-blur kernel via a damped random walk.

        The trajectory is drawn as a momentum-based random walk where
        each step blends the previous velocity with fresh Gaussian
        noise.  The resulting path is rasterised onto a discrete kernel
        grid and normalised to sum to 1.

        Parameters
        ----------
        kernel_size : int
            Side length of the square kernel (should be odd).
        n_steps : int
            Number of random-walk iterations.
        damping : float
            Momentum damping factor in ``(0, 1]``.  Higher values
            produce smoother, more persistent trajectories.

        Returns
        -------
        np.ndarray
            Normalised blur kernel of shape ``(kernel_size, kernel_size)``
            with dtype ``float64``.
        """
        # Ensure odd kernel size
        if kernel_size % 2 == 0:
            kernel_size += 1

        half = kernel_size // 2
        centre = np.array([half, half], dtype=np.float64)

        # Random walk with momentum
        pos = centre.copy()
        velocity = np.zeros(2, dtype=np.float64)
        trajectory = [pos.copy()]

        for _ in range(n_steps):
            acceleration = self._rng.randn(2) * 0.5
            velocity = damping * velocity + (1.0 - damping) * acceleration
            pos = pos + velocity
            # Soft-clamp to kernel bounds
            pos = np.clip(pos, 0, kernel_size - 1)
            trajectory.append(pos.copy())

        trajectory = np.array(trajectory)  # (n_steps+1, 2)

        # Rasterise trajectory onto kernel grid using anti-aliased lines
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float64)
        for i in range(len(trajectory) - 1):
            y0, x0 = trajectory[i]
            y1, x1 = trajectory[i + 1]
            # Bresenham-style: sample along the segment
            n_samples = max(int(np.hypot(y1 - y0, x1 - x0) * 3), 2)
            ts = np.linspace(0, 1, n_samples)
            ys = np.clip((y0 + ts * (y1 - y0)).astype(int), 0, kernel_size - 1)
            xs = np.clip((x0 + ts * (x1 - x0)).astype(int), 0, kernel_size - 1)
            for y, x in zip(ys, xs):
                kernel[y, x] += 1.0

        # Normalise
        total = kernel.sum()
        if total > 0:
            kernel /= total
        else:
            # Fallback: delta kernel
            kernel[half, half] = 1.0

        return kernel

    @staticmethod
    def _generate_linear_kernel(
        kernel_size: int,
        angle_deg: float,
    ) -> np.ndarray:
        """Create a simple linear motion-blur kernel (fallback).

        Parameters
        ----------
        kernel_size : int
            Side length of the square kernel (should be odd).
        angle_deg : float
            Direction of motion in degrees (0 = horizontal →).

        Returns
        -------
        np.ndarray
            Normalised linear blur kernel of shape
            ``(kernel_size, kernel_size)``.
        """
        if kernel_size % 2 == 0:
            kernel_size += 1

        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float64)
        half = kernel_size // 2
        angle_rad = np.deg2rad(angle_deg)

        for i in range(kernel_size):
            offset = i - half
            y = int(round(half + offset * np.sin(angle_rad)))
            x = int(round(half + offset * np.cos(angle_rad)))
            if 0 <= y < kernel_size and 0 <= x < kernel_size:
                kernel[y, x] = 1.0

        total = kernel.sum()
        if total > 0:
            kernel /= total
        else:
            kernel[half, half] = 1.0

        return kernel

    def apply_vibration_blur(
        self,
        image: np.ndarray,
        severity: str = "moderate",
        use_linear: bool = False,
    ) -> np.ndarray:
        """Apply vibration / motion blur with a random-trajectory kernel.

        A random-walk trajectory with momentum (damping = 0.8) is
        rasterised into a convolution kernel and applied via
        ``cv2.filter2D``.  When ``use_linear=True``, a simpler linear
        motion kernel at a random angle is used instead.

        Parameters
        ----------
        image : np.ndarray
            Input ``uint8`` image (H×W or H×W×C).
        severity : str
            One of ``'mild'``, ``'moderate'``, ``'severe'``.
        use_linear : bool
            If ``True``, use a straight-line kernel at a random angle
            instead of the random-walk trajectory.

        Returns
        -------
        np.ndarray
            Motion-blurred ``uint8`` image.
        """
        _validate_image(image)
        _validate_severity(severity)

        params = VIBRATION_BLUR_PRESETS[severity]

        if use_linear:
            angle = self._rng.uniform(0, 360)
            kernel = self._generate_linear_kernel(params.kernel_size, angle)
            kernel_desc = f"linear angle={angle:.1f}°"
        else:
            kernel = self._generate_trajectory_kernel(
                params.kernel_size, params.n_steps, damping=0.8,
            )
            kernel_desc = (
                f"trajectory {params.kernel_size}px, "
                f"{params.n_steps} steps"
            )

        # Apply convolution via OpenCV (fastest for 2-D filtering)
        blurred = cv2.filter2D(image, -1, kernel.astype(np.float64))

        logger.info(
            "Applied vibration blur: severity=%s, kernel=%s",
            severity, kernel_desc,
        )
        return blurred.astype(np.uint8)

    # ==================================================================
    #  4. Low-Light + Sensor Noise  —  Poisson-Gaussian model
    # ==================================================================

    def apply_low_light(
        self,
        image: np.ndarray,
        severity: str = "moderate",
        is_thermal: bool = False,
    ) -> np.ndarray:
        """Simulate low-light imaging with Poisson-Gaussian sensor noise.

        The pipeline has three stages:

        1. **Gamma darkening** — reduce overall brightness via a power
           curve ``I' = I^γ``.
        2. **Poisson shot noise** — models photon-counting statistics at
           low flux.
        3. **Gaussian read noise** — additive zero-mean Gaussian noise
           from the sensor read-out electronics.

        For thermal-IR imagery the darkening is reduced (``γ *= 0.7``)
        because thermal sensors measure emittance rather than reflected
        light, so darkening is less physically meaningful.

        Parameters
        ----------
        image : np.ndarray
            Input ``uint8`` image (H×W or H×W×C).
        severity : str
            One of ``'mild'``, ``'moderate'``, ``'severe'``.
        is_thermal : bool
            If ``True``, reduce gamma darkening by a factor of 0.7
            and skip colour-cast adjustments.

        Returns
        -------
        np.ndarray
            Noisy, darkened ``uint8`` image.
        """
        _validate_image(image)
        _validate_severity(severity)

        params = LOW_LIGHT_PRESETS[severity]
        gamma = params.gamma
        read_sigma = params.read_noise_sigma

        if is_thermal:
            gamma *= 0.7
            logger.debug(
                "Thermal mode: gamma reduced to %.2f for low-light "
                "severity=%s",
                gamma, severity,
            )

        img_f = _to_float(image)

        # --- Step 1: Gamma darkening ---
        darkened = np.power(img_f + 1e-8, gamma)
        darkened = np.clip(darkened, 0.0, 1.0)

        # --- Step 2: Poisson shot noise ---
        # Scale to pseudo-photon counts; lower peak ⇒ noisier.
        peak_photons = 50.0  # effective photon budget after darkening
        photon_img = darkened * peak_photons
        # Poisson draw — use our seeded RNG via the inverse-transform
        # trick to maintain reproducibility (np.random.poisson is not
        # available on RandomState with per-pixel lambdas, but we can
        # use it element-wise via the global state seeding workaround).
        noisy_photons = self._rng.poisson(
            lam=np.clip(photon_img, 0, None),
        ).astype(np.float64)
        shot_noisy = noisy_photons / peak_photons
        shot_noisy = np.clip(shot_noisy, 0.0, 1.0)

        # --- Step 3: Gaussian read noise ---
        read_noise = self._rng.randn(*shot_noisy.shape) * read_sigma
        noisy = shot_noisy + read_noise
        noisy = np.clip(noisy, 0.0, 1.0)

        logger.info(
            "Applied low-light: severity=%s, gamma=%.2f, "
            "read_sigma=%.4f, thermal=%s",
            severity, gamma, read_sigma, is_thermal,
        )
        return _to_uint8(noisy)

    # ==================================================================
    #  4b. Rain Streaks Simulation
    # ==================================================================

    def apply_rain(
        self,
        image: np.ndarray,
        severity: str = "moderate",
    ) -> np.ndarray:
        """Apply synthetic rain streaks.

        Parameters
        ----------
        image : np.ndarray
            Input ``uint8`` image.
        severity : str
            One of ``'mild'``, ``'moderate'``, ``'severe'``.

        Returns
        -------
        np.ndarray
            Rain-degraded ``uint8`` image.
        """
        _validate_image(image)
        _validate_severity(severity)

        h, w = image.shape[:2]

        if severity == "mild":
            length, density, alpha = 15, 0.005, 0.12
        elif severity == "moderate":
            length, density, alpha = 25, 0.01, 0.22
        else:  # severe
            length, density, alpha = 40, 0.02, 0.35

        # Random angle around 73 to 83 degrees
        angle = self._rng.uniform(73.0, 83.0)

        # Create a single channel noise mask
        noise = np.zeros((h, w), dtype=np.uint8)
        num_drops = int(h * w * density)
        ys = self._rng.randint(0, h, num_drops)
        xs = self._rng.randint(0, w, num_drops)
        noise[ys, xs] = 255

        # Create linear kernel for rain streaks
        kernel = self._generate_linear_kernel(length, angle)

        # Filter the noise to get streaks
        rain_mask = cv2.filter2D(noise, -1, kernel)

        # Apply Gaussian blur to soften the streaks
        rain_mask = cv2.GaussianBlur(rain_mask, (3, 3), 0.5)

        # Expand channels if image is 3-channel
        if image.ndim == 3:
            rain_mask_3ch = cv2.merge([rain_mask, rain_mask, rain_mask])
        else:
            rain_mask_3ch = rain_mask

        # Blend using screen mode
        rain_factor = (rain_mask_3ch.astype(np.float64) / 255.0) * alpha
        img_f = _to_float(image)
        blended = img_f + (1.0 - img_f) * rain_factor

        logger.info(
            "Applied rain: severity=%s, length=%d, angle=%.1f°, density=%.3f, alpha=%.2f",
            severity, length, angle, density, alpha
        )
        return _to_uint8(blended)

    # ==================================================================
    #  4c. HUD Overlays & Noise Injection
    # ==================================================================

    def apply_overlay(
        self,
        image: np.ndarray,
        severity: str = "moderate",
    ) -> np.ndarray:
        """Apply HUD camera overlays and sensor noise injection.

        Parameters
        ----------
        image : np.ndarray
            Input ``uint8`` image.
        severity : str
            One of ``'mild'``, ``'moderate'``, ``'severe'``.

        Returns
        -------
        np.ndarray
            Overlay-degraded ``uint8`` image.
        """
        _validate_image(image)
        _validate_severity(severity)

        h, w = image.shape[:2]
        result = image.copy()

        # 1. Overlay HUD display lines (like a military optronic mast camera grid)
        if severity == "mild":
            opacity = 0.5
            thickness = 1
            noise_type = "speckle"
            noise_intensity = 0.02
        elif severity == "moderate":
            opacity = 0.75
            thickness = 1
            noise_type = "salt_pepper"
            noise_intensity = 0.05
        else:  # severe
            opacity = 0.9
            thickness = 2
            noise_type = "both"
            noise_intensity = 0.10

        # Create overlay canvas
        hud = np.zeros_like(result)
        color = (255, 255, 255)  # White HUD elements

        # Draw central crosshair
        cy, cx = h // 2, w // 2
        cv2.line(hud, (cx - 20, cy), (cx - 5, cy), color, thickness)
        cv2.line(hud, (cx + 5, cy), (cx + 20, cy), color, thickness)
        cv2.line(hud, (cx, cy - 20), (cx, cy - 5), color, thickness)
        cv2.line(hud, (cx, cy + 5), (cx, cy + 20), color, thickness)
        cv2.circle(hud, (cx, cy), 2, color, -1)  # center dot

        # Draw corner brackets
        margin = 30
        size = 15
        # Top-Left
        cv2.line(hud, (margin, margin), (margin + size, margin), color, thickness)
        cv2.line(hud, (margin, margin), (margin, margin + size), color, thickness)
        # Top-Right
        cv2.line(hud, (w - margin, margin), (w - margin - size, margin), color, thickness)
        cv2.line(hud, (w - margin, margin), (w - margin, margin + size), color, thickness)
        # Bottom-Left
        cv2.line(hud, (margin, h - margin), (margin + size, h - margin), color, thickness)
        cv2.line(hud, (margin, h - margin), (margin, h - margin - size), color, thickness)
        # Bottom-Right
        cv2.line(hud, (w - margin, h - margin), (w - margin - size, h - margin), color, thickness)
        cv2.line(hud, (w - margin, h - margin), (w - margin, h - margin - size), color, thickness)

        # Draw HUD text (Azimuth, Elevation, Mode, timestamp)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4
        cv2.putText(hud, "AZ: 184.22", (margin + 5, margin + 40), font, font_scale, color, 1)
        cv2.putText(hud, "EL: -1.04", (margin + 5, margin + 60), font, font_scale, color, 1)
        cv2.putText(hud, "SYS: OK", (margin + 5, margin + 80), font, font_scale, color, 1)

        # Draw frame border
        cv2.rectangle(hud, (margin, margin), (w - margin, h - margin), color, thickness=1)

        # Alpha-blend HUD onto image
        mask = (hud > 0)
        result[mask] = cv2.addWeighted(result, 1.0 - opacity, hud, opacity, 0)[mask]

        # 2. Inject Noise
        img_f = _to_float(result)
        if noise_type in ("speckle", "both"):
            noise = self._rng.randn(*img_f.shape) * noise_intensity
            img_f = img_f + img_f * noise
            img_f = np.clip(img_f, 0.0, 1.0)

        if noise_type in ("salt_pepper", "both"):
            noise_matrix = self._rng.uniform(0.0, 1.0, img_f.shape[:2])
            salt_mask = (noise_matrix < (noise_intensity / 2.0))
            pepper_mask = ((noise_matrix >= (noise_intensity / 2.0)) & (noise_matrix < noise_intensity))

            if img_f.ndim == 3:
                for c in range(3):
                    img_f[salt_mask, c] = 1.0
                    img_f[pepper_mask, c] = 0.0
            else:
                img_f[salt_mask] = 1.0
                img_f[pepper_mask] = 0.0

        logger.info(
            "Applied HUD overlays and noise injection: severity=%s, opacity=%.2f, noise=%s (intensity=%.2f)",
            severity, opacity, noise_type, noise_intensity
        )
        return _to_uint8(img_f)

    # ==================================================================
    #  5. Compound Degradations
    # ==================================================================

    _DEGRADATION_DISPATCH = {
        "fog": "apply_fog",
        "turbulence": "apply_turbulence",
        "vibration_blur": "apply_vibration_blur",
        "low_light": "apply_low_light",
        "rain": "apply_rain",
        "overlay": "apply_overlay",
    }

    # Degradations that accept the ``is_thermal`` keyword
    _THERMAL_AWARE = {"fog", "low_light"}

    def apply_compound(
        self,
        image: np.ndarray,
        degradation_list: Optional[list[tuple[str, str]]] = None,
        is_thermal: bool = False,
    ) -> tuple[np.ndarray, str]:
        """Apply a sequence of degradations in order.

        Parameters
        ----------
        image : np.ndarray
            Input ``uint8`` image.
        degradation_list : list of (name, severity) tuples, optional
            Ordered list of degradations to apply.  Valid names are
            ``'fog'``, ``'turbulence'``, ``'vibration_blur'``,
            ``'low_light'``.  If ``None``, a random combination of
            2–3 degradations at random severities is generated.
        is_thermal : bool
            Forwarded to thermal-aware degradations (fog, low_light).

        Returns
        -------
        degraded : np.ndarray
            Compound-degraded ``uint8`` image.
        description : str
            Human-readable description of the applied pipeline, e.g.
            ``"fog(moderate) -> low_light(mild)"``.
        """
        _validate_image(image)

        if degradation_list is None:
            # Random combination of 2-3 degradations
            n_deg = self._rng.randint(2, 4)  # 2 or 3
            names = list(self._DEGRADATION_DISPATCH.keys())
            chosen = self._rng.choice(names, size=n_deg, replace=False)
            severities = self._rng.choice(
                list(VALID_SEVERITIES), size=n_deg,
            )
            degradation_list = list(zip(chosen.tolist(), severities.tolist()))

        result = image.copy()
        parts: list[str] = []

        for deg_name, sev in degradation_list:
            if deg_name not in self._DEGRADATION_DISPATCH:
                raise ValueError(
                    f"Unknown degradation '{deg_name}'. "
                    f"Valid: {list(self._DEGRADATION_DISPATCH.keys())}"
                )
            _validate_severity(sev)

            method = getattr(self, self._DEGRADATION_DISPATCH[deg_name])
            kwargs: dict = {"severity": sev}
            if deg_name in self._THERMAL_AWARE:
                kwargs["is_thermal"] = is_thermal

            result = method(result, **kwargs)
            parts.append(f"{deg_name}({sev})")

        description = " -> ".join(parts)
        logger.info("Applied compound degradation: %s", description)
        return result, description

    # ==================================================================
    #  Convenience: apply all single degradations
    # ==================================================================

    def apply_all(
        self,
        image: np.ndarray,
        is_thermal: bool = False,
    ) -> dict[str, np.ndarray]:
        """Apply every single degradation at every severity level.

        Parameters
        ----------
        image : np.ndarray
            Input ``uint8`` image.
        is_thermal : bool
            Forwarded to thermal-aware degradations.

        Returns
        -------
        dict[str, np.ndarray]
            Mapping from descriptor strings (e.g. ``'fog_mild'``,
            ``'turbulence_severe'``) to degraded ``uint8`` images.
        """
        _validate_image(image)
        results: dict[str, np.ndarray] = {}

        for deg_name, method_name in self._DEGRADATION_DISPATCH.items():
            method = getattr(self, method_name)
            for sev in VALID_SEVERITIES:
                # Reset RNG per variant so each is reproducible
                # independently of iteration order
                self.reset_rng()

                kwargs: dict = {"severity": sev}
                if deg_name in self._THERMAL_AWARE:
                    kwargs["is_thermal"] = is_thermal

                key = f"{deg_name}_{sev}"
                results[key] = method(image, **kwargs)
                logger.debug("Generated variant: %s", key)

        return results


# ---------------------------------------------------------------------------
# Standalone demo
# ---------------------------------------------------------------------------

def _demo() -> None:
    """Run a demo that generates all degradation variants.

    Loads a test image (or creates a synthetic gradient if none is
    found), applies every degradation at every severity, plus sample
    compound degradations, and saves results into an output directory.
    """
    import argparse
    from pathlib import Path

    try:
        from tqdm import tqdm
    except ImportError:
        # Graceful fallback if tqdm is unavailable
        def tqdm(iterable, **kwargs):  # type: ignore[override]
            return iterable

    parser = argparse.ArgumentParser(
        description="Degradation Engine Demo — generate all variants",
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=None,
        help="Path to an input test image (default: synthetic gradient).",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="degradation_demo_output",
        help="Directory to save output images.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    args = parser.parse_args()

    # Configure logging for demo
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
    )

    # Load or synthesise input image
    if args.input is not None:
        img_path = Path(args.input)
        if not img_path.exists():
            logger.error("Input image not found: %s", img_path)
            sys.exit(1)
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            logger.error("Failed to read image: %s", img_path)
            sys.exit(1)
        logger.info("Loaded input image: %s  (%s)", img_path, image.shape)
    else:
        # Synthetic 512×512 gradient test image
        logger.info("No input image provided — generating synthetic gradient")
        h, w = 512, 512
        yy, xx = np.mgrid[0:h, 0:w]
        r = ((xx / w) * 255).astype(np.uint8)
        g = ((yy / h) * 255).astype(np.uint8)
        b = (((xx + yy) / (w + h)) * 255).astype(np.uint8)
        image = np.stack([b, g, r], axis=-1)  # BGR for OpenCV

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save original
    cv2.imwrite(str(out_dir / "original.png"), image)

    engine = DegradationEngine(seed=args.seed)

    # --- Single degradations at all severities ---
    logger.info("Generating single-degradation variants …")
    all_variants = engine.apply_all(image, is_thermal=False)

    for key in tqdm(sorted(all_variants), desc="Saving singles"):
        out_path = out_dir / f"{key}.png"
        cv2.imwrite(str(out_path), all_variants[key])
        logger.debug("Saved %s", out_path)

    # --- Compound degradations from recipes ---
    logger.info("Generating compound-degradation variants …")
    for recipe_name, recipe in tqdm(
        COMPOUND_RECIPES.items(), desc="Saving compounds"
    ):
        engine.reset_rng()
        degraded, desc = engine.apply_compound(
            image, degradation_list=recipe, is_thermal=False,
        )
        out_path = out_dir / f"compound_{recipe_name}.png"
        cv2.imwrite(str(out_path), degraded)
        logger.info("Compound '%s': %s → %s", recipe_name, desc, out_path)

    # --- Random compound degradation ---
    engine.reset_rng()
    degraded, desc = engine.apply_compound(image, degradation_list=None)
    out_path = out_dir / "compound_random.png"
    cv2.imwrite(str(out_path), degraded)
    logger.info("Random compound: %s → %s", desc, out_path)

    logger.info(
        "Demo complete — %d images saved to %s",
        len(list(out_dir.glob("*.png"))),
        out_dir.resolve(),
    )


if __name__ == "__main__":
    _demo()
