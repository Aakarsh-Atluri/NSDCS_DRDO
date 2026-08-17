"""
Dataset Builder — Stage 4
=========================
Assembles the final Restormer-compatible dataset from preprocessed clean frames
and synthetic degradations. Handles pairing, patching, augmentation, and
train/val/test splitting.

Output Structure:
    dataset/
    ├── train/
    │   ├── input/      (degraded patches)
    │   └── target/     (clean patches)
    ├── val/
    │   ├── input/
    │   └── target/
    └── test/
        ├── input/
        └── target/
"""

import os
import csv
import json
import logging
import hashlib
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

# Attempt to import degradations module
try:
    from degradations import DegradationEngine
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from degradations import DegradationEngine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Patch extraction
# ---------------------------------------------------------------------------

def extract_patches(
    image: np.ndarray,
    patch_size: int = 256,
    num_patches: int = 4,
    overlap: float = 0.0,
    rng: Optional[np.random.RandomState] = None,
) -> list[tuple[np.ndarray, int, int]]:
    """
    Extract random patches from an image.

    Args:
        image: Input image (H, W, C) or (H, W).
        patch_size: Size of square patches.
        num_patches: Number of patches to extract.
        overlap: Fraction of overlap allowed between patches (0.0–1.0).
        rng: NumPy random state for reproducibility.

    Returns:
        List of (patch, top, left) tuples.
    """
    if rng is None:
        rng = np.random.RandomState()

    h, w = image.shape[:2]

    # If image is smaller than patch size, resize up
    if h < patch_size or w < patch_size:
        scale = max(patch_size / h, patch_size / w) * 1.05
        new_h, new_w = int(h * scale), int(w * scale)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        h, w = image.shape[:2]

    patches = []
    max_top = h - patch_size
    max_left = w - patch_size

    used_positions = []
    min_dist = patch_size * (1.0 - overlap)

    attempts = 0
    max_attempts = num_patches * 50

    while len(patches) < num_patches and attempts < max_attempts:
        top = rng.randint(0, max_top + 1)
        left = rng.randint(0, max_left + 1)

        # Check overlap with existing patches
        valid = True
        for prev_top, prev_left in used_positions:
            if (abs(top - prev_top) < min_dist and
                    abs(left - prev_left) < min_dist):
                valid = False
                break

        if valid or overlap > 0.5:
            patch = image[top:top + patch_size, left:left + patch_size].copy()
            patches.append((patch, top, left))
            used_positions.append((top, left))

        attempts += 1

    # If we couldn't get enough non-overlapping, fill with random
    while len(patches) < num_patches:
        top = rng.randint(0, max_top + 1)
        left = rng.randint(0, max_left + 1)
        patch = image[top:top + patch_size, left:left + patch_size].copy()
        patches.append((patch, top, left))

    return patches


# ---------------------------------------------------------------------------
# Paired augmentation
# ---------------------------------------------------------------------------

def augment_pair(
    clean_patch: np.ndarray,
    degraded_patch: np.ndarray,
    rng: Optional[np.random.RandomState] = None,
    enable_flip: bool = True,
    enable_rotation: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply synchronized geometric augmentations to a clean/degraded pair.

    Augmentations: horizontal flip, vertical flip, 90° rotations.
    Both images receive identical transforms to preserve pixel correspondence.

    Args:
        clean_patch: Clean ground-truth patch.
        degraded_patch: Degraded input patch.
        rng: Random state for reproducibility.
        enable_flip: Enable random flips.
        enable_rotation: Enable random 90° rotations.

    Returns:
        (augmented_clean, augmented_degraded) tuple.
    """
    if rng is None:
        rng = np.random.RandomState()

    c, d = clean_patch.copy(), degraded_patch.copy()

    if enable_flip:
        # Horizontal flip
        if rng.random() > 0.5:
            c = np.fliplr(c).copy()
            d = np.fliplr(d).copy()
        # Vertical flip
        if rng.random() > 0.5:
            c = np.flipud(c).copy()
            d = np.flipud(d).copy()

    if enable_rotation:
        k = rng.randint(0, 4)
        if k > 0:
            c = np.rot90(c, k).copy()
            d = np.rot90(d, k).copy()

    return c, d


# ---------------------------------------------------------------------------
# Train / Val / Test splitting
# ---------------------------------------------------------------------------

def create_splits(
    frame_files: list[str],
    train_ratio: float = 0.85,
    val_ratio: float = 0.10,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, list[str]]:
    """
    Split frame files into train/val/test sets, stratified by source video.

    Args:
        frame_files: List of frame file paths.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for testing.
        seed: Random seed.

    Returns:
        Dict with keys 'train', 'val', 'test', each mapping to a list of paths.
    """
    rng = np.random.RandomState(seed)

    # Group by source category (parent directory name)
    groups: dict[str, list[str]] = {}
    for f in frame_files:
        parent = Path(f).parent.name
        groups.setdefault(parent, []).append(f)

    splits = {"train": [], "val": [], "test": []}

    for category, files in groups.items():
        files_shuffled = files.copy()
        rng.shuffle(files_shuffled)

        n = len(files_shuffled)
        n_val = max(1, int(n * val_ratio))
        n_test = max(1, int(n * test_ratio))
        n_train = n - n_val - n_test

        if n_train < 1:
            n_train = max(1, n - 2)
            n_val = max(1, (n - n_train) // 2)
            n_test = n - n_train - n_val

        splits["train"].extend(files_shuffled[:n_train])
        splits["val"].extend(files_shuffled[n_train:n_train + n_val])
        splits["test"].extend(files_shuffled[n_train + n_val:])

    logger.info(
        f"Split: train={len(splits['train'])}, "
        f"val={len(splits['val'])}, test={len(splits['test'])}"
    )
    return splits


# ---------------------------------------------------------------------------
# Main dataset builder
# ---------------------------------------------------------------------------

def build_dataset(
    preprocessed_dir: str,
    output_dir: str,
    patch_size: int = 256,
    patches_per_frame: int = 4,
    train_ratio: float = 0.85,
    val_ratio: float = 0.10,
    test_ratio: float = 0.05,
    seed: int = 42,
    enable_augmentation: bool = True,
    enable_compound: bool = True,
    num_compound: int = 3,
) -> dict:
    """
    Build the full Restormer-compatible dataset.

    Pipeline:
        1. Collect all preprocessed clean frames
        2. Split into train/val/test
        3. For each clean frame:
           a. Extract patches
           b. Apply all degradation variants (4 types × 3 severities + compound)
           c. Apply geometric augmentation (synchronized)
           d. Save paired (input, target) patches

    Args:
        preprocessed_dir: Path to preprocessed clean frames.
        output_dir: Path for final dataset output.
        patch_size: Size of training patches.
        patches_per_frame: Number of patches per frame.
        train_ratio: Training split ratio.
        val_ratio: Validation split ratio.
        test_ratio: Testing split ratio.
        seed: Random seed.
        enable_augmentation: Enable geometric augmentations.
        enable_compound: Enable compound degradations.
        num_compound: Number of compound variants per frame.

    Returns:
        Dict with dataset statistics.
    """
    logger.info("=" * 60)
    logger.info("STAGE 4: Dataset Assembly")
    logger.info("=" * 60)

    rng = np.random.RandomState(seed)
    engine = DegradationEngine(seed=seed)

    # Collect all clean frames
    frame_files = []
    for category in ["CCD", "TI", "detection"]:
        cat_dir = os.path.join(preprocessed_dir, category)
        if not os.path.isdir(cat_dir):
            logger.warning(f"Category directory not found: {cat_dir}")
            continue
        for fname in sorted(os.listdir(cat_dir)):
            if fname.lower().endswith((".png", ".jpg", ".bmp", ".tif")):
                frame_files.append(os.path.join(cat_dir, fname))

    if not frame_files:
        raise FileNotFoundError(
            f"No preprocessed frames found in {preprocessed_dir}"
        )

    logger.info(f"Found {len(frame_files)} preprocessed clean frames")

    # Split
    splits = create_splits(
        frame_files, train_ratio, val_ratio, test_ratio, seed
    )

    # Create output directories
    for split_name in ["train", "val", "test"]:
        os.makedirs(os.path.join(output_dir, split_name, "input"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split_name, "target"), exist_ok=True)

    # Define degradation variants
    degradation_types = ["fog", "turbulence", "vibration_blur", "low_light", "rain", "overlay"]
    severities = ["mild", "moderate", "severe"]

    # Statistics tracking
    stats = {
        "total_pairs": 0,
        "per_split": {"train": 0, "val": 0, "test": 0},
        "per_degradation": {},
        "per_spectral": {"CCD": 0, "TI": 0, "detection": 0},
    }

    # Manifest for metadata
    manifest_rows = []

    # Process each split
    for split_name, split_files in splits.items():
        logger.info(f"\n--- Processing {split_name} split ({len(split_files)} frames) ---")

        pair_counter = 0

        for frame_path in tqdm(split_files, desc=f"{split_name}"):
            # Load clean frame
            clean = cv2.imread(frame_path, cv2.IMREAD_COLOR)
            if clean is None:
                logger.warning(f"Failed to read: {frame_path}")
                continue

            # Determine spectral type
            rel_path = os.path.relpath(frame_path, preprocessed_dir)
            parts = Path(rel_path).parts
            spectral = parts[0] if parts else "unknown"
            is_thermal = spectral.upper() == "TI"
            frame_stem = Path(frame_path).stem

            # Extract patches from clean frame
            patches = extract_patches(
                clean, patch_size, patches_per_frame, rng=rng
            )

            for patch_idx, (clean_patch, top, left) in enumerate(patches):
                # Apply each degradation type × severity
                for deg_type in degradation_types:
                    for severity in severities:
                        # Apply degradation
                        try:
                            if deg_type == "fog":
                                degraded = engine.apply_fog(
                                    clean_patch, severity, is_thermal
                                )
                            elif deg_type == "turbulence":
                                degraded = engine.apply_turbulence(
                                    clean_patch, severity
                                )
                            elif deg_type == "vibration_blur":
                                degraded = engine.apply_vibration_blur(
                                    clean_patch, severity
                                )
                            elif deg_type == "low_light":
                                degraded = engine.apply_low_light(
                                    clean_patch, severity, is_thermal
                                )
                            elif deg_type == "rain":
                                degraded = engine.apply_rain(
                                    clean_patch, severity
                                )
                            elif deg_type == "overlay":
                                degraded = engine.apply_overlay(
                                    clean_patch, severity
                                )
                            else:
                                continue
                        except Exception as e:
                            logger.warning(
                                f"Degradation {deg_type}/{severity} failed "
                                f"on {frame_path}: {e}"
                            )
                            continue

                        # Apply augmentation (synchronized)
                        if enable_augmentation:
                            aug_clean, aug_degraded = augment_pair(
                                clean_patch, degraded, rng=rng
                            )
                        else:
                            aug_clean, aug_degraded = clean_patch, degraded

                        # Generate filename
                        fname = (
                            f"{spectral}_{deg_type}_{severity}_"
                            f"{frame_stem}_p{patch_idx}.png"
                        )

                        # Save pair
                        input_path = os.path.join(
                            output_dir, split_name, "input", fname
                        )
                        target_path = os.path.join(
                            output_dir, split_name, "target", fname
                        )

                        cv2.imwrite(
                            input_path, aug_degraded,
                            [cv2.IMWRITE_PNG_COMPRESSION, 3]
                        )
                        cv2.imwrite(
                            target_path, aug_clean,
                            [cv2.IMWRITE_PNG_COMPRESSION, 3]
                        )

                        pair_counter += 1

                        # Track stats
                        deg_key = f"{deg_type}_{severity}"
                        stats["per_degradation"][deg_key] = (
                            stats["per_degradation"].get(deg_key, 0) + 1
                        )
                        stats["per_spectral"][spectral] = (
                            stats["per_spectral"].get(spectral, 0) + 1
                        )

                        manifest_rows.append({
                            "filename": fname,
                            "split": split_name,
                            "spectral_band": spectral,
                            "degradation": deg_type,
                            "severity": severity,
                            "source_frame": frame_stem,
                            "patch_index": patch_idx,
                            "patch_top": top,
                            "patch_left": left,
                        })

                # Compound degradations
                if enable_compound:
                    for comp_idx in range(num_compound):
                        try:
                            degraded, desc = engine.apply_compound(
                                clean_patch, is_thermal=is_thermal
                            )
                        except Exception as e:
                            logger.warning(
                                f"Compound degradation failed: {e}"
                            )
                            continue

                        if enable_augmentation:
                            aug_clean, aug_degraded = augment_pair(
                                clean_patch, degraded, rng=rng
                            )
                        else:
                            aug_clean, aug_degraded = clean_patch, degraded

                        # Clean description for filename
                        desc_clean = desc.replace(" ", "").replace("+", "_")
                        fname = (
                            f"{spectral}_compound{comp_idx}_{desc_clean}_"
                            f"{frame_stem}_p{patch_idx}.png"
                        )
                        # Truncate if too long
                        if len(fname) > 200:
                            fname_hash = hashlib.md5(
                                fname.encode()
                            ).hexdigest()[:8]
                            fname = (
                                f"{spectral}_compound{comp_idx}_{fname_hash}_"
                                f"{frame_stem}_p{patch_idx}.png"
                            )

                        input_path = os.path.join(
                            output_dir, split_name, "input", fname
                        )
                        target_path = os.path.join(
                            output_dir, split_name, "target", fname
                        )

                        cv2.imwrite(
                            input_path, aug_degraded,
                            [cv2.IMWRITE_PNG_COMPRESSION, 3]
                        )
                        cv2.imwrite(
                            target_path, aug_clean,
                            [cv2.IMWRITE_PNG_COMPRESSION, 3]
                        )

                        pair_counter += 1

                        stats["per_degradation"]["compound"] = (
                            stats["per_degradation"].get("compound", 0) + 1
                        )
                        stats["per_spectral"][spectral] = (
                            stats["per_spectral"].get(spectral, 0) + 1
                        )

                        manifest_rows.append({
                            "filename": fname,
                            "split": split_name,
                            "spectral_band": spectral,
                            "degradation": "compound",
                            "severity": desc,
                            "source_frame": frame_stem,
                            "patch_index": patch_idx,
                            "patch_top": top,
                            "patch_left": left,
                        })

        stats["per_split"][split_name] = pair_counter
        stats["total_pairs"] += pair_counter
        logger.info(f"  {split_name}: {pair_counter} pairs generated")

    # Save manifest CSV
    manifest_path = os.path.join(output_dir, "file_manifest.csv")
    if manifest_rows:
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=manifest_rows[0].keys())
            writer.writeheader()
            writer.writerows(manifest_rows)
        logger.info(f"Manifest saved: {manifest_path}")

    # Save metadata JSON
    metadata_path = os.path.join(output_dir, "dataset_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "pipeline_version": "1.0.0",
                "patch_size": patch_size,
                "patches_per_frame": patches_per_frame,
                "total_clean_frames": len(frame_files),
                "degradation_types": degradation_types,
                "severities": severities,
                "compound_enabled": enable_compound,
                "num_compound": num_compound,
                "augmentation_enabled": enable_augmentation,
                "statistics": stats,
            },
            f,
            indent=2,
        )
    logger.info(f"Metadata saved: {metadata_path}")

    logger.info(f"\n{'='*60}")
    logger.info(f"DATASET BUILD COMPLETE")
    logger.info(f"Total pairs: {stats['total_pairs']}")
    logger.info(f"  Train: {stats['per_split']['train']}")
    logger.info(f"  Val:   {stats['per_split']['val']}")
    logger.info(f"  Test:  {stats['per_split']['test']}")
    logger.info(f"{'='*60}")

    return stats


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import yaml

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Stage 4: Build Restormer-compatible dataset"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to pipeline config YAML"
    )
    parser.add_argument(
        "--preprocessed-dir", type=str, default=None,
        help="Override preprocessed frames directory"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Override dataset output directory"
    )
    args = parser.parse_args()

    # Load config
    config_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), args.config
    )
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    ds_cfg = config.get("dataset", {})
    paths_cfg = config.get("paths", {})

    preprocessed_dir = (
        args.preprocessed_dir
        or paths_cfg.get("preprocessed", "preprocessed")
    )
    output_dir = (
        args.output_dir
        or paths_cfg.get("dataset_output", "dataset")
    )

    build_dataset(
        preprocessed_dir=preprocessed_dir,
        output_dir=output_dir,
        patch_size=ds_cfg.get("patch_size", 256),
        patches_per_frame=ds_cfg.get("patches_per_frame", 4),
        train_ratio=ds_cfg.get("split", {}).get("train_ratio", 0.85),
        val_ratio=ds_cfg.get("split", {}).get("val_ratio", 0.10),
        test_ratio=ds_cfg.get("split", {}).get("test_ratio", 0.05),
        seed=ds_cfg.get("split", {}).get("seed", 42),
        enable_augmentation=True,
        enable_compound=config.get("degradations", {})
            .get("compound", {}).get("enabled", True),
        num_compound=config.get("degradations", {})
            .get("compound", {}).get("num_combinations", 3),
    )
