#!/usr/bin/env python
"""
create_degraded_pairs.py
Applies synthetic degradations to preprocessed targets, crops matching 256x256 patch pairs,
applies augmentations, and splits them into train/val/test folders.
"""

import os
import random
import logging
import cv2
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-7s | %(message)s')
logger = logging.getLogger("create_degraded_pairs")

# ==============================================================================
# Configuration Settings
# ==============================================================================
CONFIG = {
    "paths": {
        "preprocessed_targets": "c:/Workspace/NSDCS/preprocessed_targets",
        "dataset_output": "c:/Workspace/NSDCS/dataset",
    },
    "dataset": {
        "patch_size": 256,
        "patches_per_frame": 4,
        "train_ratio": 0.70,
        "val_ratio": 0.20,
        "test_ratio": 0.10,
        "seed": 42
    }
}

# ==============================================================================
# Degradation Models (Self-Contained Numpy Engine)
# ==============================================================================
class DegradationEngine:
    def __init__(self, seed=42):
        self.rng = random.Random(seed)
        np.random.seed(seed)

    def apply_fog(self, img, severity="moderate", thermal=False):
        h, w = img.shape[:2]
        betas = {"mild": 0.8, "moderate": 1.5, "severe": 2.5}
        beta = betas[severity]
        if thermal:
            beta *= 0.5  # IR penetrability
            
        A = 0.85 if severity == "mild" else (0.90 if severity == "moderate" else 0.95)
        
        # Center depth mapping
        x = np.linspace(-1, 1, w)
        y = np.linspace(-1, 1, h)
        xx, yy = np.meshgrid(x, y)
        depth = np.sqrt(xx**2 + yy**2)
        depth = depth / np.max(depth)
        
        t = np.exp(-beta * depth)[:, :, np.newaxis]
        img_norm = img.astype(np.float32) / 255.0
        foggy = img_norm * t + A * (1.0 - t)
        return np.clip(foggy * 255.0, 0, 255).astype(np.uint8)

    def apply_turbulence(self, img, severity="moderate"):
        h, w = img.shape[:2]
        amplitudes = {"mild": 4.0, "moderate": 8.0, "severe": 15.0}
        amp = amplitudes[severity]
        
        # Create displacement field
        grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
        noise_x = gaussian_filter(np.random.randn(h, w), sigma=10.0) * amp
        noise_y = gaussian_filter(np.random.randn(h, w), sigma=10.0) * amp
        
        map_x = (grid_x + noise_x).astype(np.float32)
        map_y = (grid_y + noise_y).astype(np.float32)
        
        warped = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        blur_sigmas = {"mild": 0.6, "moderate": 1.2, "severe": 2.5}
        return cv2.GaussianBlur(warped, (0, 0), blur_sigmas[severity])

    def apply_vibration_blur(self, img, severity="moderate"):
        sizes = {"mild": 11, "moderate": 21, "severe": 31}
        k_size = sizes[severity]
        
        # Continuous PSF trajectory kernel
        kernel = np.zeros((k_size, k_size))
        cy, cx = k_size // 2, k_size // 2
        kernel[cy, cx] = 1.0
        
        # Random walk
        curr_y, curr_x = cy, cx
        steps = k_size * 5
        for _ in range(steps):
            curr_y += np.random.choice([-1, 0, 1])
            curr_x += np.random.choice([-1, 0, 1])
            curr_y = np.clip(curr_y, 0, k_size-1)
            curr_x = np.clip(curr_x, 0, k_size-1)
            kernel[curr_y, curr_x] += 1.0
            
        kernel /= kernel.sum()
        return cv2.filter2D(img, -1, kernel)

    def apply_low_light(self, img, severity="moderate", thermal=False):
        gammas = {"mild": 2.0, "moderate": 3.2, "severe": 4.5}
        gamma = gammas[severity]
        if thermal:
            gamma *= 0.7
            
        img_norm = img.astype(np.float32) / 255.0
        darkened = np.power(img_norm, gamma)
        
        # Poisson noise
        poisson_gains = {"mild": 30.0, "moderate": 10.0, "severe": 5.0}
        gain = poisson_gains[severity]
        noisy = np.random.poisson(darkened * gain) / gain
        
        # Gaussian noise
        sigmas = {"mild": 0.03, "moderate": 0.08, "severe": 0.18}
        noise = np.random.randn(*noisy.shape) * sigmas[severity]
        res = np.clip(noisy + noise, 0.0, 1.0)
        return (res * 255.0).astype(np.uint8)

    def apply_rain(self, img, severity="moderate"):
        h, w = img.shape[:2]
        lengths = {"mild": 15, "moderate": 25, "severe": 40}
        length = lengths[severity]
        density = 0.005 if severity == "mild" else (0.01 if severity == "moderate" else 0.02)
        alpha = 0.12 if severity == "mild" else (0.22 if severity == "moderate" else 0.35)
        
        # Generate rain layer
        rain_mask = np.zeros((h, w), dtype=np.float32)
        num_drops = int(h * w * density)
        
        for _ in range(num_drops):
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            angle = np.random.uniform(75, 85)
            dx = int(length * np.cos(np.radians(angle)))
            dy = int(length * np.sin(np.radians(angle)))
            
            cv2.line(rain_mask, (x, y), (np.clip(x + dx, 0, w - 1), np.clip(y + dy, 0, h - 1)), 1.0, 1)
            
        rain_mask = cv2.GaussianBlur(rain_mask, (3, 3), 0)
        rain_mask = np.repeat(rain_mask[:, :, np.newaxis], 3, axis=2)
        
        img_norm = img.astype(np.float32) / 255.0
        rainy = img_norm * (1.0 - alpha * rain_mask) + alpha * rain_mask
        return np.clip(rainy * 255.0, 0, 255).astype(np.uint8)

    def apply_overlay(self, img, severity="moderate"):
        h, w = img.shape[:2]
        opacity = 0.5 if severity == "mild" else (0.75 if severity == "moderate" else 0.9)
        
        hud = np.zeros_like(img)
        color = (0, 255, 0) # Green reticles
        cv2.drawMarker(hud, (w//2, h//2), color, cv2.MARKER_CROSS, 40, 2)
        cv2.circle(hud, (w//2, h//2), 60, color, 1)
        cv2.putText(hud, "SYS LOCK: TRK", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        
        mask = (hud > 0).astype(np.float32)
        img_norm = img.astype(np.float32) / 255.0
        hud_norm = hud.astype(np.float32) / 255.0
        img_hud = img_norm * (1.0 - opacity * mask) + opacity * hud_norm * mask
        
        # Add sensor speckle noise
        speckle = np.random.randn(h, w, 3) * (0.02 if severity == "mild" else (0.05 if severity == "moderate" else 0.10))
        res = np.clip(img_hud + img_hud * speckle, 0.0, 1.0)
        return (res * 255.0).astype(np.uint8)


# ==============================================================================
# Dataset Assembly & Splitting
# ==============================================================================
def assemble_dataset():
    input_dir = Path(CONFIG["paths"]["preprocessed_targets"])
    out_dir = Path(CONFIG["paths"]["dataset_output"])
    patch_size = CONFIG["dataset"]["patch_size"]
    patches_per_frame = CONFIG["dataset"]["patches_per_frame"]
    
    if not input_dir.exists():
        logger.error(f"Preprocessed targets directory does not exist: {input_dir}. Please run preprocessor first.")
        return
        
    logger.info("--- Stage 3 & 4: Applying Degradations & Assembling Splits ---")
    deg_engine = DegradationEngine(seed=CONFIG["dataset"]["seed"])
    
    # Collect clean target files
    all_files = []
    for category in ["CCD", "TI", "detection"]:
        cat_dir = input_dir / category
        if not cat_dir.exists():
            continue
        frames = [p for p in cat_dir.iterdir() if p.suffix.lower() == '.png']
        all_files.extend([(p, category) for p in frames])

    if not all_files:
        logger.error("No target frames found. Please run preprocess_targets.py first.")
        return

    # Random split
    random.seed(CONFIG["dataset"]["seed"])
    random.shuffle(all_files)
    
    num_total = len(all_files)
    n_train = int(num_total * CONFIG["dataset"]["train_ratio"])
    n_val = int(num_total * CONFIG["dataset"]["val_ratio"])
    
    splits = {
        "train": all_files[:n_train],
        "val": all_files[n_train:n_train+n_val],
        "test": all_files[n_train+n_val:]
    }
    
    degradations_list = ["fog", "turbulence", "vibration", "low", "rain", "overlay"]
    severities = ["mild", "moderate", "severe"]

    for split_name, file_list in splits.items():
        inp_dir = out_dir / split_name / "input"
        tar_dir = out_dir / split_name / "target"
        inp_dir.mkdir(parents=True, exist_ok=True)
        tar_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Assembling {split_name} split ({len(file_list)} target frames)...")
        
        for idx, (frame_path, category) in enumerate(file_list):
            clean_img = cv2.imread(str(frame_path))
            h, w = clean_img.shape[:2]
            
            # Select random degradation type & severity
            deg = random.choice(degradations_list)
            sev = random.choice(severities)
            thermal = (category == "TI")
            
            # Apply degradation to create the input image
            if deg == "fog":
                degraded = deg_engine.apply_fog(clean_img, sev, thermal)
            elif deg == "turbulence":
                degraded = deg_engine.apply_turbulence(clean_img, sev)
            elif deg == "vibration":
                degraded = deg_engine.apply_vibration_blur(clean_img, sev)
            elif deg == "low":
                degraded = deg_engine.apply_low_light(clean_img, sev, thermal)
            elif deg == "rain":
                degraded = deg_engine.apply_rain(clean_img, sev)
            else:
                degraded = deg_engine.apply_overlay(clean_img, sev)
                
            # Random cropping of patches
            for p_idx in range(patches_per_frame):
                py = random.randint(0, h - patch_size)
                px = random.randint(0, w - patch_size)
                
                crop_clean = clean_img[py:py+patch_size, px:px+patch_size]
                crop_deg = degraded[py:py+patch_size, px:px+patch_size]
                
                # Symmetrical augmentations
                if random.random() > 0.5:
                    crop_clean = cv2.flip(crop_clean, 1)
                    crop_deg = cv2.flip(crop_deg, 1)
                if random.random() > 0.5:
                    crop_clean = cv2.flip(crop_clean, 0)
                    crop_deg = cv2.flip(crop_deg, 0)
                if random.random() > 0.5:
                    crop_clean = cv2.rotate(crop_clean, cv2.ROTATE_90_CLOCKWISE)
                    crop_deg = cv2.rotate(crop_deg, cv2.ROTATE_90_CLOCKWISE)
                    
                # Save crop pairs
                out_name = f"{category}_{deg}_{sev}_f{idx:05d}_p{p_idx}.png"
                cv2.imwrite(str(inp_dir / out_name), crop_deg)
                cv2.imwrite(str(tar_dir / out_name), crop_clean)

        logger.info(f"Split {split_name} complete: Output saved in {out_dir / split_name}")

# ==============================================================================
# Main Execution
# ==============================================================================
def main():
    logger.info("==============================================================")
    logger.info("STAGE 3 & 4: DEGRADATION & ALIGNED PAIR ASSEMBLY STARTING")
    logger.info("==============================================================")
    
    assemble_dataset()
    
    logger.info("==============================================================")
    logger.info("DEGRADED PAIR CREATION COMPLETED SUCCESSFULLY!")
    logger.info("==============================================================")

if __name__ == "__main__":
    main()
