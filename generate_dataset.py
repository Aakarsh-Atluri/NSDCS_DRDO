#!/usr/bin/env python
"""
generate_dataset.py
A single, self-contained Python script to extract unique frames from multi-spectral videos,
apply target enhancements and synthetic degradations, and build aligned 256x256 training patch pairs.
"""

import os
import random
import logging
import cv2
import numpy as np
from pathlib import Path
from scipy.ndimage import map_coordinates, gaussian_filter
from skimage.metrics import structural_similarity as ssim_fn

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-7s | %(message)s')
logger = logging.getLogger("generate_dataset")

# ==============================================================================
# 1. Pipeline Configuration Settings
# ==============================================================================
CONFIG = {
    "paths": {
        "source_data": "c:/Workspace/NSDCS/Sample data",
        "extracted": "c:/Workspace/github_temp/extracted",
        "preprocessed": "c:/Workspace/github_temp/preprocessed",
        "dataset_output": "c:/Workspace/NSDCS/dataset", # output to dataset folder
    },
    "frame_extraction": {
        "frame_interval": 5,
        "ssim_threshold": 0.95,
    },
    "preprocessing": {
        "target_resolution": (704, 576),
        "clahe_clip": 2.0,
        "denoise_strength": 10,
        "sharpen_sigma": 1.0,
        "sharpen_strength": 0.8,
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
# 2. Stage 1: Frame Extraction Engine
# ==============================================================================
def extract_unique_frames():
    src_dir = Path(CONFIG["paths"]["source_data"])
    out_dir = Path(CONFIG["paths"]["extracted"])
    interval = CONFIG["frame_extraction"]["frame_interval"]
    ssim_thresh = CONFIG["frame_extraction"]["ssim_threshold"]

    if not src_dir.exists():
        logger.error(f"Source directory does not exist: {src_dir}")
        return

    logger.info("--- Stage 1: Extracting Unique Frames ---")
    for category in ["CCD", "TI", "detection"]:
        cat_src = src_dir / category
        if not cat_src.exists():
            continue
        
        cat_out = out_dir / category
        cat_out.mkdir(parents=True, exist_ok=True)
        
        video_files = [p for p in cat_src.iterdir() if p.suffix.lower() in ['.asf', '.webm', '.mp4', '.avi']]
        frame_idx = 0

        for video_path in video_files:
            cap = cv2.VideoCapture(str(video_path))
            prev_gray = None
            raw_idx = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                if raw_idx % interval == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    is_unique = True
                    
                    if prev_gray is not None:
                        # Compute similarity
                        score = ssim_fn(prev_gray, gray)
                        if score > ssim_thresh:
                            is_unique = False
                    
                    if is_unique:
                        out_path = cat_out / f"{video_path.stem}_f{frame_idx:06d}.png"
                        cv2.imwrite(str(out_path), frame)
                        prev_gray = gray
                        frame_idx += 1
                        
                raw_idx += 1
            cap.release()
            logger.info(f"Video {video_path.name}: Saved {frame_idx} unique frames.")

# ==============================================================================
# 3. Stage 2: Preprocessing & Target Sharpening
# ==============================================================================
def preprocess_and_sharpen():
    input_dir = Path(CONFIG["paths"]["extracted"])
    output_dir = Path(CONFIG["paths"]["preprocessed"])
    target_size = CONFIG["preprocessing"]["target_resolution"]
    clahe_clip = CONFIG["preprocessing"]["clahe_clip"]
    denoise_val = CONFIG["preprocessing"]["denoise_strength"]
    sharp_sigma = CONFIG["preprocessing"]["sharpen_sigma"]
    sharp_strength = CONFIG["preprocessing"]["sharpen_strength"]

    logger.info("--- Stage 2: Preprocessing & Detail Sharpening ---")
    for category in ["CCD", "TI", "detection"]:
        cat_in = input_dir / category
        if not cat_in.exists():
            continue
        
        cat_out = output_dir / category
        cat_out.mkdir(parents=True, exist_ok=True)
        
        frame_paths = [p for p in cat_in.iterdir() if p.suffix.lower() == '.png']
        
        for p in frame_paths:
            img = cv2.imread(str(p))
            
            # Resize
            interp = cv2.INTER_LANCZOS4 if category == "detection" else cv2.INTER_AREA
            resized = cv2.resize(img, target_size, interpolation=interp)
            
            # CLAHE
            if category == "TI":
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
                enhanced = clahe.apply(gray)
                enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
            else:
                lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
                l_enhanced = clahe.apply(l)
                enhanced_bgr = cv2.cvtColor(cv2.merge([l_enhanced, a, b]), cv2.COLOR_LAB2BGR)
                
            # Bilateral Denoise
            denoised = cv2.bilateralFilter(enhanced_bgr, d=5, sigmaColor=denoise_val, sigmaSpace=denoise_val)
            
            # Unsharp Sharpen
            blurred = cv2.GaussianBlur(denoised, (0, 0), sharp_sigma)
            sharpened = cv2.addWeighted(denoised, 1.0 + sharp_strength, blurred, -sharp_strength, 0)
            sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
            
            # Save refined target
            cv2.imwrite(str(cat_out / p.name), sharpened)

# ==============================================================================
# 4. Stage 3: Degradation Models
# ==============================================================================
class DegradationEngine:
    def __init__(self, seed=42):
        self.rng = random.Random(seed)
        np.random.seed(seed)

    def apply_fog(self, img, severity="moderate", thermal=False):
        # Physical Koschmieder model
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
        img_norm = img.float() / 255.0
        foggy = img_norm * t + A * (1.0 - t)
        return (np.clip(foggy * 255.0, 0, 255)).byte()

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
            
        img_norm = img.float() / 255.0
        darkened = torch.pow(img_norm, gamma)
        
        # Poisson noise
        poisson_gains = {"mild": 30.0, "moderate": 10.0, "severe": 5.0}
        gain = poisson_gains[severity]
        noisy = torch.poisson(darkened * gain) / gain
        
        # Gaussian noise
        sigmas = {"mild": 0.03, "moderate": 0.08, "severe": 0.18}
        noise = torch.randn_like(noisy) * sigmas[severity]
        res = torch.clamp(noisy + noise, 0.0, 1.0)
        return (res * 255.0).byte()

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
            angle = np.random.uniform(75, 85) # vertical streaks
            dx = int(length * np.cos(np.radians(angle)))
            dy = int(length * np.sin(np.radians(angle)))
            
            cv2.line(rain_mask, (x, y), (np.clip(x + dx, 0, w - 1), np.clip(y + dy, 0, h - 1)), 1.0, 1)
            
        rain_mask = cv2.GaussianBlur(rain_mask, (3, 3), 0)
        rain_mask = np.repeat(rain_mask[:, :, np.newaxis], 3, axis=2)
        
        img_norm = img.float() / 255.0
        rainy = img_norm * (1.0 - alpha * rain_mask) + alpha * rain_mask
        return (np.clip(rainy * 255.0, 0, 255)).byte()

    def apply_overlay(self, img, severity="moderate"):
        h, w = img.shape[:2]
        opacity = 0.5 if severity == "mild" else (0.75 if severity == "moderate" else 0.9)
        
        # Draw HUD overlays
        hud = np.zeros_like(img.numpy())
        color = (0, 255, 0) # Green reticles
        cv2.drawMarker(hud, (w//2, h//2), color, cv2.MARKER_CROSS, 40, 2)
        cv2.circle(hud, (w//2, h//2), 60, color, 1)
        cv2.putText(hud, "SYS LOCK: TRK", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        
        mask = (hud > 0).astype(np.float32)
        img_norm = img.float() / 255.0
        hud_norm = torch.from_numpy(hud).float() / 255.0
        img_hud = img_norm * (1.0 - opacity * mask) + opacity * hud_norm * mask
        
        # Add sensor speckle noise
        speckle = torch.randn(h, w, 3) * (0.02 if severity == "mild" else (0.05 if severity == "moderate" else 0.10))
        res = torch.clamp(img_hud + img_hud * speckle, 0.0, 1.0)
        return (res * 255.0).byte()

# Helper to wrap numpy arrays as Torch Tensors for calculations inside degradations
class TensorWrapper:
    def __init__(self, arr):
        self.arr = arr.astype(np.float32)
    def float(self): return self
    def byte(self): return self.arr.astype(np.uint8)
    def numpy(self): return self.arr
    def __mul__(self, other):
        if isinstance(other, TensorWrapper): return TensorWrapper(self.arr * other.arr)
        return TensorWrapper(self.arr * other)
    def __rmul__(self, other): return self.__mul__(other)
    def __add__(self, other):
        if isinstance(other, TensorWrapper): return TensorWrapper(self.arr + other.arr)
        return TensorWrapper(self.arr + other)
    def __radd__(self, other): return self.__add__(other)
    def __sub__(self, other):
        if isinstance(other, TensorWrapper): return TensorWrapper(self.arr - other.arr)
        return TensorWrapper(self.arr - other)

torch = TensorWrapper
torch.pow = lambda x, g: TensorWrapper(np.power(x.arr, g))
torch.poisson = lambda x: TensorWrapper(np.random.poisson(x.arr))
torch.randn_like = lambda x: TensorWrapper(np.random.randn(*x.arr.shape))
torch.randn = lambda h, w, c: TensorWrapper(np.random.randn(h, w, c))
torch.clamp = lambda x, mi, ma: TensorWrapper(np.clip(x.arr, mi, ma))
torch.from_numpy = lambda x: TensorWrapper(x)

# ==============================================================================
# 5. Stage 4: Dataset Assembly & Split
# ==============================================================================
def assemble_dataset():
    input_dir = Path(CONFIG["paths"]["preprocessed"])
    out_dir = Path(CONFIG["paths"]["dataset_output"])
    patch_size = CONFIG["dataset"]["patch_size"]
    patches_per_frame = CONFIG["dataset"]["patches_per_frame"]
    
    logger.info("--- Stage 3: Applying Degradations & Assembling Splits ---")
    deg_engine = DegradationEngine(seed=CONFIG["dataset"]["seed"])
    
    # Collect clean files
    all_files = []
    for category in ["CCD", "TI", "detection"]:
        cat_dir = input_dir / category
        if not cat_dir.exists():
            continue
        frames = [p for p in cat_dir.iterdir() if p.suffix.lower() == '.png']
        all_files.extend([(p, category) for p in frames])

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
        
        logger.info(f"Assembling {split_name} split ({len(file_list)} frames)...")
        
        for idx, (frame_path, category) in enumerate(file_list):
            clean_img = cv2.imread(str(frame_path))
            h, w = clean_img.shape[:2]
            
            # Select random degradation & severity
            deg = random.choice(degradations_list)
            sev = random.choice(severities)
            thermal = (category == "TI")
            
            # Apply degradation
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

# ==============================================================================
# 6. Main Orchestrator Run
# ==============================================================================
def main():
    logger.info("==============================================================")
    logger.info("SYNTHETIC DATASET GENERATION PIPELINE (SINGLE-FILE RUNNER)")
    logger.info("==============================================================")
    
    # Execute stages
    extract_unique_frames()
    preprocess_and_sharpen()
    assemble_dataset()
    
    logger.info("==============================================================")
    logger.info("DATASET GENERATION PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("==============================================================")

if __name__ == "__main__":
    main()
