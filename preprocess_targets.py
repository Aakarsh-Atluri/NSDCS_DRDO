#!/usr/bin/env python
"""
preprocess_targets.py
Extracts unique frames from multi-spectral videos and applies detail enhancement
(resizing, CLAHE, bilateral filtering, and unsharp masking) to generate target ground truths.
"""

import os
import logging
import cv2
import numpy as np
from pathlib import Path
from skimage.metrics import structural_similarity as ssim_fn

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-7s | %(message)s')
logger = logging.getLogger("preprocess_targets")

# ==============================================================================
# Configuration Settings
# ==============================================================================
CONFIG = {
    "paths": {
        "source_data": "c:/Workspace/NSDCS/Sample data",
        "extracted": "c:/Workspace/NSDCS/extracted_frames",
        "preprocessed_targets": "c:/Workspace/NSDCS/preprocessed_targets",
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
    }
}

# ==============================================================================
# Stage 1: Frame Extraction Engine
# ==============================================================================
def extract_unique_frames():
    src_dir = Path(CONFIG["paths"]["source_data"])
    out_dir = Path(CONFIG["paths"]["extracted"])
    interval = CONFIG["frame_extraction"]["frame_interval"]
    ssim_thresh = CONFIG["frame_extraction"]["ssim_threshold"]

    if not src_dir.exists():
        logger.error(f"Source directory does not exist: {src_dir}")
        return

    logger.info("--- Stage 1: Extracting Unique Frames from Video Sources ---")
    for category in ["CCD", "TI", "detection"]:
        cat_src = src_dir / category
        if not cat_src.exists():
            continue
        
        cat_out = out_dir / category
        cat_out.mkdir(parents=True, exist_ok=True)
        
        video_files = [p for p in cat_src.iterdir() if p.suffix.lower() in ['.asf', '.webm', '.mp4', '.avi']]
        total_extracted = 0

        for video_path in video_files:
            cap = cv2.VideoCapture(str(video_path))
            prev_gray = None
            raw_idx = 0
            video_extracted = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                if raw_idx % interval == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    is_unique = True
                    
                    if prev_gray is not None:
                        # Compute structural similarity
                        score = ssim_fn(prev_gray, gray)
                        if score > ssim_thresh:
                            is_unique = False
                    
                    if is_unique:
                        out_path = cat_out / f"{video_path.stem}_f{total_extracted:06d}.png"
                        cv2.imwrite(str(out_path), frame)
                        prev_gray = gray
                        total_extracted += 1
                        video_extracted += 1
                        
                raw_idx += 1
            cap.release()
            logger.info(f"Video {video_path.name}: Extracted {video_extracted} unique frames.")

# ==============================================================================
# Stage 2: Detail Restoration & Target Enhancements
# ==============================================================================
def preprocess_and_sharpen():
    input_dir = Path(CONFIG["paths"]["extracted"])
    output_dir = Path(CONFIG["paths"]["preprocessed_targets"])
    target_size = CONFIG["preprocessing"]["target_resolution"]
    clahe_clip = CONFIG["preprocessing"]["clahe_clip"]
    denoise_val = CONFIG["preprocessing"]["denoise_strength"]
    sharp_sigma = CONFIG["preprocessing"]["sharpen_sigma"]
    sharp_strength = CONFIG["preprocessing"]["sharpen_strength"]

    if not input_dir.exists():
        logger.error(f"Extracted frames directory does not exist: {input_dir}. Please run frame extraction first.")
        return

    logger.info("--- Stage 2: Preprocessing & Ground Truth Enhancement ---")
    for category in ["CCD", "TI", "detection"]:
        cat_in = input_dir / category
        if not cat_in.exists():
            continue
        
        cat_out = output_dir / category
        cat_out.mkdir(parents=True, exist_ok=True)
        
        frame_paths = [p for p in cat_in.iterdir() if p.suffix.lower() == '.png']
        logger.info(f"Processing {len(frame_paths)} frames for category: {category}")
        
        for p in frame_paths:
            img = cv2.imread(str(p))
            
            # 1. Resize
            interp = cv2.INTER_LANCZOS4 if category == "detection" else cv2.INTER_AREA
            resized = cv2.resize(img, target_size, interpolation=interp)
            
            # 2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
            if category == "TI":
                # Thermal IR is grayscale
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
                enhanced = clahe.apply(gray)
                enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
            else:
                # Color CCD uses LAB color space
                lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
                l_enhanced = clahe.apply(l)
                enhanced_bgr = cv2.cvtColor(cv2.merge([l_enhanced, a, b]), cv2.COLOR_LAB2BGR)
                
            # 3. Bilateral Denoise to preserve sharp edges while removing compression noise
            denoised = cv2.bilateralFilter(enhanced_bgr, d=5, sigmaColor=denoise_val, sigmaSpace=denoise_val)
            
            # 4. Unsharp Masking for Detail Sharpening
            blurred = cv2.GaussianBlur(denoised, (0, 0), sharp_sigma)
            sharpened = cv2.addWeighted(denoised, 1.0 + sharp_strength, blurred, -sharp_strength, 0)
            sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
            
            # Save enhanced target image
            cv2.imwrite(str(cat_out / p.name), sharpened)
        logger.info(f"Category {category} complete: Saved targets in {cat_out}")

# ==============================================================================
# Main Execution
# ==============================================================================
def main():
    logger.info("==============================================================")
    logger.info("STAGE 1 & 2: GROUND TRUTH TARGET PREPARATION STARTING")
    logger.info("==============================================================")
    
    extract_unique_frames()
    preprocess_and_sharpen()
    
    logger.info("==============================================================")
    logger.info("TARGET PREPARATION PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("==============================================================")

if __name__ == "__main__":
    main()
