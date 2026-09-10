"""
infer_video.py — Video Inference for EDSR onlyccd_Baseline Model

Reads a video file (or a folder of sequential frames), super-resolves each
frame through the EDSR baseline checkpoint, and writes the result as:
  - An MP4 video file  (default)
  - A folder of PNG frames  (--save_frames)

Optionally computes PSNR/SSIM metrics when a ground-truth video is provided.

Usage examples:
    # Basic inference
    python infer_video.py --input noisy.asf --output Results/sr.mp4

    # With PSNR/SSIM metrics (requires ground-truth video)
    python infer_video.py --input noisy.asf --ground_truth clean.asf --output Results/sr.mp4

    # Metrics + CSV export + side-by-side comparison
    python infer_video.py --input noisy.asf --ground_truth clean.asf --output Results/comparison.mp4 --side_by_side --metrics_csv Results/metrics.csv

    # From a folder of frames
    python infer_video.py --input path/to/frames_folder --output Results/sr.mp4

    # Save individual frames instead of a video
    python infer_video.py --input noisy.asf --output Results/sr_frames/ --save_frames
"""

import os
import sys
import glob
import csv
import argparse
import time
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim

# Allow imports from the project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.edsr import EDSR


# ─────────────────────────── helpers ───────────────────────────

def load_model(checkpoint_path: str, scale_factor: int, device: torch.device) -> EDSR:
    """Load the EDSR baseline model from a checkpoint."""
    # onlyccd_Baseline uses baseline config: 16 res-blocks, 64 features
    model = EDSR(n_resblocks=16, n_feats=64, scale=scale_factor, res_scale=1.0)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device).eval()

    params = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded: EDSR Baseline ({params / 1e6:.2f}M params)")
    print(f"  Checkpoint  : {checkpoint_path}")
    return model


def frame_to_tensor(frame_bgr: np.ndarray) -> torch.Tensor:
    """Convert a BGR uint8 frame to a float32 [1, 3, H, W] RGB tensor in [0, 1]."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(frame_rgb.astype(np.float32) / 255.0)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
    return tensor


def tensor_to_frame(tensor: torch.Tensor) -> np.ndarray:
    """Convert a [1, 3, H, W] float32 tensor back to a BGR uint8 frame."""
    img = tensor.squeeze(0).clamp(0, 1).cpu().numpy()
    img = (img.transpose(1, 2, 0) * 255.0).astype(np.uint8)  # [H, W, C] RGB
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def pad_to_multiple(tensor: torch.Tensor, multiple: int) -> tuple:
    """Pad H and W to the nearest multiple (needed for clean PixelShuffle)."""
    _, _, h, w = tensor.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h or pad_w:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
    return tensor, h, w


# ─────────────────── metric helpers ────────────────────────────

def compute_psnr(sr_bgr: np.ndarray, gt_bgr: np.ndarray) -> float:
    """Compute PSNR between two BGR uint8 frames."""
    return calc_psnr(gt_bgr, sr_bgr, data_range=255)


def compute_ssim(sr_bgr: np.ndarray, gt_bgr: np.ndarray) -> float:
    """Compute SSIM between two BGR uint8 frames."""
    return calc_ssim(gt_bgr, sr_bgr, data_range=255, channel_axis=2)


# ─────────────────────── frame iterators ───────────────────────

def frames_from_video(video_path: str):
    """Yield (frame_bgr, fps, idx, total) from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  Video source: {video_path}  ({total} frames @ {fps:.1f} FPS)")
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield frame, fps, idx, total
        idx += 1
    cap.release()


def frames_from_folder(folder_path: str, fps: float = 30.0):
    """Yield (frame_bgr, fps, idx, total) from a folder of images sorted by name."""
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder_path, ext)))
    files = sorted(files)
    if not files:
        raise IOError(f"No image files found in: {folder_path}")
    total = len(files)
    print(f"  Folder source: {folder_path}  ({total} frames)")
    for idx, fpath in enumerate(files):
        frame = cv2.imread(fpath, cv2.IMREAD_COLOR)
        if frame is not None:
            yield frame, fps, idx, total


def gt_frames_from_video(video_path: str):
    """Yield ground-truth frames one-by-one from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open ground-truth video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  GT source    : {video_path}  ({total} frames)")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield frame
    cap.release()


def gt_frames_from_folder(folder_path: str):
    """Yield ground-truth frames one-by-one from a folder of images."""
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder_path, ext)))
    files = sorted(files)
    if not files:
        raise IOError(f"No GT image files found in: {folder_path}")
    print(f"  GT source    : {folder_path}  ({len(files)} frames)")
    for fpath in files:
        frame = cv2.imread(fpath, cv2.IMREAD_COLOR)
        if frame is not None:
            yield frame


# ──────────────────────── main inference ────────────────────────

@torch.no_grad()
def infer_video(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("  EDSR Video Inference — onlyccd_Baseline")
    print(f"  Device       : {device}")
    print(f"  Scale factor : x{args.scale_factor}")
    if args.temporal_smooth > 0:
        print(f"  Temporal EMA : alpha={args.temporal_smooth} (flicker reduction)")
    if args.stabilize:
        print(f"  Stabilization: ON (camera shake reduction)")
    if args.ground_truth:
        print(f"  Metrics      : PSNR + SSIM (ground-truth provided)")
    print("=" * 60)

    # ── Load model ──
    model = load_model(args.checkpoint, args.scale_factor, device)

    # ── Determine input source ──
    if os.path.isdir(args.input):
        frame_iter = frames_from_folder(args.input, args.fps)
    else:
        frame_iter = frames_from_video(args.input)

    # ── Ground-truth source (optional) ──
    gt_iter = None
    if args.ground_truth:
        if os.path.isdir(args.ground_truth):
            gt_iter = gt_frames_from_folder(args.ground_truth)
        else:
            gt_iter = gt_frames_from_video(args.ground_truth)

    # ── Prepare output ──
    writer = None
    out_dir = None

    if args.save_frames:
        out_dir = args.output
        os.makedirs(out_dir, exist_ok=True)
        print(f"  Output frames : {out_dir}/")
    else:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # ── Temporal smoothing & stabilization state ──
    prev_sr_float = None       # For EMA temporal blending
    prev_gray = None           # For video stabilization

    # ── Metrics storage ──
    timings = []
    psnr_list = []
    ssim_list = []
    csv_rows = []  # (frame_idx, psnr, ssim, latency_ms)

    for frame_bgr, fps, idx, total in frame_iter:
        # ── Pre-process ──
        lr_tensor = frame_to_tensor(frame_bgr).to(device)

        # Optionally downscale first (simulates LR → SR pipeline)
        if args.downscale_first:
            lr_tensor = F.interpolate(
                lr_tensor,
                scale_factor=1.0 / args.scale_factor,
                mode="bilinear",
                align_corners=False,
            )

        # Pad to a safe multiple of the scale factor
        lr_padded, orig_h, orig_w = pad_to_multiple(lr_tensor, args.scale_factor)

        # ── Inference ──
        t0 = time.perf_counter()
        # EDSR expects [0, 255] input and outputs [0, 255]
        sr = model(lr_padded * 255.0) / 255.0
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        latency = t1 - t0
        timings.append(latency)

        # Crop back to expected output size
        out_h = orig_h * args.scale_factor
        out_w = orig_w * args.scale_factor
        sr = sr[:, :, :out_h, :out_w]

        sr_bgr = tensor_to_frame(sr)

        # ── Temporal smoothing (EMA) to reduce SR flicker ──
        if args.temporal_smooth > 0:
            alpha = args.temporal_smooth
            sr_float = sr_bgr.astype(np.float32)
            if prev_sr_float is not None and prev_sr_float.shape == sr_float.shape:
                # Exponential moving average: blend with previous frame
                sr_float = alpha * sr_float + (1.0 - alpha) * prev_sr_float
            prev_sr_float = sr_float.copy()
            sr_bgr = np.clip(sr_float, 0, 255).astype(np.uint8)

        # ── Video stabilization (reduce camera shake) ──
        if args.stabilize:
            curr_gray = cv2.cvtColor(sr_bgr, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None and prev_gray.shape == curr_gray.shape:
                # Estimate motion between frames
                prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200,
                                                   qualityLevel=0.01, minDistance=30)
                if prev_pts is not None and len(prev_pts) > 0:
                    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
                    valid = status.flatten() == 1
                    if valid.sum() >= 3:
                        prev_valid = prev_pts[valid]
                        curr_valid = curr_pts[valid]
                        # Compute rigid transform (translation + rotation)
                        mat, _ = cv2.estimateAffinePartial2D(curr_valid, prev_valid)
                        if mat is not None:
                            # Apply stabilization warp
                            h, w = sr_bgr.shape[:2]
                            sr_bgr = cv2.warpAffine(sr_bgr, mat, (w, h),
                                                     borderMode=cv2.BORDER_REFLECT)
            prev_gray = cv2.cvtColor(sr_bgr, cv2.COLOR_BGR2GRAY)

        # ── Compute PSNR / SSIM if ground-truth is available ──
        frame_psnr = None
        frame_ssim = None
        if gt_iter is not None:
            try:
                gt_frame = next(gt_iter)
                # Resize GT to match SR output if dimensions differ
                if gt_frame.shape[:2] != sr_bgr.shape[:2]:
                    gt_frame = cv2.resize(gt_frame, (sr_bgr.shape[1], sr_bgr.shape[0]),
                                          interpolation=cv2.INTER_CUBIC)
                frame_psnr = compute_psnr(sr_bgr, gt_frame)
                frame_ssim = compute_ssim(sr_bgr, gt_frame)
                psnr_list.append(frame_psnr)
                ssim_list.append(frame_ssim)
            except StopIteration:
                gt_iter = None  # GT ran out of frames

        csv_rows.append((idx, frame_psnr, frame_ssim, latency * 1000))

        # ── Side-by-side comparison ──
        if args.side_by_side:
            # Resize input to match SR output height for comparison
            input_resized = cv2.resize(frame_bgr, (sr_bgr.shape[1], sr_bgr.shape[0]),
                                       interpolation=cv2.INTER_CUBIC)
            # Add labels
            label_h = 30
            labeled_input = input_resized.copy()
            labeled_sr = sr_bgr.copy()
            cv2.putText(labeled_input, "Input", (10, label_h),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            metric_label = f"EDSR x{args.scale_factor}"
            if frame_psnr is not None:
                metric_label += f"  PSNR:{frame_psnr:.2f}  SSIM:{frame_ssim:.4f}"
            cv2.putText(labeled_sr, metric_label, (10, label_h),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            sr_bgr = np.hstack((labeled_input, labeled_sr))

        # ── Write output ──
        if args.save_frames:
            save_path = os.path.join(out_dir, f"frame_{idx:06d}.png")
            cv2.imwrite(save_path, sr_bgr)
        else:
            if writer is None:
                h_out, w_out = sr_bgr.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(args.output, fourcc, fps, (w_out, h_out))
                print(f"  Output video  : {args.output}  ({w_out}x{h_out} @ {fps:.1f} FPS)")
            writer.write(sr_bgr)

        # Progress
        if (idx + 1) % 50 == 0 or idx == 0:
            avg_ms = np.mean(timings[-50:]) * 1000
            progress_str = f"    [{idx + 1}/{total}]  {avg_ms:.1f} ms/frame"
            if frame_psnr is not None:
                progress_str += f"  |  PSNR: {frame_psnr:.2f} dB  SSIM: {frame_ssim:.4f}"
            print(progress_str)

    if writer is not None:
        writer.release()

    # ── Save per-frame metrics to CSV ──
    if args.metrics_csv and csv_rows:
        os.makedirs(os.path.dirname(args.metrics_csv) or ".", exist_ok=True)
        with open(args.metrics_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "psnr_db", "ssim", "latency_ms"])
            for row in csv_rows:
                w.writerow([
                    row[0],
                    f"{row[1]:.4f}" if row[1] is not None else "",
                    f"{row[2]:.6f}" if row[2] is not None else "",
                    f"{row[3]:.2f}",
                ])
        print(f"\n  Per-frame metrics saved to: {args.metrics_csv}")

    # ── Summary ──
    avg_latency = np.mean(timings) * 1000 if timings else 0
    print("\n" + "=" * 60)
    print("  INFERENCE COMPLETE")
    print(f"  Frames processed : {len(timings)}")
    print(f"  Avg latency      : {avg_latency:.1f} ms/frame")
    if avg_latency > 0:
        print(f"  Throughput       : {1000 / avg_latency:.1f} FPS")
    print(f"  Output           : {args.output}")

    if psnr_list:
        avg_psnr = np.mean(psnr_list)
        avg_ssim = np.mean(ssim_list)
        min_psnr = np.min(psnr_list)
        max_psnr = np.max(psnr_list)
        min_ssim = np.min(ssim_list)
        max_ssim = np.max(ssim_list)
        print(f"  {'─' * 40}")
        print(f"  QUALITY METRICS (vs Ground Truth)")
        print(f"  {'─' * 40}")
        print(f"  Avg PSNR         : {avg_psnr:.2f} dB")
        print(f"  Avg SSIM         : {avg_ssim:.4f}")
        print(f"  PSNR range       : [{min_psnr:.2f}, {max_psnr:.2f}] dB")
        print(f"  SSIM range       : [{min_ssim:.4f}, {max_ssim:.4f}]")
        print(f"  Frames evaluated : {len(psnr_list)}")
    else:
        print(f"  Metrics          : N/A (no --ground_truth provided)")

    print("=" * 60)


# ──────────────────────────── CLI ──────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Video inference using the EDSR onlyccd_Baseline model."
    )

    parser.add_argument(
        "--input", type=str, required=True,
        help="Path to input video file (.mp4, .avi, …) or a folder of frames."
    )
    parser.add_argument(
        "--output", type=str, default="Results/infer_output.mp4",
        help="Output path: a video file (default) or a folder if --save_frames is set."
    )
    parser.add_argument(
        "--checkpoint", type=str,
        default="checkpoints/onlyccd_Baseline/edsr_baseline_best.pth",
        help="Path to the onlyccd_Baseline checkpoint (.pth)."
    )
    parser.add_argument(
        "--ground_truth", type=str, default=None,
        help="Path to ground-truth (clean) video file or folder of frames for PSNR/SSIM."
    )
    parser.add_argument(
        "--metrics_csv", type=str, default=None,
        help="Path to save per-frame metrics (PSNR, SSIM, latency) as a CSV file."
    )
    parser.add_argument(
        "--scale_factor", type=int, default=2,
        help="Super-resolution scale factor (must match the trained model). Default: 2."
    )
    parser.add_argument(
        "--downscale_first", action="store_true",
        help="If set, downscale the input by 1/scale before SR (simulates LR→SR pipeline)."
    )
    parser.add_argument(
        "--side_by_side", action="store_true",
        help="Write a side-by-side [Input | SR Output] comparison video."
    )
    parser.add_argument(
        "--save_frames", action="store_true",
        help="Save output as individual PNG frames instead of a video."
    )
    parser.add_argument(
        "--temporal_smooth", type=float, default=0.0,
        help="Temporal EMA alpha (0.0=off, 0.7-0.85=recommended). "
             "Blends each SR frame with the previous to reduce flicker."
    )
    parser.add_argument(
        "--stabilize", action="store_true",
        help="Enable optical-flow based video stabilization to reduce camera shake."
    )
    parser.add_argument(
        "--fps", type=float, default=30.0,
        help="FPS when reading from a folder of frames (ignored for video files). Default: 30."
    )

    args = parser.parse_args()
    infer_video(args)
