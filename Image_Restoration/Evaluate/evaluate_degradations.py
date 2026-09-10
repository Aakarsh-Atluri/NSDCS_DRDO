"""
evaluate_degradations.py — Evaluate the EDSR Model on Synthetically Degraded Images

Usage:
    python evaluate_degradations.py \
        --data_dir ../data/subsampled_pairs/ccd \
        --checkpoint checkpoints/edsr_model/edsr_baseline_best.pth \
        --scale_factor 2 \
        --num_samples 5 \
        --save_results
"""

import os
import argparse
import torch
import torch.nn.functional as F
import cv2
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.edsr import EDSR
from data.pair_dataset import PairDataset

def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"============================================================")
    print(f"Evaluating EDSR on SYNTHETIC DEGRADATIONS on {device}")
    print(f"============================================================")

    # 1. Dataset - IMPORTANT: force_degradations=True
    test_dataset = PairDataset(
        data_dir=args.data_dir,
        is_train=False,
        exclude_videos=[],
        force_degradations=True
    )
    
    # Filter dataset to only include the test_video
    if args.test_video:
        test_dataset.pairs = [p for p in test_dataset.pairs if args.test_video in p[0]]
        test_dataset.sequences = [s for s in test_dataset.sequences if args.test_video in s[0]]
        
    test_data = test_dataset
    
    if args.num_samples and args.num_samples > 0:
        test_data = torch.utils.data.Subset(test_dataset, range(min(args.num_samples, len(test_dataset))))
        
    print(f"Test images: {len(test_data)} from video {args.test_video}")

    # 2. Model
    if args.model_type.lower() == "full":
        n_resblocks = 32
        n_feats = 256
        res_scale = 0.1
        print("Model Type: FULL (40.7M Params)")
    else:
        n_resblocks = 16
        n_feats = 64
        res_scale = 1.0
        print("Model Type: BASELINE (1.37M Params)")

    model = EDSR(n_resblocks=n_resblocks, n_feats=n_feats, scale=args.scale_factor, res_scale=res_scale).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    print(f"Loaded weights from {args.checkpoint}")
    
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    timings = []

    total_psnr = 0.0
    total_ssim = 0.0

    print("\nStarting Evaluation...")
    with torch.no_grad():
        for idx, item in enumerate(tqdm(test_data, desc="Evaluating")):
            noisy_curr = item['noisy_curr'].unsqueeze(0).to(device)
            clean_curr = item['clean_curr'].unsqueeze(0).to(device)
            
            # If dataset already handles multi-res (clean is larger than noisy), don't interpolate
            if noisy_curr.shape[-1] == clean_curr.shape[-1] and args.scale_factor > 1:
                noisy_curr_lr = F.interpolate(noisy_curr, scale_factor=(1.0 / args.scale_factor), mode='bilinear', align_corners=False)
            else:
                noisy_curr_lr = noisy_curr

            starter.record()
            
            # Upscale and clean (EDSR expects [0, 255])
            out = model(noisy_curr_lr * 255.0) / 255.0
            
            ender.record()
            torch.cuda.synchronize()
            timings.append(starter.elapsed_time(ender))
            
            out = torch.clamp(out, 0, 1)
            
            out_np = out.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            clean_np = clean_curr.squeeze(0).cpu().numpy().transpose(1, 2, 0)

            out_np = (out_np * 255).astype(np.uint8)
            clean_np = (clean_np * 255).astype(np.uint8)

            p = psnr(clean_np, out_np, data_range=255)
            s = ssim(clean_np, out_np, multichannel=True, data_range=255, channel_axis=2)

            total_psnr += p
            total_ssim += s

            if args.save_results:
                os.makedirs(args.results_dir, exist_ok=True)
                
                # Prepare Noisy Input (resize if it was a smaller multi-res image)
                noisy_np = noisy_curr.squeeze(0).cpu().numpy().transpose(1, 2, 0)
                noisy_np = (noisy_np * 255).astype(np.uint8)
                if noisy_np.shape != clean_np.shape:
                    noisy_np = cv2.resize(noisy_np, (clean_np.shape[1], clean_np.shape[0]), interpolation=cv2.INTER_NEAREST)
                
                # Stack horizontally: [Noisy Input] | [EDSR Output] | [Ground Truth]
                side_by_side = np.hstack((noisy_np, out_np, clean_np))
                
                # Convert RGB to BGR for OpenCV saving
                side_by_side_bgr = cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR)
                
                save_path = os.path.join(args.results_dir, f"result_degraded_{idx:04d}.png")
                cv2.imwrite(save_path, side_by_side_bgr)

    avg_latency = np.mean(timings[5:]) if len(timings) > 5 else np.mean(timings)
    avg_psnr = total_psnr / max(1, len(test_data))
    avg_ssim = total_ssim / max(1, len(test_data))

    print(f"\n{'='*40}")
    print(f" FINAL RESULTS (DEGRADED TEST SET) ")
    print(f"{'='*40}")
    print(f"  Avg PSNR:    {avg_psnr:.2f} dB")
    print(f"  Avg SSIM:    {avg_ssim:.4f}")
    print(f"  Avg Latency: {avg_latency:.1f} ms (on {torch.cuda.get_device_name(0)})")
    print(f"{'='*40}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="../data/subsampled_pairs/ccd")
    parser.add_argument("--test_video", type=str, default="CCD_2017723_81825")
    parser.add_argument("--model_type", type=str, choices=["baseline", "full"], default="baseline")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--scale_factor", type=int, default=2)
    parser.add_argument("--num_samples", type=int, default=0, help="Number of samples to evaluate (0 for all)")
    parser.add_argument("--save_results", action="store_true", help="Save side-by-side visual results")
    parser.add_argument("--results_dir", type=str, default="eval_results_degraded", help="Directory to save visual results")
    
    args = parser.parse_args()
    evaluate(args)
