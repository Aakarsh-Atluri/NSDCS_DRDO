"""
Vitis AI Post-Training Quantization (PTQ) for YOLOX-Nano using vai_q_pytorch.
"""

import os
import sys
import argparse
import glob
import cv2
import numpy as np
import torch

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(2)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'models'))
from yolox_nano import build_yolox_nano

try:
    from pytorch_nndct.apis import torch_quantizer
    VITIS_AVAILABLE = True
except ImportError:
    VITIS_AVAILABLE = False


def preprocess_image(img_path, input_size=(416, 416)):
    """Preprocess image with letterbox resize + Focus slice to eliminate strided_slice-fix."""
    img = cv2.imread(img_path)
    if img is None:
        return None
    h, w, _ = img.shape
    scale = min(input_size[0] / h, input_size[1] / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    
    padded = np.full((input_size[0], input_size[1], 3), 114, dtype=np.uint8)
    padded[:nh, :nw, :] = resized
    
    # 4-way spatial Focus slice in preprocessing
    tl = padded[::2, ::2, :]
    bl = padded[1::2, ::2, :]
    tr = padded[::2, 1::2, :]
    br = padded[1::2, 1::2, :]
    sliced = np.concatenate([tl, bl, tr, br], axis=-1)  # [208, 208, 12]
    
    # 16-channel zero padding for 128-bit AXI memory alignment on DPU B4096
    zero_pad = np.zeros((input_size[0]//2, input_size[1]//2, 4), dtype=np.uint8)
    aligned_16 = np.concatenate([sliced, zero_pad], axis=-1)  # [208, 208, 16]
    
    tensor = torch.from_numpy(aligned_16).permute(2, 0, 1).float().unsqueeze(0)  # [1, 16, 208, 208]
    return tensor


def quantize(args):
    print("=" * 65)
    print(f" Vitis AI Quantizer (vai_q_pytorch) — YOLOX-Nano: {args.quant_mode.upper()} ")
    print("=" * 65)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"• Execution Device: {device}")

    # 1. Build YOLOX-Nano model
    model = build_yolox_nano(weights_path=args.model_path, num_classes=args.num_classes)
    model = model.to(device)
    model.eval()

    # 2. Dummy input (1, 16, 208, 208) - 128-bit AXI aligned DPU input
    dummy_input = torch.randn(1, 16, 208, 208).to(device)

    # In Vitis AI pytorch_nndct, deploy export uses quant_mode='test'
    nndct_mode = 'test' if args.quant_mode == 'deploy' else args.quant_mode

    if VITIS_AVAILABLE:
        quantizer = torch_quantizer(
            quant_mode=nndct_mode,
            module=model,
            input_args=(dummy_input,),
            output_dir=args.output_dir,
            bitwidth=8,
            target="DPUCZDX8G_ISA1_B4096"
        )
        quant_model = quantizer.quant_model
    else:
        print("[INFO] pytorch_nndct API simulated outside Docker.")
        quant_model = model

    # 3. Calibration or Deploy forward pass
    if args.quant_mode == 'calib':
        print("\n[Step 1/2] Running calibration forward pass...")
        calib_files = []
        if os.path.isdir(args.calib_dir):
            for ext in ('*.jpg', '*.png', '*.jpeg'):
                calib_files.extend(glob.glob(os.path.join(args.calib_dir, ext)))
        
        if len(calib_files) == 0:
            print(f"[WARNING] No images found in {args.calib_dir}. Using synthetic batches for dry calibration...")
            with torch.no_grad():
                for _ in range(30):
                    batch = torch.randn(1, 3, 416, 416).to(device)
                    _ = quant_model(batch)
        else:
            print(f"• Found {len(calib_files)} calibration images. Calibrating over first {min(len(calib_files), 100)}...")
            with torch.no_grad():
                for i, img_p in enumerate(calib_files[:100]):
                    inp = preprocess_image(img_p, (416, 416))
                    if inp is not None:
                        _ = quant_model(inp.to(device))
                    if (i + 1) % 20 == 0:
                        print(f"  Processed {i + 1} images...")

        if VITIS_AVAILABLE:
            quantizer.export_quant_config()
            print(f"\n✓ Calibration config successfully saved to: {args.output_dir}/")
            print("  Next command: python quantize_yolox.py --quant_mode deploy")

    elif args.quant_mode == 'deploy':
        print("\n[Step 2/2] Running deploy pass and exporting XIR model...")
        with torch.no_grad():
            _ = quant_model(dummy_input)

        if VITIS_AVAILABLE:
            quantizer.export_xmodel(output_dir=args.output_dir, deploy_check=False)
            print(f"\n✓ Quantized xmodel successfully exported to: {args.output_dir}/")
            print("  Next command: bash compile_yolox.sh")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vitis AI YOLOX-Nano PTQ Quantization")
    parser.add_argument('--quant_mode', type=str, default='calib', choices=['calib', 'test', 'deploy'],
                        help='Quantization mode: calib or deploy')
    parser.add_argument('--model_path', type=str, default='../weights/yolox_nano.pth',
                        help='Path to PyTorch FP32 checkpoint')
    parser.add_argument('--calib_dir', type=str, default='../calib_images',
                        help='Directory with calibration images')
    parser.add_argument('--output_dir', type=str, default='quantize_result_yolox',
                        help='Directory to save quantized outputs')
    parser.add_argument('--num_classes', type=int, default=80,
                        help='Number of object detection classes (COCO=80)')

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    quantize(args)
