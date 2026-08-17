"""
Vitis AI Post-Training Quantization (PTQ) using vai_q_pytorch.
"""

import os
import sys
import argparse
import torch

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(2)

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'model'))
from fused_pipeline import FusedRestoreDetectNet

try:
    from pytorch_nndct.apis import torch_quantizer
    VITIS_AVAILABLE = True
except ImportError:
    VITIS_AVAILABLE = False


def quantize(args):
    print("=" * 65)
    print(f" Vitis AI Quantizer (vai_q_pytorch) — Mode: {args.quant_mode.upper()} ")
    print("=" * 65)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"• Execution Device: {device}")

    # Instantiate fused model
    model = FusedRestoreDetectNet(restorer_channels=32, det_width=32, num_classes=5)
    if os.path.exists(args.model_path):
        print(f"• Loading pre-trained FP32 checkpoint: {args.model_path}")
        state = torch.load(args.model_path, map_location='cpu')
        state_dict = state['model_state_dict'] if 'model_state_dict' in state else state
        model.load_state_dict(state_dict, strict=False)

    model = model.to(device)
    model.eval()

    # 2. Dummy input (image range [0, 1] matching pre-trained model weights)
    dummy_input = torch.rand(1, 3, 256, 256).to(device)

    # In Vitis AI pytorch_nndct, the export pass uses quant_mode='test'
    nndct_mode = 'test' if args.quant_mode == 'deploy' else args.quant_mode

    if VITIS_AVAILABLE:
        quantizer = torch_quantizer(
            quant_mode=nndct_mode,
            module=model,
            input_args=(dummy_input,),
            output_dir=args.output_dir,
            bitwidth=8,
        )
        quant_model = quantizer.quant_model
    else:
        print("[MOCK] pytorch_nndct API simulated outside Docker.")
        quant_model = model

    # 4. Calibration / Evaluation Forward Pass
    print("\nRunning quantization forward pass...")
    with torch.no_grad():
        output = quant_model(dummy_input)

    if VITIS_AVAILABLE:
        if args.quant_mode == 'calib':
            quantizer.export_quant_config()
            print(f"\n✓ Calibration config successfully saved to: {args.output_dir}/")
            print("  Next command: python vitis_ai/quantize/quantize_model.py --quant_mode deploy")
        elif args.quant_mode == 'deploy':
            quantizer.export_xmodel(output_dir=args.output_dir, deploy_check=False)
            print(f"\n✓ Quantized xmodel successfully exported to: {args.output_dir}/")
            print("  Next command: bash vitis_ai/compile/compile.sh")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vitis AI Restormer PTQ Quantization")
    parser.add_argument('--quant_mode', type=str, default='calib', choices=['calib', 'test', 'deploy'],
                        help='Quantization mode: calib or deploy')
    parser.add_argument('--model_path', type=str, default='vitis_ai/model/float_model.pth',
                        help='Path to PyTorch FP32 checkpoint')
    parser.add_argument('--output_dir', type=str, default='vitis_ai/quantize_result',
                        help='Directory to save quantized outputs')
    parser.add_argument('--base_channels', type=int, default=40, help='Base channels of model')

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    quantize(args)
