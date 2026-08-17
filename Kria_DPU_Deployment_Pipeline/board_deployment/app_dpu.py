"""
Restormer DPU Inference Host Application.

Runs on the Kria KV260 board using VART (Vitis AI Runtime).
Loads restormer_kv260.xmodel into DPU hardware memory and restores degraded frames.
"""

import os
import sys
import time
import argparse
import numpy as np
from utils import load_image, save_image, preprocess_for_dpu, postprocess_from_dpu

try:
    import xir
    import vart
    VART_AVAILABLE = True
except ImportError:
    VART_AVAILABLE = False


class RestormerDPURunner:
    """VART Runner engine executing model on KV260 DPU."""

    def __init__(self, xmodel_path):
        if not VART_AVAILABLE:
            print("[MOCK] VART libraries not present (Host PC environment).")
            self.in_shape = (1, 256, 256, 3)
            self.out_shape = (1, 256, 256, 3)
            self.input_fix = 7
            self.output_fix = 7
            return

        print(f"Loading DPU Graph: {xmodel_path}")
        self.graph = xir.Graph.deserialize(xmodel_path)
        root = self.graph.get_root_subgraph()
        dpu_subgraphs = [s for s in root.get_children() if s.has_attr("device") and s.get_attr("device") == "DPU"]

        if not dpu_subgraphs:
            raise RuntimeError("No DPU subgraph found in .xmodel binary!")

        self.runner = vart.Runner.create_runner(dpu_subgraphs[0], "run")

        input_tensors = self.runner.get_input_tensors()
        output_tensors = self.runner.get_output_tensors()

        self.in_shape = tuple(input_tensors[0].dims)
        self.out_shape = tuple(output_tensors[0].dims)
        self.input_fix = input_tensors[0].get_attr("fix_point")
        self.output_fix = output_tensors[0].get_attr("fix_point")

        print(f"• DPU Input Tensor  : {self.in_shape} (INT8 fix_point={self.input_fix})")
        print(f"• DPU Output Tensor : {self.out_shape} (INT8 fix_point={self.output_fix})")

    def restore(self, input_path, output_path=None):
        target_h, target_w = self.in_shape[1], self.in_shape[2]
        img_float, orig_shape = load_image(input_path, (target_w, target_h))

        if not VART_AVAILABLE:
            # Mock mode for syntax test on PC
            print(f"✓ [MOCK RUN] Processed {input_path} -> {output_path}")
            if output_path:
                save_image(img_float, output_path, orig_shape)
            return img_float, 5.2

        input_data = preprocess_for_dpu(img_float, self.input_fix)
        output_data = np.empty(self.out_shape, dtype=np.int8)

        t0 = time.perf_counter()
        job_id = self.runner.execute_async([input_data], [output_data])
        self.runner.wait(job_id)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        restored_float = postprocess_from_dpu(output_data, self.output_fix)

        if output_path:
            save_image(restored_float, output_path, orig_shape)
            print(f"✓ Restored: {output_path} | Latency: {latency_ms:.2f} ms ({1000/latency_ms:.1f} FPS)")

        return restored_float, latency_ms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Restormer DPU Runner — KR260/KV260")
    parser.add_argument('--model', type=str, default='../compile_result/restormer_kv260.xmodel', help='Path to .xmodel')
    parser.add_argument('--input', type=str, default='test_image.png', help='Input degraded image')
    parser.add_argument('--output', type=str, default='restored_dpu.png', help='Output restored image')

    args = parser.parse_args()

    # Search for model path
    model_path = args.model
    if not os.path.exists(model_path):
        alt_paths = [
            'vitis_ai/compile_result/restormer_kv260.xmodel',
            '/home/ubuntu/vitis_ai/compile_result/restormer_kv260.xmodel',
            'compile_result/restormer_kv260.xmodel'
        ]
        for p in alt_paths:
            if os.path.exists(p):
                model_path = p
                break

    runner = RestormerDPURunner(model_path)
    if args.input and os.path.exists(args.input):
        runner.restore(args.input, args.output)
    else:
        print(f"Runner initialized. To restore an image, run: python3 app_dpu.py --input <image.png>")
