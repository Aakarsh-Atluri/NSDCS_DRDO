#!/usr/bin/env python3
"""
Host Inference Application for YOLOX-Nano on AMD Kria KR260/KV260 DPU
Uses Vitis AI Runtime (VART) to run real-time hardware-accelerated object detection.
"""

import sys
import os
import argparse
import time
import math
import numpy as np
import cv2

try:
    import xir
    import vart
    VART_AVAILABLE = True
except ImportError:
    VART_AVAILABLE = False


COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]


def get_dpu_subgraph(graph):
    """Find and return all DPU subgraphs in the compiled xmodel."""
    root = graph.get_root_subgraph()
    subgraphs = []
    for child in root.get_children():
        if child.has_attr("device") and child.get_attr("device").upper() == "DPU":
            subgraphs.append(child)
    return subgraphs


def preprocess_frame(frame, input_size=(416, 416)):
    """Resize with letterbox padding to maintain aspect ratio."""
    h, w = frame.shape[:2]
    scale = min(input_size[0] / h, input_size[1] / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    
    canvas = np.full((input_size[0], input_size[1], 3), 114, dtype=np.uint8)
    canvas[:nh, :nw, :] = resized
    
    # 4-way spatial Focus slice in NumPy (avoids XIR strided_slice-fix core dump)
    tl = canvas[::2, ::2, :]
    bl = canvas[1::2, ::2, :]
    tr = canvas[::2, 1::2, :]
    br = canvas[1::2, 1::2, :]
    sliced = np.concatenate([tl, bl, tr, br], axis=-1)  # [208, 208, 12]
    
    # 16-channel zero padding for 128-bit AXI memory alignment on DPU B4096
    zero_pad = np.zeros((input_size[0]//2, input_size[1]//2, 4), dtype=np.uint8)
    aligned_16 = np.concatenate([sliced, zero_pad], axis=-1)  # [208, 208, 16]
    return aligned_16, scale, (nw, nh)


def postprocess_yolox(outputs, input_size=(416, 416), conf_thresh=0.3, nms_thresh=0.45):
    """
    Decodes the 3 feature map outputs from YOLOX (stride 8, 16, 32).
    Outputs come as [Batch, H, W, Channels] from DPU.
    """
    strides = [8, 16, 32]
    all_boxes = []
    all_scores = []
    all_classes = []

    for out, stride in zip(outputs, strides):
        # Shape is [1, H, W, C]
        b, h, w, c = out.shape
        # Flatten spatial grid
        grid_y, grid_x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        grid = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2)  # [H*W, 2]
        
        feat = out.reshape(-1, c) # [H*W, C] where C = 4 (reg) + 1 (obj) + 80 (cls)
        
        reg = feat[:, :4]
        obj_logit = feat[:, 4]
        cls_logits = feat[:, 5:]

        # Fast sigmoid approximation
        obj_prob = 1.0 / (1.0 + np.exp(-np.clip(obj_logit, -15, 15)))
        cls_probs = 1.0 / (1.0 + np.exp(-np.clip(cls_logits, -15, 15)))
        scores = obj_prob[:, None] * cls_probs

        max_scores = np.max(scores, axis=1)
        mask = max_scores > conf_thresh

        if not np.any(mask):
            continue

        selected_reg = reg[mask]
        selected_grid = grid[mask]
        selected_scores = max_scores[mask]
        selected_classes = np.argmax(scores[mask], axis=1)

        # Coordinate decoding
        cx = (selected_reg[:, 0] + selected_grid[:, 0]) * stride
        cy = (selected_reg[:, 1] + selected_grid[:, 1]) * stride
        bw = np.exp(np.clip(selected_reg[:, 2], -10, 10)) * stride
        bh = np.exp(np.clip(selected_reg[:, 3], -10, 10)) * stride

        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0
        boxes = np.stack([x1, y1, bw, bh], axis=-1)

        all_boxes.append(boxes)
        all_scores.append(selected_scores)
        all_classes.append(selected_classes)

    if len(all_boxes) == 0:
        return []

    boxes_concat = np.concatenate(all_boxes, axis=0)
    scores_concat = np.concatenate(all_scores, axis=0)
    classes_concat = np.concatenate(all_classes, axis=0)

    # OpenCV Non-Maximum Suppression
    indices = cv2.dnn.NMSBoxes(
        boxes_concat.tolist(),
        scores_concat.tolist(),
        conf_thresh,
        nms_thresh
    )

    detections = []
    if len(indices) > 0:
        for idx in np.array(indices).flatten():
            detections.append((boxes_concat[idx], scores_concat[idx], classes_concat[idx]))

    return detections


def run_inference(xmodel_path, video_source, output_video=None):
    if not VART_AVAILABLE:
        print("[ERROR] VART/XIR is not installed. Please run this script on the Kria KR260 board.")
        return

    print(f"Loading XIR Graph: {xmodel_path}")
    graph = xir.Graph.deserialize(xmodel_path)
    subgraphs = get_dpu_subgraph(graph)
    if not subgraphs:
        print("[ERROR] No DPU subgraph found in model!")
        return

    runner = vart.Runner.create_runner(subgraphs[0], "run")

    input_tensors = runner.get_input_tensors()
    output_tensors = runner.get_output_tensors()

    print(f"Configuring DPU I/O buffers:")
    for idx, it in enumerate(input_tensors):
        print(f"  • Input [{idx}]  : {it.name} | dims={it.dims} | fix_point={it.get_attr('fix_point')}")
    for idx, ot in enumerate(output_tensors):
        print(f"  • Output [{idx}] : {ot.name} | dims={ot.dims} | fix_point={ot.get_attr('fix_point')}")

    # Pre-allocate C-contiguous buffers for DMA transfer
    input_data = [np.empty(tuple(it.dims), dtype=np.int8, order="C") for it in input_tensors]
    output_data = [np.empty(tuple(ot.dims), dtype=np.int8, order="C") for ot in output_tensors]

    in_fixpos = input_tensors[0].get_attr("fix_point")
    in_scale = 2 ** in_fixpos
    out_scales = [2 ** ot.get_attr("fix_point") for ot in output_tensors]

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {video_source}")
        return

    writer = None
    if output_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w_in = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_in = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(output_video, fourcc, fps_in, (w_in, h_in))

    print(f"Starting hardware inference on {video_source}...")
    frame_count = 0
    total_time = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()
        orig_h, orig_w = frame.shape[:2]
        
        # 1. Preprocessing
        canvas, scale, (nw, nh) = preprocess_frame(frame, (416, 416))
        
        # Copy quantized data directly into C-contiguous DMA buffer
        input_data[0][0, ...] = (canvas.astype(np.float32) * in_scale).astype(np.int8)

        # 2. DPU Execution
        job_id = runner.execute_async(input_data, output_data)
        runner.wait(job_id)

        # 3. De-quantize outputs
        float_outputs = [out.astype(np.float32) / scale_val for out, scale_val in zip(output_data, out_scales)]

        # 4. Post-processing
        detections = postprocess_yolox(float_outputs, (416, 416))

        dt = time.time() - t0
        total_time += dt
        frame_count += 1
        fps = 1.0 / dt if dt > 0 else 0.0

        # Draw detections
        for (box, score, cls_id) in detections:
            x, y, w, h = box
            # Map back to original frame coordinates
            x1 = int(max(0, x / scale))
            y1 = int(max(0, y / scale))
            x2 = int(min(orig_w, (x + w) / scale))
            y2 = int(min(orig_h, (y + h) / scale))

            cls_name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f"ID {cls_id}"
            label = f"{cls_name} {score:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.putText(frame, f"DPU FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        print(f"  • Frame {frame_count:03d} | DPU Latency: {dt*1000:.1f}ms | FPS: {fps:.1f} | Detections: {len(detections)}")

        if writer:
            writer.write(frame)

    cap.release()
    if writer:
        writer.release()
    
    avg_fps = frame_count / total_time if total_time > 0 else 0
    print("\n" + "=" * 60)
    print(f"✓ INFERENCE COMPLETE!")
    print(f"  • Processed : {frame_count} frames")
    print(f"  • Avg FPS   : {avg_fps:.1f} FPS")
    print(f"  • Output    : {output_video}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--xmodel", default="compile_result_yolox/yolox_nano_kr260.xmodel", help="Path to compiled xmodel")
    parser.add_argument("--video", required=True, help="Path to input video or webcam index")
    parser.add_argument("--output", default="output_detected.mp4", help="Path to save output video")
    args = parser.parse_args()

    run_inference(args.xmodel, args.video, args.output)
