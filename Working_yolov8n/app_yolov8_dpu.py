#!/usr/bin/env python3
"""
Host Inference Application for YOLOv8n on AMD Kria KR260 / KV260 DPU.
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


def get_dpu_subgraphs(graph):
    """Find and return all DPU subgraphs in the compiled xmodel."""
    root = graph.get_root_subgraph()
    subgraphs = []
    for child in root.toposort_child_subgraph():
        if child.has_attr("device") and child.get_attr("device").upper() == "DPU":
            subgraphs.append(child)
    return subgraphs


def preprocess_image(frame, input_size=(640, 640)):
    """Resize with letterbox padding to preserve aspect ratio."""
    h, w = frame.shape[:2]
    scale = min(input_size[0] / h, input_size[1] / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((input_size[0], input_size[1], 3), 114, dtype=np.uint8)
    canvas[:nh, :nw, :] = resized

    # Normalization: [0, 1] RGB
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb, scale, (nw, nh)


def dfl_decode(box_distribution, reg_max=16):
    """
    Decodes Distribution Focal Loss (DFL) outputs to distance values.
    box_distribution: [N, 4, 16]
    Returns: distances [N, 4] (left, top, right, bottom)
    """
    # Softmax along the bin dimension (dim=2)
    exp_d = np.exp(box_distribution - np.max(box_distribution, axis=-1, keepdims=True))
    prob = exp_d / np.sum(exp_d, axis=-1, keepdims=True)
    weights = np.arange(reg_max, dtype=np.float32)
    distances = np.sum(prob * weights, axis=-1)  # [N, 4]
    return distances


def postprocess_yolov8(outputs, scale, pad_shape, orig_shape, input_size=(640, 640),
                       conf_thresh=0.25, nms_thresh=0.45):
    """
    Postprocess the 3 YOLOv8 DPU output feature maps (strides 8, 16, 32).
    outputs: list of 3 feature tensors corresponding to P3, P4, P5
    """
    strides = [8, 16, 32]
    # Sort outputs by spatial resolution (descending: 80x80, 40x40, 20x20)
    sorted_outputs = sorted(outputs, key=lambda x: x.shape[1], reverse=True)

    all_boxes = []
    all_scores = []
    all_class_ids = []

    for out, stride in zip(sorted_outputs, strides):
        # Shape from DPU is typically [Batch, H, W, Channels] where Channels = 64 (reg) + 80 (cls) = 144
        if len(out.shape) == 4:
            b, h, w, c = out.shape
            out = out[0]
        else:
            h, w, c = out.shape

        # Generate anchor centers
        xv, yv = np.meshgrid(np.arange(w), np.arange(h), indexing='xy')
        grid = np.stack([xv, yv], axis=-1).reshape(-1, 2) + 0.5  # [H*W, 2]

        feat = out.reshape(-1, c)  # [H*W, 144]
        reg_dist = feat[:, :64].reshape(-1, 4, 16)
        cls_logits = feat[:, 64:]

        # Fast sigmoid for class probabilities
        cls_scores = 1.0 / (1.0 + np.exp(-np.clip(cls_logits, -15.0, 15.0)))
        max_scores = np.max(cls_scores, axis=-1)
        max_classes = np.argmax(cls_scores, axis=-1)

        keep_mask = max_scores > conf_thresh
        if not np.any(keep_mask):
            continue

        selected_grid = grid[keep_mask]
        selected_dist = reg_dist[keep_mask]
        selected_scores = max_scores[keep_mask]
        selected_classes = max_classes[keep_mask]

        # Decode DFL distances
        dists = dfl_decode(selected_dist, reg_max=16)  # [M, 4]: l, t, r, b

        # Compute bounding boxes in model input coordinates
        x1 = (selected_grid[:, 0] - dists[:, 0]) * stride
        y1 = (selected_grid[:, 1] - dists[:, 1]) * stride
        x2 = (selected_grid[:, 0] + dists[:, 2]) * stride
        y2 = (selected_grid[:, 1] + dists[:, 3]) * stride

        # Map back to original image space
        x1 = np.clip(x1 / scale, 0, orig_shape[1])
        y1 = np.clip(y1 / scale, 0, orig_shape[0])
        x2 = np.clip(x2 / scale, 0, orig_shape[1])
        y2 = np.clip(y2 / scale, 0, orig_shape[0])

        boxes = np.stack([x1, y1, x2, y2], axis=-1)
        all_boxes.append(boxes)
        all_scores.append(selected_scores)
        all_class_ids.append(selected_classes)

    if len(all_boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)

    all_boxes = np.concatenate(all_boxes, axis=0)
    all_scores = np.concatenate(all_scores, axis=0)
    all_class_ids = np.concatenate(all_class_ids, axis=0)

    # NMS
    final_boxes = []
    final_scores = []
    final_classes = []

    for c in np.unique(all_class_ids):
        c_mask = all_class_ids == c
        c_boxes = all_boxes[c_mask]
        c_scores = all_scores[c_mask]

        indices = cv2.dnn.NMSBoxes(
            bboxes=[[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in c_boxes],
            scores=c_scores.tolist(),
            score_threshold=conf_thresh,
            nms_threshold=nms_thresh
        )
        if len(indices) > 0:
            indices = np.array(indices).flatten()
            final_boxes.append(c_boxes[indices])
            final_scores.append(c_scores[indices])
            final_classes.append(np.full(len(indices), c, dtype=int))

    if len(final_boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)

    return (np.concatenate(final_boxes, axis=0),
            np.concatenate(final_scores, axis=0),
            np.concatenate(final_classes, axis=0))


def run_inference(args):
    print("=" * 65)
    print(" AMD Kria KR260 — YOLOv8n VART Hardware DPU Inference")
    print("=" * 65)
    print(f"• XModel: {args.xmodel}")
    print(f"• Input : {args.input}")

    if not VART_AVAILABLE:
        print("[ERROR] vart or xir library not found. Run this on Kria KR260 with Vitis AI runtime!")
        return

    graph = xir.Graph.deserialize(args.xmodel)
    subgraphs = get_dpu_subgraphs(graph)
    if len(subgraphs) == 0:
        print("[ERROR] No DPU subgraph found in xmodel!")
        return

    dpu_runner = vart.Runner.create_runner(subgraphs[0], "run")
    input_tensors = dpu_runner.get_input_tensors()
    output_tensors = dpu_runner.get_output_tensors()

    input_ndim = tuple(input_tensors[0].dims)
    in_fixpos = input_tensors[0].get_attr("fix_point")
    in_scale = 2 ** in_fixpos
    print(f"• DPU Input shape: {input_ndim}, fix_point: {in_fixpos}")

    # Read image or video
    is_video = any(args.input.lower().endswith(ext) for ext in [".mp4", ".avi", ".mkv", ".webm"])
    cap = cv2.VideoCapture(args.input) if is_video else None

    if not is_video:
        frame = cv2.imread(args.input)
        if frame is None:
            print(f"[ERROR] Failed to load input image: {args.input}")
            return
        frames = [frame]
    else:
        frames = []

    # Process frame
    orig_h, orig_w = (frame.shape[:2] if not is_video else (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))))
    out_video = None
    if is_video and args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        out_video = cv2.VideoWriter(args.output, fourcc, fps, (orig_w, orig_h))

    frame_idx = 0
    t_start = time.time()

    while True:
        if is_video:
            ret, frame = cap.read()
            if not ret:
                break
        else:
            if frame_idx >= 1:
                break

        # 1. Preprocess
        prep_img, scale, (nw, nh) = preprocess_image(frame, (input_ndim[1], input_ndim[2]))
        input_data = (prep_img * in_scale).astype(np.int8)[np.newaxis, ...]

        # 2. Prepare output buffers
        output_data = []
        for out_tensor in output_tensors:
            output_data.append(np.empty(tuple(out_tensor.dims), dtype=np.int8))

        # 3. DPU Execution
        job_id = dpu_runner.execute_async([input_data], output_data)
        dpu_runner.wait(job_id)

        # 4. Dequantize outputs
        float_outputs = []
        for i, out_tensor in enumerate(output_tensors):
            out_fixpos = out_tensor.get_attr("fix_point")
            out_scale = 1.0 / (2 ** out_fixpos)
            float_outputs.append(output_data[i].astype(np.float32) * out_scale)

        # 5. Postprocess YOLOv8
        boxes, scores, classes = postprocess_yolov8(
            float_outputs, scale, (nw, nh), (orig_h, orig_w),
            input_size=(input_ndim[1], input_ndim[2]),
            conf_thresh=args.conf, nms_thresh=args.nms
        )

        # 6. Render bounding boxes
        for box, score, cls_id in zip(boxes, scores, classes):
            x1, y1, x2, y2 = box.astype(int)
            label = f"{COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else cls_id}: {score:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, max(y1 - 6, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if out_video is not None:
            out_video.write(frame)

        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"  Processed {frame_idx} frames...")

    t_total = time.time() - t_start
    fps = frame_idx / t_total if t_total > 0 else 0
    print(f"\n✓ Completed {frame_idx} frames in {t_total:.2f}s ({fps:.2f} FPS)")

    if not is_video and args.output:
        cv2.imwrite(args.output, frame)
        print(f"✓ Saved detection result to: {args.output}")

    if cap is not None:
        cap.release()
    if out_video is not None:
        out_video.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AMD Kria KR260 YOLOv8n DPU Inference")
    parser.add_argument('--xmodel', type=str, required=True, help="Path to compiled .xmodel")
    parser.add_argument('--input', type=str, required=True, help="Path to input image or video")
    parser.add_argument('--output', type=str, default="yolov8n_output.jpg", help="Path to output image/video")
    parser.add_argument('--conf', type=float, default=0.25, help="Confidence threshold")
    parser.add_argument('--nms', type=float, default=0.45, help="NMS threshold")
    args = parser.parse_args()
    run_inference(args)
