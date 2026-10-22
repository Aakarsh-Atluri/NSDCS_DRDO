#!/usr/bin/env python3
"""
Ultra High-Speed YOLOv8n DPU Inference with Direct UDP Video & Telemetry Streaming.
Target: AMD Kria KR260 DPUCZDX8G B4096 -> Laptop Receiver over Gigabit Ethernet.

Bypasses HTTP web server completely to unlock full 30+ FPS hardware acceleration!
"""

import sys
import os
import time
import json
import socket
import argparse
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
    root = graph.get_root_subgraph()
    subgraphs = []
    for child in root.toposort_child_subgraph():
        if child.has_attr("device") and child.get_attr("device").upper() == "DPU":
            subgraphs.append(child)
    return subgraphs


def preprocess_image(frame, input_size=(640, 640)):
    h, w = frame.shape[:2]
    scale = min(input_size[0] / h, input_size[1] / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size[0], input_size[1], 3), 114, dtype=np.uint8)
    canvas[:nh, :nw, :] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb, scale, (nw, nh)


def dfl_decode(box_distribution, reg_max=16):
    exp_d = np.exp(box_distribution - np.max(box_distribution, axis=-1, keepdims=True))
    prob = exp_d / np.sum(exp_d, axis=-1, keepdims=True)
    weights = np.arange(reg_max, dtype=np.float32)
    return np.sum(prob * weights, axis=-1)


def postprocess_yolov8(outputs, scale, pad_shape, orig_shape, input_size=(640, 640),
                       conf_thresh=0.25, nms_thresh=0.45):
    strides = [8, 16, 32]
    sorted_outputs = sorted(outputs, key=lambda x: x.shape[1], reverse=True)

    all_boxes, all_scores, all_class_ids = [], [], []

    for out, stride in zip(sorted_outputs, strides):
        if len(out.shape) == 4:
            out = out[0]
        h, w, c = out.shape

        xv, yv = np.meshgrid(np.arange(w), np.arange(h), indexing='xy')
        grid = np.stack([xv, yv], axis=-1).reshape(-1, 2) + 0.5

        feat = out.reshape(-1, c)
        reg_dist = feat[:, :64].reshape(-1, 4, 16)
        cls_logits = feat[:, 64:]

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

        dists = dfl_decode(selected_dist, reg_max=16)

        x1 = (selected_grid[:, 0] - dists[:, 0]) * stride
        y1 = (selected_grid[:, 1] - dists[:, 1]) * stride
        x2 = (selected_grid[:, 0] + dists[:, 2]) * stride
        y2 = (selected_grid[:, 1] + dists[:, 3]) * stride

        x1 = np.clip(x1 / scale, 0, orig_shape[1])
        y1 = np.clip(y1 / scale, 0, orig_shape[0])
        x2 = np.clip(x2 / scale, 0, orig_shape[1])
        y2 = np.clip(y2 / scale, 0, orig_shape[0])

        all_boxes.append(np.stack([x1, y1, x2, y2], axis=-1))
        all_scores.append(selected_scores)
        all_class_ids.append(selected_classes)

    if len(all_boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)

    all_boxes = np.concatenate(all_boxes, axis=0)
    all_scores = np.concatenate(all_scores, axis=0)
    all_class_ids = np.concatenate(all_class_ids, axis=0)

    final_boxes, final_scores, final_classes = [], [], []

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


def run_pipeline(args):
    print("=" * 70)
    print(" AMD Kria KR260 — High-Speed YOLOv8 DPU Ethernet Streamer")
    print("=" * 70)
    print(f"* Target Host    : {args.host}:{args.port}")
    print(f"* XModel         : {args.xmodel}")
    print(f"* Camera Source  : {args.camera}")
    print("=" * 70)

    # Setup direct UDP socket for low-latency transmission
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024 * 1024)

    # Initialize DPU Runner
    graph = xir.Graph.deserialize(args.xmodel)
    subgraphs = get_dpu_subgraphs(graph)
    dpu_runner = vart.Runner.create_runner(subgraphs[0], "run")
    input_tensors = dpu_runner.get_input_tensors()
    output_tensors = dpu_runner.get_output_tensors()

    input_ndim = tuple(input_tensors[0].dims)
    in_scale = 2 ** input_tensors[0].get_attr("fix_point")

    # Open Camera with direct V4L2
    cap = cv2.VideoCapture(int(args.camera) if str(args.camera).isdigit() else args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ret, frame = cap.read()
    if not ret or frame is None:
        print("[ERROR] Failed to read from camera!")
        return
    orig_h, orig_w = frame.shape[:2]
    print(f"[OK] Camera active at {orig_w}x{orig_h}!")

    MAX_DGRAM = 60000
    frame_idx = 0
    t0 = time.time()
    fps = 0.0

    print("[*] Streaming live DPU inferences over Ethernet. Press Ctrl+C to stop.\n")

    try:
        while True:
            t_frame = time.time()
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            frame_idx += 1

            # 1. Preprocess
            prep_img, scale, (nw, nh) = preprocess_image(frame, (input_ndim[1], input_ndim[2]))
            input_data = (prep_img * in_scale).astype(np.int8)[np.newaxis, ...]

            # 2. DPU Run
            output_data = [np.empty(tuple(t.dims), dtype=np.int8) for t in output_tensors]
            job_id = dpu_runner.execute_async([input_data], output_data)
            dpu_runner.wait(job_id)

            float_outputs = []
            for i, t in enumerate(output_tensors):
                out_scale = 1.0 / (2 ** t.get_attr("fix_point"))
                float_outputs.append(output_data[i].astype(np.float32) * out_scale)

            # 3. Postprocess
            boxes, scores, classes = postprocess_yolov8(
                float_outputs, scale, (nw, nh), (orig_h, orig_w),
                input_size=(input_ndim[1], input_ndim[2]),
                conf_thresh=args.conf, nms_thresh=args.nms
            )

            # 4. Draw boxes
            for box, score, cls_id in zip(boxes, scores, classes):
                x1, y1, x2, y2 = box.astype(int)
                class_name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{class_name} {score:.2f}", (x1, max(y1 - 6, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            dt = time.time() - t_frame
            fps = 0.9 * fps + 0.1 * (1.0 / dt if dt > 0 else 0)

            cv2.putText(frame, f"KR260 DPU: {fps:.1f} FPS", (15, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # 5. Fast UDP Video packet transmit to Laptop
            # Encode at fast 50% JPEG quality
            _, encoded_jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
            raw_bytes = encoded_jpeg.tobytes()
            total_size = len(raw_bytes)

            # Send in UDP chunks
            num_chunks = (total_size + MAX_DGRAM - 1) // MAX_DGRAM
            for i in range(num_chunks):
                start = i * MAX_DGRAM
                end = min(start + MAX_DGRAM, total_size)
                chunk_header = f"{frame_idx:08d}_{i:02d}_{num_chunks:02d}_".encode('utf-8')
                sock.sendto(chunk_header + raw_bytes[start:end], (args.host, args.port))

            if frame_idx % 60 == 0:
                print(f"[*] Sent {frame_idx:05d} frames | Pure DPU Speed: {fps:.1f} FPS")

    except KeyboardInterrupt:
        print("\n[INFO] Stopped.")
    finally:
        cap.release()
        sock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KR260 Direct UDP Video Streamer")
    parser.add_argument('--host', type=str, default="192.168.10.1", help="Laptop IP")
    parser.add_argument('--port', type=int, default=5005, help="Laptop UDP Port")
    parser.add_argument('--camera', default="0", help="Camera index")
    parser.add_argument('--xmodel', type=str, default="models/yolov8n_kr260_relu.xmodel", help="Path to xmodel")
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--nms', type=float, default=0.45)
    args = parser.parse_args()
    run_pipeline(args)
