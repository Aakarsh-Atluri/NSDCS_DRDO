#!/usr/bin/env python3
"""
Real-Time YOLOv8n Camera Inference & Ethernet Streaming on AMD Kria KR260 DPU.

Features:
1. Live Camera Ingestion: USB V4L2 (/dev/video0), MIPI-CSI, or RTSP stream.
2. Hardware Acceleration: DPUCZDX8G B4096 execution via Vitis AI Runtime (VART).
3. Ethernet Output 1 - Web Video Stream (HTTP MJPEG):
   View live annotated video in any browser on your network at:
   http://<KR260_IP>:5000/
4. Ethernet Output 2 - Low-Latency Telemetry (UDP JSON):
   Streams bounding box coordinates, class labels, and confidence to host PC / robot controller.
"""

import os
import sys
import time
import json
import socket
import argparse
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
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


# Global buffer for HTTP streaming
class StreamState:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_jpeg = None
        self.fps = 0.0
        self.detection_count = 0

stream_state = StreamState()


class MJPEGHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler serving live MJPEG stream over Ethernet."""
    def do_GET(self):
        if self.path in ('/', '/index.html'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            html = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>AMD Kria KR260 - YOLOv8n Live Detection</title>
                <style>
                    body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #0f1117; color: #fff; text-align: center; margin: 0; padding: 20px; }}
                    h1 {{ color: #00d2ff; margin-bottom: 5px; }}
                    p.sub {{ color: #8892b0; margin-top: 0; }}
                    .container {{ max-width: 960px; margin: 0 auto; background: #1a1e29; border-radius: 12px; padding: 15px; box-shadow: 0 4px 20px rgba(0,0,0,0.5); }}
                    img.feed {{ width: 100%; height: auto; border-radius: 8px; border: 2px solid #2e384d; }}
                    .stats {{ margin-top: 15px; font-size: 16px; color: #64ffda; }}
                </style>
            </head>
            <body>
                <div class="container">
                    <h1>AMD Kria KR260 YOLOv8n Live Detection</h1>
                    <p class="sub">Hardware DPU B4096 Inference Streamed over Ethernet</p>
                    <img class="feed" src="/video_feed" />
                    <div class="stats">Live Stream: /video_feed &nbsp;|&nbsp; Telemetry: UDP JSON Stream</div>
                </div>
            </body>
            </html>
            """
            self.wfile.write(html.encode('utf-8'))
        elif self.path == '/video_feed':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            try:
                while True:
                    with stream_state.lock:
                        jpeg_bytes = stream_state.latest_jpeg
                    if jpeg_bytes is not None:
                        self.wfile.write(b'--frame\r\n')
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Content-Length', str(len(jpeg_bytes)))
                        self.end_headers()
                        self.wfile.write(jpeg_bytes)
                        self.wfile.write(b'\r\n')
                    time.sleep(0.02)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        return  # Suppress HTTP server console logs to avoid spamming terminal


def start_http_server(host, port):
    server = HTTPServer((host, port), MJPEGHandler)
    server.serve_forever()


def probe_usb_cameras():
    """Scans for available and functioning USB/V4L2 cameras on the system."""
    working_cams = []
    # Test up to /dev/video8
    for idx in range(8):
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2) if hasattr(cv2, 'CAP_V4L2') else cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                working_cams.append(idx)
            cap.release()
    return working_cams


class CameraReader:
    """
    Optimized USB Camera reader for AMD Kria KR260 (V4L2).
    - Sets CAP_V4L2 backend for Linux.
    - Requests MJPG FourCC to avoid USB bus saturation and achieve full 30 FPS.
    - Sets CAP_PROP_BUFFERSIZE = 1 to eliminate frame lag.
    - Auto-detects USB camera node if default fails.
    """
    def __init__(self, src=0, width=640, height=480, fps=30):
        # Auto-detect camera if requested or if src is integer string
        if str(src).lower() in ("auto", "usb"):
            cams = probe_usb_cameras()
            if cams:
                print(f"[INFO] Auto-detected active USB camera at /dev/video{cams[0]}")
                src = cams[0]
            else:
                print("[WARNING] Auto-probe found no working cameras, defaulting to index 0")
                src = 0
        elif str(src).isdigit():
            src = int(src)

        print(f"[INFO] Initializing USB Camera on device: {src}...")

        # Use CAP_V4L2 backend on Linux for low-latency hardware access
        backend = cv2.CAP_V4L2 if hasattr(cv2, 'CAP_V4L2') and isinstance(src, int) else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(src, backend)

        if not self.cap.isOpened() and isinstance(src, int):
            print(f"[WARNING] Could not open /dev/video{src}, probing other USB camera nodes...")
            cams = probe_usb_cameras()
            for cand in cams:
                if cand != src:
                    print(f"[INFO] Switching to active camera /dev/video{cand}")
                    self.cap = cv2.VideoCapture(cand, backend)
                    if self.cap.isOpened():
                        src = cand
                        break

        # USB camera tuning:
        if isinstance(src, int):
            # Try YUYV first to avoid corrupt hardware JPEG packet warnings
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'Y','U','Y','V'))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.ret, self.frame = self.cap.read()
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame
                    self.ret = ret
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            if not self.ret or self.frame is None:
                return False, None
            return True, self.frame.copy()

    def release(self):
        self.running = False
        self.cap.release()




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
    exp_d = np.exp(box_distribution - np.max(box_distribution, axis=-1, keepdims=True))
    prob = exp_d / np.sum(exp_d, axis=-1, keepdims=True)
    weights = np.arange(reg_max, dtype=np.float32)
    return np.sum(prob * weights, axis=-1)


def postprocess_yolov8(outputs, scale, pad_shape, orig_shape, input_size=(640, 640),
                       conf_thresh=0.25, nms_thresh=0.45, filter_classes=None):
    """
    Postprocess the 3 YOLOv8 DPU output feature maps (strides 8, 16, 32).
    outputs: list of 3 feature tensors corresponding to P3, P4, P5
    """
    strides = [8, 16, 32]
    sorted_outputs = sorted(outputs, key=lambda x: x.shape[1], reverse=True)

    all_boxes = []
    all_scores = []
    all_class_ids = []

    for out, stride in zip(sorted_outputs, strides):
        if len(out.shape) == 4:
            b, h, w, c = out.shape
            out = out[0]
        else:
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

        boxes = np.stack([x1, y1, x2, y2], axis=-1)
        all_boxes.append(boxes)
        all_scores.append(selected_scores)
        all_class_ids.append(selected_classes)

    if len(all_boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)

    all_boxes = np.concatenate(all_boxes, axis=0)
    all_scores = np.concatenate(all_scores, axis=0)
    all_class_ids = np.concatenate(all_class_ids, axis=0)

    final_boxes = []
    final_scores = []
    final_classes = []

    for c in np.unique(all_class_ids):
        class_name = COCO_CLASSES[c] if c < len(COCO_CLASSES) else str(c)
        if filter_classes is not None and class_name not in filter_classes:
            continue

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


def run_live_pipeline(args):
    print("=" * 70)
    print(" AMD Kria KR260 — Real-Time YOLOv8n Camera Inference & Ethernet")
    print("=" * 70)
    print(f"• DPU XModel    : {args.xmodel}")
    print(f"• Camera Source : {args.camera}")
    print(f"• HTTP Stream   : http://0.0.0.0:{args.http_port}/ (View in Web Browser)")
    if args.udp_host:
        print(f"• UDP Telemetry : {args.udp_host}:{args.udp_port} (JSON Packets)")
    if args.filter:
        print(f"• Filter Target : {args.filter}")
    print("=" * 70)

    # 1. Setup UDP Socket if configured
    udp_socket = None
    if args.udp_host:
        udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if args.udp_host == "255.255.255.255" or args.udp_host.endswith(".255"):
            udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    # 2. Start HTTP Streaming Server in background thread
    http_thread = threading.Thread(
        target=start_http_server,
        args=("0.0.0.0", args.http_port),
        daemon=True
    )
    http_thread.start()
    print(f"✓ HTTP MJPEG Server running at http://0.0.0.0:{args.http_port}/video_feed")

    # 3. Setup VART Runner
    if not VART_AVAILABLE:
        print("[WARNING] vart/xir not found. Simulating camera pipeline...")
        dpu_runner = None
        input_ndim = (1, 640, 640, 3)
        in_scale = 1.0
        output_tensors = []
    else:
        graph = xir.Graph.deserialize(args.xmodel)
        root = graph.get_root_subgraph()
        subgraphs = [s for s in root.toposort_child_subgraph()
                     if s.has_attr("device") and s.get_attr("device").upper() == "DPU"]
        if not subgraphs:
            print("[ERROR] No DPU subgraph found in xmodel!")
            return
        dpu_runner = vart.Runner.create_runner(subgraphs[0], "run")
        input_tensors = dpu_runner.get_input_tensors()
        output_tensors = dpu_runner.get_output_tensors()

        input_ndim = tuple(input_tensors[0].dims)
        in_fixpos = input_tensors[0].get_attr("fix_point")
        in_scale = 2 ** in_fixpos
        print(f"• DPU Input shape: {input_ndim}, fix_point: {in_fixpos}")

    # 4. Open Camera
    print(f"• Connecting to camera source: {args.camera}...")
    cam = CameraReader(src=args.camera)

    ret = False
    test_frame = None
    for _ in range(30):
        ret, test_frame = cam.read()
        if ret and test_frame is not None:
            break
        time.sleep(0.2)

    if not ret or test_frame is None:
        print(f"[ERROR] Failed to read from camera source: {args.camera}")
        print("  • If using a USB camera: verify with 'v4l2-ctl --list-devices'")
        print("  • If streaming from laptop: ensure laptop_camera_streamer.py is running on your laptop")
        cam.release()
        return
    orig_h, orig_w = test_frame.shape[:2]
    print(f"✓ Camera source connected! Frame resolution: {orig_w}x{orig_h}")

    filter_set = set(args.filter.split(',')) if args.filter else None

    frame_count = 0
    t_start = time.time()
    fps = 0.0

    try:
        while True:
            t0 = time.time()
            ret, frame = cam.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame_count += 1

            # 1. Preprocessing (Standard VART-safe pattern)
            prep_img, scale, (nw, nh) = preprocess_image(frame, (input_ndim[1], input_ndim[2]))
            input_data = (prep_img * in_scale).astype(np.int8)[np.newaxis, ...]

            # 2. DPU Hardware Inference
            detected_items = []
            if dpu_runner is not None:
                output_data = [np.empty(tuple(out_tensor.dims), dtype=np.int8) for out_tensor in output_tensors]
                job_id = dpu_runner.execute_async([input_data], output_data)
                dpu_runner.wait(job_id)

                float_outputs = []
                for i, out_tensor in enumerate(output_tensors):
                    out_fixpos = out_tensor.get_attr("fix_point")
                    out_scale = 1.0 / (2 ** out_fixpos)
                    float_outputs.append(output_data[i].astype(np.float32) * out_scale)

                # 3. Fast Postprocessing (Static grids + logit filtering)
                boxes, scores, classes = postprocess_yolov8(
                    float_outputs, scale, (nw, nh), (orig_h, orig_w),
                    input_size=(input_ndim[1], input_ndim[2]),
                    conf_thresh=args.conf, nms_thresh=args.nms,
                    filter_classes=filter_set
                )
            else:
                boxes, scores, classes = np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)

            # --- Drawing Overlay & JSON Formatting ---
            for box, score, cls_id in zip(boxes, scores, classes):
                x1, y1, x2, y2 = box.astype(int)
                class_name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)

                color = (0, 255, 0) if class_name == "person" else (255, 128, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{class_name}: {score:.2f}"
                cv2.putText(frame, label, (x1, max(y1 - 6, 18)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                detected_items.append({
                    "class": class_name,
                    "confidence": round(float(score), 3),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)]
                })

            # Calculate FPS
            dt = time.time() - t0
            fps = 0.9 * fps + 0.1 * (1.0 / dt if dt > 0 else 0)

            # Overlay Status Banner
            cv2.putText(frame, f"Kria KR260 DPU B4096 | {fps:.1f} FPS | Detections: {len(detected_items)}",
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            # --- Broadcast JSON Telemetry over Ethernet (UDP) ---
            if udp_socket and args.udp_host:
                telemetry = {
                    "frame_id": frame_count,
                    "timestamp": round(time.time(), 3),
                    "fps": round(fps, 1),
                    "detections": detected_items
                }
                msg = json.dumps(telemetry).encode('utf-8')
                try:
                    udp_socket.sendto(msg, (args.udp_host, args.udp_port))
                except Exception:
                    pass

            # --- Update HTTP MJPEG Stream Buffer (Quality 60: 2x faster encode) ---
            ret_enc, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            if ret_enc:
                with stream_state.lock:
                    stream_state.latest_jpeg = jpeg.tobytes()
                    stream_state.fps = fps
                    stream_state.detection_count = len(detected_items)

            if frame_count % 60 == 0:
                print(f"[Status] Frame {frame_count:06d} | DPU Rate: {fps:.1f} FPS | Active Objects: {len(detected_items)}")

    except KeyboardInterrupt:
        print("\n[INFO] Stopping live pipeline...")
    finally:
        cam.release()
        if udp_socket:
            udp_socket.close()
        print("✓ Pipeline terminated cleanly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Camera YOLOv8n Inference with Ethernet Streaming")
    parser.add_argument('--camera', default="0",
                        help="Camera device index (/dev/video0 -> 0) or RTSP/file URI")
    parser.add_argument('--xmodel', default="models/yolov8n_kr260_leaky.xmodel",
                        help="Path to compiled DPU xmodel")
    parser.add_argument('--http_port', type=int, default=5000,
                        help="Ethernet HTTP web streaming port (default: 5000)")
    parser.add_argument('--udp_host', type=str, default=None,
                        help="Host IP to send UDP JSON telemetry packets (e.g., 192.168.1.100)")
    parser.add_argument('--udp_port', type=int, default=5005,
                        help="Target UDP port for telemetry (default: 5005)")
    parser.add_argument('--filter', type=str, default=None,
                        help="Comma-separated class names to detect (e.g. 'person' or 'person,car')")
    parser.add_argument('--conf', type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument('--nms', type=float, default=0.45,
                        help="NMS IoU threshold (default: 0.45)")

    args = parser.parse_args()
    run_live_pipeline(args)
