#!/usr/bin/env python3
"""
Laptop Webcam Streamer for AMD Kria KR260.
Captures video from the laptop's built-in webcam and streams it over the network
(HTTP MJPEG) so the Kria KR260 can ingest it as a live camera source and run DPU inference.
"""

import sys
import os
import time
import socket
import argparse
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
import cv2
import numpy as np

# Global buffer for latest JPEG frame
class StreamBuffer:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_jpeg = None
        self.active = True

stream_buf = StreamBuffer()


class MJPEGStreamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/video_feed':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-cache, private')
            self.send_header('Pragma', 'no-cache')
            self.end_headers()
            try:
                while stream_buf.active:
                    with stream_buf.lock:
                        jpeg_bytes = stream_buf.latest_jpeg
                    if jpeg_bytes is not None:
                        self.wfile.write(b'--frame\r\n')
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Content-Length', str(len(jpeg_bytes)))
                        self.end_headers()
                        self.wfile.write(jpeg_bytes)
                        self.wfile.write(b'\r\n')
                    time.sleep(0.02)  # ~50 FPS cap
            except (BrokenPipeError, ConnectionResetError):
                pass
        elif self.path in ('/', '/index.html'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            html = """
            <!DOCTYPE html>
            <html>
            <head><title>Laptop Camera Source</title></head>
            <body style="background:#111;color:#fff;text-align:center;font-family:sans-serif;">
                <h3>Streaming Laptop Webcam to AMD Kria KR260</h3>
                <img src="/video_feed" style="max-width:80%;border:2px solid #00d2ff;border-radius:8px;"/>
            </body>
            </html>
            """
            self.wfile.write(html.encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        return  # Suppress HTTP console logs


def get_all_local_ips():
    """Returns all IPv4 addresses on this machine."""
    ip_list = []
    try:
        hostname = socket.gethostname()
        for ip in socket.gethostbyname_ex(hostname)[2]:
            if not ip.startswith("127."):
                ip_list.append(ip)
    except Exception:
        pass
    if not ip_list:
        ip_list.append("127.0.0.1")
    return list(dict.fromkeys(ip_list))


def run_streamer():
    parser = argparse.ArgumentParser(description="Laptop Webcam Streamer for Kria KR260")
    parser.add_argument('--camera', type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument('--port', type=int, default=8080, help="HTTP stream port (default: 8080)")
    parser.add_argument('--width', type=int, default=640, help="Camera width (default: 640)")
    parser.add_argument('--height', type=int, default=480, help="Camera height (default: 480)")
    parser.add_argument('--quality', type=int, default=75, help="JPEG compression quality (1-100, default: 75)")
    parser.add_argument('--no-preview', action='store_true', help="Disable local preview window")
    args = parser.parse_args()

    local_ips = get_all_local_ips()

    print("=" * 70)
    print(" Laptop Camera Streamer -> AMD Kria KR260 YOLOv8 DPU")
    print("=" * 70)
    print(f"* Webcam Device  : {args.camera}")
    print(f"* Resolution     : {args.width}x{args.height}")
    print(f"* HTTP Port      : {args.port}")
    print("\n>>> Stream URLs for your Kria KR260 board:")
    for ip in local_ips:
        print(f"    http://{ip}:{args.port}/video_feed")
    print("=" * 70)

    # 1. Start HTTP Server
    server = HTTPServer(('0.0.0.0', args.port), MJPEGStreamHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    # 2. Open Laptop Webcam
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Could not open webcam at index {args.camera}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    window_name = "Laptop Camera Source (Press 'q' to Quit)"
    if not args.no_preview:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("[OK] Webcam connected and streaming live! Press 'q' to exit.\n")

    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), args.quality]
    frame_count = 0
    t0 = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame_count += 1

            # Encode frame to JPEG
            ret_enc, jpeg = cv2.imencode('.jpg', frame, encode_param)
            if ret_enc:
                with stream_buf.lock:
                    stream_buf.latest_jpeg = jpeg.tobytes()

            if not args.no_preview:
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    print("\n[INFO] 'q' pressed. Closing camera...")
                    break

            if frame_count % 90 == 0:
                elapsed = time.time() - t0
                fps = frame_count / elapsed if elapsed > 0 else 0
                print(f"[*] Streamed {frame_count:05d} frames | Rate: {fps:.1f} FPS")

    except KeyboardInterrupt:
        print("\n[INFO] Stopping streamer...")
    finally:
        stream_buf.active = False
        cap.release()
        cv2.destroyAllWindows()
        server.shutdown()
        print("[OK] Streamer stopped cleanly.")


if __name__ == '__main__':
    run_streamer()
