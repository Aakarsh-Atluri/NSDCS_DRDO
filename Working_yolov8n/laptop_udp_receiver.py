#!/usr/bin/env python3
"""
Laptop Fast UDP Video Receiver for AMD Kria KR260.
Receives annotated YOLOv8n video frames streamed directly over Gigabit Ethernet and displays them with OpenCV.
"""

import socket
import cv2
import numpy as np
import time

LISTEN_IP = "0.0.0.0"
LISTEN_PORT = 5005

def main():
    print("=" * 65)
    print(" Laptop Direct UDP Receiver for AMD Kria KR260 YOLOv8")
    print(f" Listening on UDP port: {LISTEN_PORT}")
    print("=" * 65)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((LISTEN_IP, LISTEN_PORT))
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)

    window_name = "AMD Kria KR260 - YOLOv8n Live DPU Output"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    chunks = {}
    last_frame_id = -1
    frame_count = 0
    t0 = time.time()

    print("[*] Waiting for video packets from KR260... (Press 'q' to quit)")

    try:
        while True:
            packet, addr = sock.recvfrom(65535)
            if len(packet) < 15:
                continue

            # Header format: "{frame_idx:08d}_{chunk_idx:02d}_{num_chunks:02d}_"
            header = packet[:15].decode('utf-8', errors='ignore')
            parts = header.split('_')
            if len(parts) < 3:
                continue

            frame_id = int(parts[0])
            chunk_idx = int(parts[1])
            num_chunks = int(parts[2])
            data = packet[15:]

            if frame_id not in chunks:
                chunks[frame_id] = {}
            chunks[frame_id][chunk_idx] = data

            # Clean old frames
            if len(chunks) > 5:
                oldest = min(chunks.keys())
                del chunks[oldest]

            if len(chunks[frame_id]) == num_chunks:
                # Assemble frame
                full_bytes = b"".join([chunks[frame_id][i] for i in range(num_chunks)])
                del chunks[frame_id]

                np_arr = np.frombuffer(full_bytes, dtype=np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                if frame is not None:
                    frame_count += 1
                    cv2.imshow(window_name, frame)
                    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                        break

                    if frame_count % 90 == 0:
                        fps = frame_count / (time.time() - t0)
                        print(f"[*] Displaying at {fps:.1f} FPS")

    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        cv2.destroyAllWindows()
        print("[OK] Receiver closed.")

if __name__ == "__main__":
    main()
