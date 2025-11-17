from ultralytics import YOLO
import cv2
import numpy as np
import requests
import time

# =========================================
# 1️⃣ Load model hasil training
# =========================================
model = YOLO("my_model/train/weights/best.pt")

# =========================================
# 2️⃣ URL MJPEG Streamer SNAPSHOT
# =========================================
# Contoh URL: http://192.168.1.10:8080/?action=snapshot
MJPEG_URL = "http://localhost:8080/?action=snapshot"

# =========================================
# 3️⃣ Loop utama (tanpa GUI)
# =========================================
while True:
    start_time = time.time()

    try:
        # Ambil snapshot dari MJPEG Streamer
        response = requests.get(MJPEG_URL, timeout=5)
        img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if frame is None:
            print("[WARN] Gagal memuat frame dari MJPEG")
            continue

        # Jalankan deteksi YOLO
        results = model.predict(frame, conf=0.5, verbose=False)[0]

        # =====================================
        # Print hasil deteksi ke terminal
        # =====================================
        if len(results.boxes) > 0:
            print("\n=== DETEKSI OBJEK TERDETEKSI ===")
            for box in results.boxes:
                cls_id = int(box.cls)
                conf = float(box.conf)
                label = model.names[cls_id]
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                print(f"{label:<10} ({conf:.2f}) -> [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")
        else:
            print("Tidak ada deteksi")

        # Hitung FPS
        fps = 1 / (time.time() - start_time)
        print(f"FPS: {fps:.2f}")

    except Exception as e:
        print("[ERROR]", e)
        time.sleep(1)
    time.sleep(1)
