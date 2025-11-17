from ultralytics import YOLO
import cv2
import numpy as np
import requests
import time

# =========================================
# 1️⃣ Load model hasil training
# =========================================
model = YOLO("runs/detect/train/weights/best.pt")

# =========================================
# 2️⃣ URL MJPEG Streamer SNAPSHOT
# =========================================
# Contoh URL: http://192.168.1.10:8080/?action=snapshot
MJPEG_URL = "http://localhost:8080/?action=snapshot"

# =========================================
# 3️⃣ Loop utama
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
        results = model.predict(frame, conf=0.5, verbose=False)

        # Gambar hasil deteksi di frame
        annotated_frame = results[0].plot()

        # Hitung FPS
        fps = 1 / (time.time() - start_time)
        cv2.putText(
            annotated_frame, f"FPS: {fps:.2f}", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )

        # Tampilkan hasil
        cv2.imshow("YOLO MJPEG Detection", annotated_frame)

        # Tekan Q untuk keluar
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    except Exception as e:
        print("[ERROR]", e)
        time.sleep(0.5)

cap.release()
cv2.destroyAllWindows()
