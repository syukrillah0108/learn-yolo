import cv2
import numpy as np
import tensorflow as tf
import time

Classes = ["glioma", "meningioma", "notumor", "pituitary"]

interpreter = tf.lite.Interpreter(model_path="tumor_float32.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Gunakan OBS Virtual Camera
cap = cv2.VideoCapture("/dev/video5")

def get_frame():
    ret, frame = cap.read()
    if not ret:
        print("⚠️  Tidak bisa membaca frame dari OBS Virtual Camera")
        return None
    return frame

def predict(frame, conf_threshold=0.5):
    img = cv2.resize(frame, (320, 320))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.expand_dims(img, axis=0).astype(np.float32) / 255.0

    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()

    output_data = interpreter.get_tensor(output_details[0]['index'])[0]

    detections = []
    for det in output_data:
        if len(det) < 6:
            continue
        x, y, w, h, conf, cls_id = det[:6]
        if conf > conf_threshold:
            cls_id = int(cls_id)
            label = Classes[cls_id] if cls_id < len(Classes) else f"class_{cls_id}"
            detections.append((label, float(conf)))

    if len(detections) == 0:
        return "no_object", 0.0

    detections.sort(key=lambda x: x[1], reverse=True)
    return detections[0]

print("🚀 Mulai deteksi dari OBS Virtual Camera")

try:
    while True:
        frame = get_frame()
        if frame is None:
            time.sleep(1)
            continue

        label, conf = predict(frame)
        print(f"📦 Deteksi: {label} ({conf:.2f})")

        time.sleep(0.2)
except KeyboardInterrupt:
    print("\n🛑 Dihentikan oleh user")
finally:
    cap.release()
    cv2.destroyAllWindows()
