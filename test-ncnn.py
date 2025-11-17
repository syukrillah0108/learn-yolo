import ncnn
import cv2
import numpy as np

# Load model NCNN
net = ncnn.Net()
net.load_param("my_model/train/weights/best_ncnn_model/model.ncnn.param")
net.load_model("my_model/train/weights/best_ncnn_model/model.ncnn.bin")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize ke 640x640
    img = cv2.resize(frame, (640, 640))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_float = img_rgb.astype(np.float32) / 255.0

    # Buat Mat untuk NCNN
    mat_in = ncnn.Mat(img_float)
    ex = net.create_extractor()
    ex.input("images", mat_in)
    ret, mat_out = ex.extract("output0")

    print("Output shape:", mat_out.w, mat_out.h, mat_out.c)

    cv2.imshow("NCNN YOLO Test", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
