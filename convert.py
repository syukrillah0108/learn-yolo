from ultralytics import YOLO

# load model hasil training
model = YOLO("my_model/train/weights/best.pt")

# export ke TFLite (int8 quantization bisa ditambahkan)
model.export(format="tflite")