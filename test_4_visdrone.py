import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from ultralytics import YOLO

# Load the Hugging Face weights directly so the script only depends on ultralytics.
model = YOLO(r"runs\detect_yolov8m\train-4\weights\best.pt")

image = r"D:\dataset_VisDrone2019\images\val\0000001_03999_d_0000007.jpg"

results = model.predict(
    source=image,
    conf=0.25,
    iou=0.45,
    agnostic_nms=False,
    max_det=1000,
    imgsz=640
)

print(results[0].boxes)
render = results[0].plot(pil=True)
render.show()
