from ultralytics import YOLO
import os


def run_training():
    model = YOLO("yolov8n.pt")

    base_dir   = os.path.dirname(os.path.abspath(__file__))
    yaml_path  = os.path.join(base_dir, "database", "data.yaml")

    print(f"Bắt đầu huấn luyện với dữ liệu từ: {yaml_path}")

    model.train(
        data=yaml_path,
        epochs=70,
        imgsz=660,
        batch=19,
        project="runs/detect",
        name="drowsiness_custom",
        device="cpu",
        patience=15,
    )

    print("Hoàn tất huấn luyện! Bạn có thể tìm thấy file best.pt trong thư mục runs/detect/drowsiness_custom/weights/")


if __name__ == "__main__":
    run_training()
