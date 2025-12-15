from ultralytics import YOLO
import os
import yaml

def train_vehicle_plate_model(dataset_root):
    """
    Train YOLOv8 model using your local dataset structure (vid-1, vid-2, vid-3)
    """
    # Prepare train and validation folders (you can change as needed)
    data_yaml = {
        # you can merge multiple folders with list syntax
        "train": [
            os.path.join(dataset_root, "vid-1"),
            os.path.join(dataset_root, "vid-2"),
            os.path.join(dataset_root, "vid-3")
        ],
        "val": os.path.join(dataset_root, "vid-1"),  # use one for validation
        "nc": 1,  # one class = number plate
        "names": ["number_plate"]
    }

    yaml_path = os.path.join(dataset_root, "data.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f)

    print(f"✅ Training using dataset: {dataset_root}")
    model = YOLO("yolov8n.pt")  # or yolov8m.pt for better accuracy
    model.train(
        data=yaml_path,
        epochs=40,
        imgsz=640,
        batch=8,
        name="vehicle_number_plate_yolo",
    )

if __name__ == "__main__":
    # 👇 Change to your dataset root path
    dataset_root = r"C:\Users\AIMS TECH\OneDrive\Desktop\Vehicle number plate detection\data"
    train_vehicle_plate_model(dataset_root)
