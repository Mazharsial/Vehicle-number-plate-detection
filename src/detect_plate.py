# src/detect_plate.py

import os
from ultralytics import YOLO
import numpy as np

class PlateDetector:
    def __init__(self, model_path="runs/detect/vehicle_number_plate_yolo/weights/best.pt"):
        """
        Initialize YOLOv8 model for vehicle number plate detection.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ Model not found at: {model_path}")
        self.model = YOLO(model_path)

    def detect(self, image_path, conf=0.15, iou=0.45):
        """
        Perform detection on a single image.
        Args:
            image_path (str): Path to the input image.
            conf (float): Confidence threshold.
            iou (float): IOU threshold for NMS.
        Returns:
            boxes (list[tuple]): Bounding box coordinates.
            results (ultralytics.engine.results.Results): YOLO prediction results.
        """
        results = self.model.predict(
            source=image_path,
            conf=conf,
            iou=iou,
            save=False,
            verbose=False
        )

        boxes = []
        if results and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()

        return boxes, results
