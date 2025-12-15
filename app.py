# app.py

import streamlit as st
from PIL import Image
import cv2
import os
import numpy as np
from src.detect_plate import PlateDetector
from src.extract_text import extract_text

st.set_page_config(page_title="Vehicle Number Plate Detection", layout="wide")
st.title("🚘 Vehicle Number Plate Detection & Recognition")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Save uploaded image temporarily
    os.makedirs("temp_images", exist_ok=True)
    img_path = os.path.join("temp_images", uploaded_file.name)
    image = Image.open(uploaded_file).convert("RGB")
    image.save(img_path)

    st.image(image, caption="📸 Uploaded Image", use_container_width=True)

    # Initialize YOLO detector
    st.info("🔍 Loading YOLO model...")
    detector = PlateDetector("runs/detect/vehicle_number_plate_yolo/weights/best.pt")

    # Perform detection
    st.info("🧠 Detecting number plates...")
    boxes, results = detector.detect(img_path, conf=0.15)
    st.write("Detection boxes:", boxes)

    # Display annotated YOLO output
    annotated_img = results[0].plot()  # Draw bounding boxes on image
    st.image(annotated_img, caption="🧾 YOLO Detections", use_container_width=True)

    # Check detections
    if boxes is None or (isinstance(boxes, np.ndarray) and boxes.size == 0) or len(boxes) == 0:
        st.warning("⚠️ No number plate detected. Try another image or adjust the confidence.")
    else:
        img = cv2.imread(img_path)

        st.subheader("🔠 Extracted Plates and Text:")
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            crop = img[int(y1):int(y2), int(x1):int(x2)]

            try:
                text = extract_text(crop)
            except Exception as e:
                st.error(f"OCR error: {e}")
                text = ""

            col1, col2 = st.columns([1, 2])
            with col1:
                st.image(crop, caption=f"Detected Plate {i+1}")
            with col2:
                st.success(f"Extracted Text: `{text}`")

    st.success("✅ Detection complete!")
