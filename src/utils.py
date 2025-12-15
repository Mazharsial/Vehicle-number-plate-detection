import cv2
import os

def crop_plate(image_path, boxes, output_dir="outputs/crops/"):
    """
    Crop detected number plate regions from an image.
    Args:
        image_path (str): Path to source image.
        boxes (list): List of bounding boxes from YOLO.
        output_dir (str): Directory to save cropped images.
    Returns:
        list: Paths to cropped plate images.
    """
    os.makedirs(output_dir, exist_ok=True)
    image = cv2.imread(image_path)
    cropped_images = []

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        crop = image[y1:y2, x1:x2]
        crop_path = os.path.join(output_dir, f"plate_{i+1}.jpg")
        cv2.imwrite(crop_path, crop)
        cropped_images.append(crop_path)

    return cropped_images
