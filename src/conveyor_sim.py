# src/conveyor_sim.py

import os
import time
import csv
import json
import cv2
import torch
import numpy as np
import onnxruntime as ort
from torchvision import transforms
from datetime import datetime

# Paths
ONNX_PATH = "models/resnet18_scrap.onnx"
CLASS_MAP_PATH = "models/class_names.json"
SAMPLE_DIR = r"C:\Users\ragul\OneDrive\Desktop\ML_TASK\data\sample_images"
RESULTS_CSV = "results/classification_log.csv"

# Preprocessing
IMG_SIZE = 224
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


def load_model():
    """Load ONNX runtime session"""
    return ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])


def preprocess_image(image_path):
    """Preprocess image for ONNX model"""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"❌ Could not read image {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = transform(img).unsqueeze(0)
    return tensor.numpy()


def predict(session, image_path, class_names):
    """Run inference and return prediction"""
    input_tensor = preprocess_image(image_path)
    outputs = session.run(["output"], {"input": input_tensor})
    probs = torch.softmax(torch.tensor(outputs[0]), dim=1).numpy()[0]
    top_idx = np.argmax(probs)
    return class_names[top_idx], float(probs[top_idx])


def conveyor_sim():
    # Load class names
    with open(CLASS_MAP_PATH, "r") as f:
        class_names = json.load(f)

    # Load model
    session = load_model()

    # Ensure results folder exists
    os.makedirs("results", exist_ok=True)

    # Open CSV for logging
    with open(RESULTS_CSV, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["timestamp", "image", "prediction", "confidence", "flag"])

        # Iterate through images
        for img_name in os.listdir(SAMPLE_DIR):
            img_path = os.path.join(SAMPLE_DIR, img_name)
            if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
                continue

            # Predict
            pred, conf = predict(session, img_path, class_names)

            # Flag if low confidence
            flag = "LOW_CONFIDENCE" if conf < 0.6 else "OK"

            # Log to console
            print(f"[{datetime.now()}] {img_name} -> {pred} ({conf*100:.2f}%) [{flag}]")

            # Write to CSV
            writer.writerow([datetime.now(), img_name, pred, f"{conf:.4f}", flag])

            # Simulate conveyor delay
            time.sleep(1)


if __name__ == "__main__":
    conveyor_sim()
