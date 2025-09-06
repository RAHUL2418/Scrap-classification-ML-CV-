# src/inference.py

import onnxruntime as ort
import numpy as np
import json
import cv2
import torch
from torchvision import transforms

# Paths
ONNX_PATH = "models/resnet18_scrap.onnx"
CLASS_MAP_PATH = "models/class_names.json"

# Preprocessing pipeline (same as training)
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
    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    return session


def preprocess_image(image_path):
    """Preprocess input image for ONNX model"""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"❌ Could not read image {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = transform(img).unsqueeze(0)  # Add batch dimension
    return tensor.numpy()


def predict(image_path):
    """Run inference on a single image"""
    # Load class names
    with open(CLASS_MAP_PATH, "r") as f:
        class_names = json.load(f)

    # Load ONNX model
    session = load_model()

    # Preprocess image
    input_tensor = preprocess_image(image_path)

    # Run inference
    outputs = session.run(["output"], {"input": input_tensor})
    probs = torch.softmax(torch.tensor(outputs[0]), dim=1).numpy()[0]

    # Get top prediction
    top_idx = np.argmax(probs)
    predicted_class = class_names[top_idx]
    confidence = probs[top_idx]

    print(f"✅ Predicted: {predicted_class} ({confidence*100:.2f}%)")
    return predicted_class, confidence


if __name__ == "__main__":
    # Example usage with one test image
    test_image = r"C:\Users\ragul\OneDrive\Desktop\ML_TASK\data\sample_images\plastic21.jpg"  # Put a sample image here
    predict(test_image)
