# src/convert_to_onnx.py

import torch
import torch.nn as nn
from torchvision import models
import json
import os

# Paths
MODEL_PATH = "models/resnet18_scrap.pth"
ONNX_PATH = "models/resnet18_scrap.onnx"
CLASS_MAP_PATH = "models/class_names.json"


def convert_model():
    # Ensure models directory exists
    os.makedirs("models", exist_ok=True)

    # Load class names
    if not os.path.exists(CLASS_MAP_PATH):
        raise FileNotFoundError(f"❌ Class mapping not found at {CLASS_MAP_PATH}")
    with open(CLASS_MAP_PATH, "r") as f:
        class_names = json.load(f)

    # Load ResNet18 architecture
    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))

    # Load trained weights
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"❌ Trained model not found at {MODEL_PATH}")
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    # Dummy input for ONNX export (batch_size=1, 3x224x224 image)
    dummy_input = torch.randn(1, 3, 224, 224)

    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        ONNX_PATH,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=11
    )

    print(f"✅ Model successfully converted to ONNX and saved at {ONNX_PATH}")


if __name__ == "__main__":
    convert_model()
