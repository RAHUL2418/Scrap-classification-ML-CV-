# Scrap Material Classification

## 1. Project Overview
This project is a mini scrap material classification pipeline. It classifies images into six scrap categories: `metal`, `plastic`, `paper`, `glass`, `cardboard`, and `trash`. The project also includes a **real-time conveyor simulation** to mimic material sorting.

The goal is to demonstrate:
- Data preprocessing & augmentation
- CNN-based model development using **ResNet18 + Transfer Learning**
- Lightweight deployment with **ONNX**
- Real-time simulation with logging and confidence-based alerts
- Bonus: Manual override & active learning for misclassifications

---

## 2. Folder Structure

scrap-classification/
├── src/
│ ├── train.py # Model training script
│ ├── convert_to_onnx.py # Convert PyTorch model to ONNX
│ ├── inference.py # ONNX inference engine
│ ├── conveyor_sim.py # Real-time simulation loop
│ └── utils.py # Utility functions
├── data/
│ ├── raw/ # Original dataset images
│ ├── processed/ # Preprocessed images (optional)
│ └── sample_images/ # Images for simulation
├── models/
│ ├── resnet18_scrap.pth # Trained PyTorch model
│ ├── resnet18_scrap.onnx # Converted ONNX model
│ └── class_names.json # Class mapping
├── results/
│ ├── classification_log.csv # Real-time predictions
│ ├── misclassified_log.csv # Misclassified images for active learning
│ ├── confusion_matrix.png # Model evaluation
│ └── training_history.png # Training curve
├── README.md
├── performance_report.md
└── requirements.txt


---

## 3. Dataset
- **Source:** [Kaggle Garbage Classification Dataset](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)  
- **Classes:** cardboard, glass, metal, paper, plastic, trash  
- **Images Location:** `data/raw/`  
- **Preprocessing & Augmentation:**
  - Resize to 224x224
  - Random horizontal flip
  - Random rotation ±10°
  - Color jitter (brightness, contrast, saturation, hue)
  - Convert to tensor & normalize using ImageNet mean & std

---

## 4. Environment Setup

1. Clone the repository:
```bash
git clone <repo_url>
cd scrap-classification

2. Create a virtual environment:

python -m venv .venv

3. Activate the environment:

.venv\Scripts\activate

4. Install dependencies:

pip install -r requirements.txt

5. Training the Model

Train the ResNet18 model using PyTorch:

python src/train.py

Trains the model on data/raw/

Saves the best model in models/resnet18_scrap.pth

Saves class mapping in models/class_names.json

Saves training curves in results/training_history.png

6. Convert Model to ONNX

After training, convert the PyTorch model to ONNX:

python src/convert_to_onnx.py

Saves ONNX model in models/resnet18_scrap.onnx

Enables lightweight inference for deployment

7. Run Real-Time Conveyor Simulation

Simulate a conveyor belt processing images from data/sample_images/:

python src/conveyor_sim.py


Predicts class & confidence for each image

Logs results in results/classification_log.csv

Flags low-confidence predictions

Supports manual override and logs misclassified images for active learning

8. Evaluate Model

Confusion matrix and classification report can be generated using evaluation scripts or in train.py after training.

Confusion matrix saved at results/confusion_matrix.png.

9. Bonus Features

Manual Override: Flag low-confidence predictions for human verification.

Active Learning: Misclassified images stored in results/misclassified_log.csv for retraining.

(Optional) Deploy ONNX model on Jetson Nano/Xavier for edge inference.

10. Key Takeaways

ResNet18 with transfer learning gives high accuracy (~95%) across all scrap classes.

Data augmentation improves generalization.

Lightweight deployment via ONNX ensures fast inference.

Real-time simulation validates the end-to-end pipeline.

Bonus features (manual override + active learning) make the system more robust for practical deployment.

11. References

PyTorch ResNet18 Documentation

Kaggle Garbage Classification Dataset


---
