# Scrap Material Classification - Performance Report

## 1. Objective
Build a mini classification pipeline to classify scrap materials (metal, plastic, paper, glass, cardboard, trash) from images and simulate a real-time conveyor system. The project covers dataset preparation, model training, lightweight deployment, and a simulated real-time loop.


## 2. Dataset
- **Dataset:** Kaggle Garbage Classification Dataset  
- **Classes:** cardboard, glass, metal, paper, plastic, trash (6 classes)  
- **Location:** `data/raw/`  
- **Preprocessing & Augmentation:**
  - Resize images to 224x224
  - Random horizontal flip
  - Random rotation ±10 degrees
  - Color jitter (brightness, contrast, saturation, hue)
  - Convert to tensor & normalize using ImageNet mean & std


## 3. Model
- **Architecture:** ResNet18 (CNN-based)  
- **Transfer Learning:** Pretrained on ImageNet, final FC layer replaced to match 6 classes  
- **Training Parameters:**  
  - Epochs: 10  
  - Batch Size: 32  
  - Optimizer: Adam (LR=0.001)  
  - Validation Split: 20%  


## 4. Model Performance
### Classification Report
| Class       | Precision | Recall | F1-score | Support |
|-------------|-----------|--------|----------|--------|
| cardboard   | 0.96      | 0.94   | 0.95     | 78     |
| glass       | 0.93      | 0.98   | 0.95     | 97     |
| metal       | 0.93      | 0.96   | 0.94     | 92     |
| paper       | 0.96      | 0.97   | 0.97     | 109    |
| plastic     | 0.98      | 0.93   | 0.96     | 103    |
| trash       | 0.92      | 0.85   | 0.88     | 26     |
| **Accuracy** | **0.95** | -      | -        | 505    |
**Macro Avg:** Precision=0.95, Recall=0.94, F1-score=0.94  
**Weighted Avg:** Precision=0.95, Recall=0.95, F1-score=0.95
### Confusion Matrix
![Confusion Matrix](results/confusion_matrix.png)
**Observations:**
- Most classes are predicted correctly.  
- Minor confusion occurs with **trash**, due to fewer samples.  
- Overall high accuracy (95%) and balanced performance across classes.
### Training Curve
![Training & Validation Loss](results/training_history.png)
**Observations:**
- Training and validation loss decrease consistently.  
- No significant overfitting observed.


## 5. Deployment & Simulation
- Model converted to **ONNX** for lightweight inference.  
- Real-time simulation loop (`conveyor_sim.py`) processes images from `data/sample_images/`:
  - Predicts class + confidence
  - Logs results in `results/classification_log.csv`
  - Flags low-confidence predictions
  - Supports **manual override** for bonus points
  - Misclassified images logged for active learning


**Sample Log:**

metal19.jpg -> metal (99.90%) [OK]
plastic21.jpg -> plastic (99.84%) [OK]
trash12.jpg -> trash (85.00%) [LOW CONFIDENCE - Manual Override Required]

## 6. Key Takeaways
- ResNet18 + Transfer Learning works well for scrap material classification.  
- Data augmentation improves generalization.  
- Lightweight deployment via ONNX ensures fast inference.  
- Manual override + active learning supports continuous improvement.  
- The system is ready for **real-time conveyor simulation**.

## 7. Folder Structure

scrap-classification/
├── src/
│ ├── train.py
│ ├── convert_to_onnx.py
│ ├── inference.py
│ ├── conveyor_sim.py
│ └── utils.py
├── data/
│ ├── raw/
│ ├── processed/
│ └── sample_images/
├── models/
│ ├── resnet18_scrap.pth
│ ├── resnet18_scrap.onnx
│ └── class_names.json
├── results/
│ ├── classification_log.csv
│ ├── misclassified_log.csv
│ ├── confusion_matrix.png
│ └── training_history.png
├── README.md
├── performance_report.md
└── requirements.txt

