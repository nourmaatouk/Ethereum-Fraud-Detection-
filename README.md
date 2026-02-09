# 🔐 Ethereum Fraud Detection using Deep Learning

A deep learning-based fraud detection system for Ethereum transactions using Multi-Layer Perceptron (MLP) neural networks. This project achieves **94.1% accuracy** with **82.6% fraud recall** and **90% precision**, making it suitable for real-world deployment.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📊 Project Overview

This project implements a sophisticated fraud detection system for Ethereum blockchain transactions. Using a deep neural network with advanced regularization techniques, the model identifies fraudulent transactions with high accuracy while minimizing false positives.

### Key Features

- ✅ **94.1% Overall Accuracy**
- ✅ **90% Precision** (low false alarm rate)
- ✅ **82.6% Recall** (catches most fraud)
- ✅ **ROC-AUC: 0.9535** (excellent discrimination)
- ✅ **PR-AUC: 0.8703** (strong performance on imbalanced data)
- ✅ Automated threshold optimization for best F1-score
- ✅ Comprehensive visualizations and metrics
- ✅ Production-ready model architecture

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- pip package manager
- Virtual environment (recommended)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/ethereum-fraud-detection.git
cd ethereum-fraud-detection
```

2. **Create and activate virtual environment**
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/Mac
python3 -m venv .venv
source .venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Usage

**Train the model:**
```bash
python train.py
```

This will:
- Load and preprocess the dataset
- Train the deep learning model
- Generate performance visualizations
- Save the best model as `best_fraud_model.keras`
- Output detailed metrics and confusion matrix

**Output files:**
- `best_fraud_model.keras` - Trained model
- `training_history.png` - Training metrics visualization
- `confusion_matrix_metrics.png` - Evaluation results

---

## 📁 Project Structure

```
ethereum-fraud/
├── data/
│   └── transaction_dataset.csv       # Ethereum transaction dataset
├── train.py                          # Main training script
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation
├── best_fraud_model.keras           # Trained model (generated)
├── training_history.png             # Training plots (generated)
└── confusion_matrix_metrics.png     # Evaluation plots (generated)
```

---

## 🧠 Model Architecture

### Deep Multi-Layer Perceptron (MLP)

The model uses a deep neural network with the following architecture:

```
Input Layer (Features)
    ↓
Dense(512) + BatchNorm + ReLU + Dropout(0.5)
    ↓
Dense(256) + BatchNorm + ReLU + Dropout(0.4)
    ↓
Dense(128) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Dense(64) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Dense(1) + Sigmoid → Fraud Probability
```

### Key Techniques

1. **Regularization**
   - L2 weight regularization (1e-4)
   - Dropout layers (0.5 → 0.4 → 0.3 → 0.3)
   - Batch normalization

2. **Class Imbalance Handling**
   - Balanced class weights
   - 1.5x boost for fraud class
   - Optimized decision threshold (0.76)

3. **Training Optimization**
   - Adam optimizer with gradient clipping
   - Learning rate scheduling (ReduceLROnPlateau)
   - Early stopping (patience=10)
   - Binary cross-entropy loss

4. **Data Preprocessing**
   - One-hot encoding for categorical features
   - Standard scaling (mean=0, std=1)
   - Zero-variance feature removal
   - Stratified train/validation split (80/20)

---

## 📈 Results

### Performance Metrics

| Metric | Value |
|--------|-------|
| **Accuracy** | 94.11% |
| **Precision (Fraud)** | 90.00% |
| **Recall (Fraud)** | 82.57% |
| **F1-Score (Fraud)** | 0.8612 |
| **ROC-AUC** | 0.9535 |
| **PR-AUC** | 0.8703 |

### Confusion Matrix

```
                 Predicted
                Normal   Fraud
Actual Normal    1493      40    (97.4% correct)
Actual Fraud       76     360    (82.6% correct)
```

### Key Insights

- **Only 40 false alarms** out of 1,533 legitimate transactions (2.6%)
- **Caught 360 out of 436 frauds** (82.6% recall)
- **When flagged as fraud, 90% are actually fraudulent** (high precision)
- **Optimal threshold: 0.76** (vs. default 0.5)

### Training Visualizations

The model generates comprehensive visualizations:

1. **Training History** (`training_history.png`)
   - Loss progression
   - Precision/Recall over epochs
   - ROC-AUC and PR-AUC trends
   - Learning rate schedule

2. **Evaluation Metrics** (`confusion_matrix_metrics.png`)
   - Confusion matrix heatmap
   - Per-class performance comparison

---

## 📊 Dataset

The dataset contains Ethereum account transactions with the following characteristics:

- **Total Samples**: ~9,845 transactions
- **Features**: ~50 features including:
  - Transaction counts (sent/received)
  - Ether balance and transaction volumes
  - Time-based features (min, max, avg intervals)
  - ERC20 token interactions
  - Unique addresses interacted with
- **Target Variable**: `FLAG` (0 = Normal, 1 = Fraud)
- **Class Distribution**: ~78% Normal, ~22% Fraud (imbalanced)

### Feature Categories

1. **Transaction Metrics**: Total transactions, sent/received counts
2. **Financial Metrics**: Ether balance, total value sent/received
3. **Temporal Patterns**: Time intervals between transactions
4. **Network Behavior**: Unique addresses, ERC20 token usage
5. **Statistical Features**: Min, max, average values

---

## 🔧 Configuration

### Hyperparameters

```python
# Model Architecture
LAYERS = [512, 256, 128, 64]
DROPOUT_RATES = [0.5, 0.4, 0.3, 0.3]
L2_REGULARIZATION = 1e-4

# Training
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
OPTIMIZER = "Adam"
GRADIENT_CLIPPING = 1.0

# Class Weights
FRAUD_WEIGHT_BOOST = 1.5

# Callbacks
EARLY_STOPPING_PATIENCE = 10
LR_REDUCTION_PATIENCE = 4
LR_REDUCTION_FACTOR = 0.5
```

### Modifying Parameters

Edit these values in `train.py` to experiment with different configurations:

```python
# Example: Change architecture
x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4))

# Example: Adjust class weights
class_weights = {0: weights[0], 1: weights[1] * 2.0}  # Increase to 2.0

# Example: Change batch size
model.fit(X_train, y_train, batch_size=128, ...)  # Larger batch
```

---

## 📦 Dependencies

```
numpy>=1.21.0
pandas>=1.3.0
tensorflow>=2.10.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## 🎯 Use Cases

This fraud detection system can be applied to:

1. **Real-time Transaction Monitoring**
   - Flag suspicious transactions before processing
   - Automated fraud alerts

2. **Batch Analysis**
   - Retroactive fraud detection
   - Pattern analysis and reporting

3. **Risk Scoring**
   - Assign fraud probability scores
   - Tiered verification based on risk level

4. **Research & Development**
   - Benchmark for fraud detection algorithms
   - Dataset for deep learning experiments

---

## 🔮 Future Improvements

- [ ] Add LSTM/GRU layers for temporal pattern detection
- [ ] Implement SMOTE for better class balance
- [ ] Add explainability features (SHAP, LIME)
- [ ] Create REST API for model deployment
- [ ] Add real-time inference pipeline
- [ ] Implement ensemble methods (stacking, boosting)
- [ ] Add hyperparameter tuning (Optuna, Ray Tune)
- [ ] Create web dashboard for monitoring

---

## 📝 Model Deployment

### Loading the Trained Model

```python
import tensorflow as tf
import numpy as np

# Load model
model = tf.keras.models.load_model('best_fraud_model.keras')

# Make predictions
def predict_fraud(features):
    """
    Predict fraud probability for new transactions
    
    Args:
        features: Preprocessed feature array (scaled)
    
    Returns:
        Fraud probability (0-1)
    """
    prob = model.predict(features, verbose=0).ravel()
    return prob

# Example usage
optimal_threshold = 0.76
fraud_prob = predict_fraud(new_transaction_features)

if fraud_prob >= optimal_threshold:
    print(f"⚠️ FRAUD DETECTED (probability: {fraud_prob:.2%})")
else:
    print(f"✓ Transaction appears legitimate (probability: {fraud_prob:.2%})")
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- Email: your.email@example.com

---

## 🙏 Acknowledgments

- Dataset source: [Ethereum Fraud Detection Dataset](https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset)
- TensorFlow and Keras teams for the excellent deep learning framework
- Scikit-learn for preprocessing and evaluation tools

---

## 📞 Support

If you have any questions or issues, please open an issue on GitHub or contact the author.

---

## ⭐ Star History

If you find this project useful, please consider giving it a star! ⭐

---

**Built with ❤️ using TensorFlow and Python**
