# Liquidity Gap Detector 💹

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-2.3+-black.svg)](https://flask.palletsprojects.com/)

<div align="center">

[Liquidity Gap Detection]

**A real-time machine learning system for detecting liquidity gaps in financial orderbook data using multiple neural network architectures and intelligent model routing.**

[Features](#features) • [Installation](#installation) • [Usage](#usage) • [Models](#models) • [API](#api) • [Contributing](#contributing)

</div>

## 🚀 Overview

This project implements an advanced **liquidity gap detection system** that combines:

- **Multiple ML Models**: RNN, LSTM, CNN-LSTM Hybrid, and Temporal Convolutional Networks (TCN)
- **Intelligent Routing**: Automatically selects the best model based on market conditions
- **Real-time Web Dashboard**: Interactive interface for monitoring and detection
- **Rule-based Fallback**: Combines AI predictions with traditional financial indicators

The system analyzes orderbook data to identify periods of **low liquidity (liquidity gaps)** that could impact trading strategies.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧠 **Multi-Model Architecture** | Four different neural network models trained for liquidity detection |
| 📊 **Spectral Analysis** | Market regime detection using frequency domain analysis |
| 🎯 **Dynamic Model Selection** | Intelligent router chooses optimal model based on current market conditions |
| 🌐 **Web Dashboard** | Real-time monitoring with Bootstrap UI |
| 🔌 **REST API** | Full API for integration with trading systems |
| 📈 **Historical Analysis** | Detection history and model comparison tools |
| ✅ **Rule-Based Validation** | Combines ML predictions with traditional spread/depth analysis |

---

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- PyTorch with CUDA support (recommended)
- Flask
- Required libraries (see `requirements.txt`)

### Quick Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/liquidity-gap-detector.git
cd liquidity-gap-detector

# Install dependencies
pip install -r requirements.txt

# Run the application
python app.py

# Or directly
python -m flask run

# Access the dashboard
# Open http://localhost:5000 in your browser
```

### Dependencies
```txt
flask==2.3.3
torch==2.0.1
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
plotly==5.15.0
dash==2.14.0
python-socketio==5.9.0
```

---

## 📊 Usage

### Web Dashboard
- **Detect Now**: Run a single detection on random sample data
- **Auto Detect**: Continuous detection every 2 seconds
- **Compare Models**: See predictions from all four models simultaneously
- **Recent Detections**: View history of recent gap detections

### API Usage

```python
import requests

# Detect Liquidity Gap
response = requests.post('http://localhost:5000/detect')
print(response.json())

# Get System Status
status = requests.get('http://localhost:5000/status')

# Compare All Models
comparison = requests.get('http://localhost:5000/compare')

# Clear Data Buffer
requests.get('http://localhost:5000/clear')
```

---

## 🤖 Models

| Model | Architecture | Best For |
|-------|--------------|----------|
| **Enhanced RNN** | Bidirectional GRU with attention mechanism | Volatile trending markets |
| **Enhanced LSTM** | Bidirectional LSTM with attention | High volatility periods |
| **CNN-LSTM Hybrid** | Multi-scale CNN with CBAM attention + LSTM | Noisy market conditions |
| **Temporal CNN (TCN)** | Dilated convolutions for long-range dependencies | Normal/stable market conditions |

### Model Performance Comparison
```python
# Example model comparison output
{
    "rnn": {"accuracy": 0.92, "precision": 0.89, "recall": 0.91},
    "lstm": {"accuracy": 0.94, "precision": 0.92, "recall": 0.93},
    "cnn_lstm": {"accuracy": 0.95, "precision": 0.93, "recall": 0.94},
    "tcn": {"accuracy": 0.96, "precision": 0.94, "recall": 0.95}
}
```

---

## 🏗️ Project Structure

```
liquidity-gap-detector/
├── app.py                    # Main Flask application
├── spectral_router.py        # Intelligent model router
├── models/                   # Neural network models
│   ├── rnn_model.py
│   ├── lstm_model.py
│   ├── cnn_lstm_model.py
│   └── tcn_model.py
├── static/                   # Web assets
│   ├── css/
│   └── js/
├── templates/               # HTML templates
├── data/                    # Sample data and models
├── requirements.txt         # Dependencies
├── prototype-pipeline.ipynb # Training pipeline
└── README.md               # This file
```

---

## 📋 API Endpoints

| Endpoint | Method | Description | Example Response |
|----------|---------|-------------|------------------|
| `/` | GET | Web dashboard | HTML page |
| `/detect` | POST | Run liquidity detection | `{"gap_detected": true, "confidence": 0.95}` |
| `/status` | GET | System status and statistics | `{"models_loaded": 4, "detections": 150}` |
| `/compare` | GET | Compare all model predictions | JSON comparison |
| `/history` | GET | Get detection history | List of detections |
| `/clear` | GET | Reset data buffer and counters | `{"status": "cleared"}` |

---

## 🔧 Configuration

Key parameters in `app.py`:

```python
# Model configuration
sequence_length = 15           # Time steps for model input
event_threshold = 0.9976       # Probability threshold for gap detection
auto_detect_interval = 2       # Seconds between auto-detections

# Model hyperparameters (defined in spectral_router.py)
model_configs = {
    "rnn": {"hidden_units": 128, "layers": 2, "dropout": 0.4},
    "lstm": {"hidden_units": 128, "layers": 2, "dropout": 0.4},
    "cnn_lstm": {"filters": 64, "lstm_units": 128},
    "tcn": {"channels": 128, "kernel_size": 3}
}
```

---

## 📈 Training

Use `prototype-pipeline.ipynb` to:

1. **Load and preprocess** orderbook data
2. **Train models** on historical data
3. **Evaluate performance** with comprehensive metrics
4. **Save trained models** for deployment

### Data Format
Expected CSV columns:
```csv
timestamp,bid_price_1,ask_price_1,bid_vol_1,ask_vol_1,...
2024-01-01 00:00:00,100.50,100.55,1000,500,...
```

### Training Command
```bash
python train_models.py --epochs 100 --batch_size 32 --data_path ./data/orderbook.csv
```

---

## 🤝 Contributing

We welcome contributions! Here's how:

1. **Fork** the repository
2. **Create a feature branch**: `git checkout -b feature/AmazingFeature`
3. **Commit your changes**: `git commit -m 'Add AmazingFeature'`
4. **Push to the branch**: `git push origin feature/AmazingFeature`
5. **Open a Pull Request**

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Format code
black .
```

---

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---

## ⚠️ Disclaimer

> **Important**: This is a research/demo project for **educational purposes**. Not intended for production trading without extensive testing and validation. Always consult with financial professionals before using in real trading scenarios.

---

## 📞 Support

For questions or issues:

1. Check the code comments in `app.py` and `spectral_router.py`
2. Review the training notebook for model details
3. Ensure all dependencies are properly installed

### Built With
<p align="left">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" height="25">
  <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white" height="25">
  <img src="https://img.shields.io/badge/Bootstrap-7952B3?style=for-the-badge&logo=bootstrap&logoColor=white" height="25">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" height="25">
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" height="25">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" height="25">
</p>

---

<div align="center">

### 🚀 Ready to Detect Liquidity Gaps?

[![Run Now](https://img.shields.io/badge/RUN_NOW-Get_Started-brightgreen?style=for-the-badge)](app.py)

*Star this repo if you found it useful! ⭐*

</div># Liquidity-Gap-Detector
