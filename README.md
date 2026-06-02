# 🌌 CalmSphere AI — Facial Expression Stress Analytics & Wellness Suite

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100.0%2B-009688.svg?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12.0%2B-FF6F00.svg?style=for-the-badge&logo=tensorflow)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-2.12.0%2B-D00000.svg?style=for-the-badge&logo=keras)](https://keras.io/)
[![License](https://img.shields.io/badge/license-MIT-green.svg?style=for-the-badge)](LICENSE)

**CalmSphere AI** is a state-of-the-art, production-ready **Final Year Project (FYP)** application developed to detect cognitive and physiological stress from human facial expressions. By combining a deep learning inference backend with an immersive, glassmorphic wellness interface built using modern native web standards, CalmSphere AI provides real-time mental health diagnostics and immediate, browser-native stress-mitigation tools.

---

## 🚀 Key Features

### 1. Visual Diagnosis Console
- **Drag & Drop Face Uploader**: Clean file uploader panel supporting drag-and-drop actions for portrait scan processing with an active loading scanner state.
- **Webcam Real-time Scanner**: Integrated camera scan functionality using the HTML5 `navigator.mediaDevices.getUserMedia` API. Features a retro-futuristic glowing laser-scanner animation.
- **Pre-loaded Test Cards**: Single-click diagnostic test cards using diverse, professional facial portrait URLs for rapid system testing.

### 2. Comprehensive Stress Diagnostics & Analytics
- **Historical Stress Charting (Chart.js)**: Daily and weekly line-chart logs visualizing previous stress-level scans.
- **Local Persistence**: Full telemetry and history logs are saved natively to the browser's `localStorage` to ensure data persists without external databases.
- **Tailored AI Coping Suggestions**: Dynamic clinical guidance and custom coping strategies customized to the user's current diagnosed stress level (`Normal`, `Moderate`, `Severe`).

### 3. Integrated Stress-Mitigation Hub
- **Respiration Pacer**: Interactive breathing exercise bubble syncing inhalation, holding, and exhalation animations (based on classic 4-4-4 box breathing).
- **Ambient Soundscapes (Web Audio API)**: Real-time browser-native synthesizer generating 528Hz Solfeggio frequencies (DNA repair harmonics), Alpha Binaural brainwaves, and brown noise—100% local, zero external audio assets or downloads required.
- **Daily Resilience Log**: Dynamic checklists tracking key habits (hydration, sleep, mindfulness, exercise) that compute a live Daily Resilience Score.

### 4. Machine Learning Model Visualizer
- **Transfer Learning Architecture Guide**: Interactive graphical walkthrough embedded directly into the UI explaining the deep learning model base and inference layers.

---

## 📊 Deep Learning Pipeline & Model Architecture

The core model is a transfer-learned **MobileNetV2** deep neural network trained using Keras on a dataset optimized for binary facial stress classification.

### Training Overview & Performance
- **Dataset**: Supervised dataset consisting of annotated facial portraits representing high-stress and non-stress characteristics.
  - **Training Set**: 785 images
  - **Validation Set**: 98 images
  - **Testing Set**: 98 images
- **Model Training Specs**:
  - **Base Model**: MobileNetV2 (Pre-trained on ImageNet, base weights frozen)
  - **Classification Head**: `GlobalAveragePooling2D` -> `Dropout` (0.2) -> `Dense` (1 unit, Sigmoid activation)
  - **Optimizer**: Adam
  - **Loss Function**: Binary Crossentropy
  - **Epochs**: 10
- **Final Performance Metrics**:
  - **Training Accuracy**: **94.90%** (Loss: `0.1465`)
  - **Validation Accuracy**: **97.96%** (Loss: `0.1183`)

### Preprocessing & Inference Pipeline

```mermaid
graph TD
    A[Image Input: File or URL] --> B[Convert to RGB & Strip Alpha Channel]
    B --> C[Resize Image to 224x224 pixels]
    C --> D[Normalize Pixels: Value / 255.0]
    D --> E[Expand Dimensions: Shape 1, 224, 224, 3]
    E --> F[Inference: MobileNetV2 Base Weights]
    F --> G[GlobalAveragePooling2D]
    G --> H[Sigmoid Classification Output]
    H --> I{Decision Boundary >= 0.50}
    I -->|Yes| J[Stress Label: Probability 50% - 100%]
    I -->|No| K[Non Stress Label: Probability 50% - 100%]
```

---

## 📂 Project Directory Structure

```
human_stress_detection/
├── stress_detection_model.h5   # Saved transfer-learned MobileNetV2 Keras model
├── backend_app.py              # FastAPI server serving API endpoints & web frontend
├── index.html                  # Glassmorphic frontend app (HTML, CSS, JS)
├── requirements.txt            # Python environment packages list
├── scratchpad.ipynb            # Jupyter Notebook showing training and performance evaluation
└── README.md                   # System documentation & developer guide
```

---

## 🛠️ Installation & Local Setup

### 1. Prerequisites
- **Python 3.10 or higher** installed.
- **Git** configured.

### 2. Environment Configuration
Clone the repository (or navigate to its root folder) and configure a virtual environment:
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows (Command Prompt):
venv\Scripts\activate.bat
# On Windows (PowerShell):
venv\Scripts\Activate.ps1
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
Install all required packages via pip:
```bash
pip install -r requirements.txt
```

---

## 🏃 Running the Application

1. Make sure your model file `stress_detection_model.h5` is in the root directory.
2. Start the FastAPI server by executing:
   ```bash
   python backend_app.py
   ```
3. Once running, open your web browser and navigate to:
   ```
   http://127.0.0.1:8000
   ```
   *The server dynamically serves the client interface at `/` and handles predictive API requests at `/predict` and `/predict_url`.*

---

## 🔌 API Documentation & Reference

FastAPI automatically generates an interactive documentation site at `http://127.0.0.1:8000/docs`.

### 1. Image File Inference
- **Endpoint**: `/predict`
- **Method**: `POST`
- **Content-Type**: `multipart/form-data`
- **Request Parameters**:
  - `file`: (Binary image file upload)
- **Response Format (`application/json`)**:
  ```json
  {
    "status": "success",
    "label": "Stress",
    "level": "Severe",
    "confidence": 0.949,
    "stress_probability": 0.949,
    "non_stress_probability": 0.051,
    "recommendation": "High stress detected. We strongly suggest taking a 5-minute deep breathing break. Try our breath pacer below, sip cold water, and step away from active screens."
  }
  ```

### 2. Image URL Inference
- **Endpoint**: `/predict_url`
- **Method**: `POST`
- **Content-Type**: `application/json`
- **Request Body**:
  ```json
  {
    "url": "https://example.com/sample-face.jpg"
  }
  ```
- **Response Format (`application/json`)**:
  ```json
  {
    "status": "success",
    "label": "Non Stress",
    "level": "Normal",
    "confidence": 0.979,
    "stress_probability": 0.021,
    "non_stress_probability": 0.979,
    "recommendation": "Great! You look relaxed and composed. Continue maintaining this calm state. Keep staying hydrated and remember to take brief breaks throughout your day."
  }
  ```

---

## 💡 Technical Design Rationale

1. **MobileNetV2 Transfer Learning**: Selected for high accuracy coupled with lightweight memory footprints, allowing deployment on cost-effective CPUs and local environments.
2. **Glassmorphism Frontend UI**: Custom styled with deep premium colors, dynamic CSS backdrops, and box shadows to represent modern aesthetic software paradigms.
3. **Vanilla Web APIs**: The soundscape is built on the browser’s **Web Audio API** and history charting uses **Chart.js** to keep client footprint lightweight without heavy frameworks.
4. **FastAPI Server**: Offers rapid response times, automated CORS handling, and synchronous processing of multi-dimensional numpy arrays on load.
