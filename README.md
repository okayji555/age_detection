# Age Detection Using Deep Learning

A CNN-based age prediction system built using TensorFlow and OpenCV. It can predict age from images and perform real-time age detection using a webcam.

## Features
- Age prediction from facial images
- Real-time webcam detection
- CNN model built with TensorFlow/Keras
- Face detection using OpenCV

## Technologies
- Python
- TensorFlow
- OpenCV
- NumPy
- Scikit-Learn

## Project Structure

```text
Age-Detection/
├── preprocess.py
├── model.py
├── train.py
├── predict.py
├── capture_predict.py
├── requirements.txt
└── age_model.h5
```

## Installation

```bash
pip install -r requirements.txt
```

## Train Model

```bash
python train.py
```

## Predict Age from Image

```bash
python predict.py
```

## Real-Time Age Detection

```bash
python capture_predict.py
```

Press:
- **S** → Capture image and predict age
- **Q** → Quit

## Future Improvements
- Improve accuracy with transfer learning
- Add gender detection
- Support multiple faces
- Build a web app with Flask or Streamlit

⭐ Star the repository if you found it useful!
