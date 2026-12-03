# 🦅 Bird vs Drone Classification Using Deep Learning

A deep learning and computer vision project that classifies aerial images into two categories: **Bird** or **Drone** using a custom CNN and MobileNetV2 transfer learning.

The project includes a trained image classification model and an interactive Streamlit web application where users can upload images and receive predictions with confidence scores.

## 🚀 Live Application

Coming soon! The application will be deployed using Streamlit Community Cloud.

## 🎯 Project Objective

The main objective is to build an image classification system that can distinguish between birds and drones in aerial images.

This project explores deep learning, image preprocessing, CNN architecture, transfer learning, model evaluation, and web application deployment.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- Convolutional Neural Networks (CNN)
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- Pillow

## 📂 Project Structure

```text
Bird-Drone-Classifier/
│
├── app/
│   └── app.py
│
├── models/
│   ├── bird_drone_mobilenet_best.keras
│   ├── model_comparison.csv
│   └── model_comparison.png
│
├── src/
│   └── Python source files
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 📊 Dataset Information

The dataset contains two categories:

- Bird
- Drone

| Dataset Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Testing | 121 | 94 | 215 |
| **Total** | **1,752** | **1,567** | **3,319** |

Images were resized to 224 × 224 pixels for model training.

## 🧠 Models Implemented

Three classification approaches were explored:

1. **Original CNN:** A custom convolutional neural network for bird and drone classification.
2. **Augmented CNN:** A CNN with image augmentation techniques such as horizontal flipping, rotation, and zoom.
3. **MobileNetV2:** A pretrained ImageNet model using transfer learning and a custom classification head.

MobileNetV2 was selected as the final model because it achieved the strongest validation and testing results.

## 📈 Model Performance

| Model |