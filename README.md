# 🐱🐶 Cat vs Dog Image Classifier

A deep learning image classification project that uses transfer learning with MobileNetV2 to classify images of cats and dogs.

## 📋 Project Overview

This project implements a binary image classifier using TensorFlow and Keras to distinguish between images of cats and dogs. The model leverages transfer learning with MobileNetV2 as the base model, which has been pre-trained on ImageNet, making it efficient and accurate even with limited training data.

## ✨ Features

- **Transfer Learning**: Uses MobileNetV2 pre-trained on ImageNet for feature extraction
- **Data Augmentation**: Implements real-time data augmentation to improve model generalization
- **Image Preprocessing**: Automatically resizes and normalizes images
- **Visual Predictions**: Displays prediction results with matplotlib
- **Train/Test Split**: 80/20 split for model validation

## 🛠️ Requirements

- Python 3.7+
- TensorFlow 2.x
- NumPy
- Matplotlib
- scikit-learn

## 📁 Dataset Structure

Organize your dataset in the following structure:
```
ML_project/
├── cat_dog_classifier.py
├── dataset/
│   ├── cats/
│   │   ├── cat1.jpg
│   │   ├── cat2.jpg
│   │   └── ...
│   └── dogs/
│       ├── dog1.jpg
│       ├── dog2.jpg
│       └── ...
└── README.md
```

## 🚀 Usage

Run the classifier:
```bash
python cat_dog_classifier.py
```

The script will:
1. Load and preprocess images from the dataset folder
2. Split data into training and testing sets (80/20)
3. Apply data augmentation to training images
4. Train the model for 20 epochs
5. Test the model on a sample image and display the results

## 🏗️ Model Architecture

- **Base Model**: MobileNetV2 (pre-trained on ImageNet, frozen layers)
- **Global Average Pooling**: Reduces spatial dimensions
- **Dense Layer**: 64 neurons with ReLU activation
- **Output Layer**: 2 neurons with softmax activation (binary classification)
- **Image Input Size**: 64x64 pixels
- **Optimizer**: Adam
- **Loss Function**: Categorical Crossentropy

## 🔧 Data Augmentation

The model uses the following augmentation techniques:
- Random rotation (±20 degrees)
- Width and height shifts (±20%)
- Zoom (±15%)
- Horizontal flipping

## 📊 Results

After training, the model will:
- Display prediction probabilities for each class
- Show whether the prediction is correct or incorrect
- Visualize the test image with predicted and true labels

Example output:
```
Prediction Probabilities:
cats: 95.23%
dogs: 4.77%
Prediction: Cat ✅ Correct!
```

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.


## 👤 Author

Serena Costantine
- GitHub: [serena-costantine](https://github.com/serena-costantine)
