# ✍️ Handwritten Digit Recognition using Deep Learning

## 📌 Project Overview

Handwritten Digit Recognition is a Deep Learning project that identifies handwritten digits (0–9) from images using a Convolutional Neural Network (CNN).

The model is trained on the MNIST dataset and uses image preprocessing techniques to recognize handwritten digits from custom images.

A user-friendly web interface is developed using Streamlit, allowing users to upload handwritten digit images and view predictions with confidence scores.

## 🎯 Project Objectives

- Build a CNN model for handwritten digit classification.
- Train and evaluate the model using the MNIST dataset.
- Process custom handwritten images for prediction.
- Develop an interactive web application using Streamlit.
- Display predicted digits and confidence scores.

## 🚀 Features

- Handwritten digit recognition (0–9).
- CNN-based deep learning model.
- MNIST dataset training.
- Custom image upload.
- Image preprocessing and digit centering.
- Real-time digit prediction.
- Confidence score visualization.
- Interactive Streamlit web interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| TensorFlow / Keras | Deep Learning |
| NumPy | Numerical Operations |
| OpenCV | Image Processing |
| Matplotlib | Image Visualization |
| Streamlit | Web Application |
| Pillow | Image Handling |

## 🧠 Model Architecture

The project uses a Convolutional Neural Network (CNN).

Architecture:

1. Input Layer – 28 × 28 × 1
2. Convolutional Layer – 32 filters
3. Max Pooling Layer
4. Convolutional Layer – 64 filters
5. Max Pooling Layer
6. Flatten Layer
7. Dense Layer – 128 neurons
8. Dropout Layer – 0.5
9. Output Layer – 10 neurons (digits 0–9)

**Optimizer:** Adam  
**Loss Function:** Sparse Categorical Crossentropy  
**Batch Size:** 64  
**Epochs:** 5

## 📊 Dataset

The model is trained using the MNIST handwritten digit dataset.

- Training Images: 60,000
- Testing Images: 10,000
- Image Size: 28 × 28 pixels
- Number of Classes: 10 (0–9)

## 📈 Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 99.14% |
| Test Loss | 0.0296 |

*Note: Test accuracy is measured on the MNIST test dataset. Performance on custom handwritten images may vary.*

## 📂 Project Structure

```text
Handwritten-Character-Recognition/
│
├── models/
│   └── character_model.keras
│
├── train.py
├── predict.py
├── predict_image.py
├── app.py
├── requirements.txt
├── README.md
└── test_digit.png
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to Project Folder

```bash
cd Handwritten-Character-Recognition
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## ▶️ How to Run

### Train the Model

```bash
python train.py
```

### Predict Using MNIST Test Images

```bash
python predict.py
```

### Predict Using Custom Images

```bash
python predict_image.py
```

### Launch Streamlit Web Application

```bash
python -m streamlit run app.py
```

The application will open in your browser at:

`http://localhost:8501`

## 🔍 Image Preprocessing

Custom handwritten images undergo the following preprocessing steps:

1. Convert image to grayscale.
2. Apply Gaussian blur for noise reduction.
3. Apply Otsu thresholding.
4. Detect the digit using contours.
5. Crop the digit.
6. Resize while maintaining aspect ratio.
7. Center the digit on a 28 × 28 canvas.
8. Normalize pixel values.

## 🔮 Future Improvements

- Extend recognition from digits to handwritten alphabets.
- Improve recognition of complex handwritten images.
- Add support for drawing digits directly on the web interface.
- Deploy the Streamlit application online.
- Explore larger handwritten character datasets such as EMNIST.

## 👩‍💻 Author

**Khushi Jain**

Computer Science Engineering Student

## ⭐ Acknowledgements

- MNIST Dataset
- TensorFlow and Keras
- OpenCV
- Streamlit

---

⭐ If you find this project useful, consider giving it a star!