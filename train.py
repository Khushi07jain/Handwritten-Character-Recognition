# ==========================================
# HANDWRITTEN CHARACTER RECOGNITION
# Using CNN and MNIST Dataset
# ==========================================

# 1. Import Libraries

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# 2. Load MNIST Dataset
# ==========================================

print("\nLoading MNIST Dataset...")

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

print("Dataset Loaded Successfully!")

print("Training Images:", X_train.shape)
print("Training Labels:", y_train.shape)
print("Testing Images:", X_test.shape)
print("Testing Labels:", y_test.shape)

# ==========================================
# 3. Image Preprocessing
# ==========================================

# Normalize pixel values between 0 and 1

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Reshape images for CNN

X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

print("\nAfter Preprocessing:")

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

print("Minimum Pixel Value:", X_train.min())
print("Maximum Pixel Value:", X_train.max())

# ==========================================
# 4. Visualize Dataset
# ==========================================

plt.figure(figsize=(10, 5))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(X_train[i].squeeze(), cmap="gray")

    plt.title(f"Label: {y_train[i]}")

    plt.axis("off")

plt.suptitle("MNIST Handwritten Digits")

plt.tight_layout()

plt.show()

# ==========================================
# 5. Build CNN Model
# ==========================================

model = tf.keras.Sequential([

    # Input Layer
    tf.keras.layers.Input(shape=(28, 28, 1)),

    # First Convolution Layer
    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    # First Max Pooling Layer
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Second Convolution Layer
    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    # Second Max Pooling Layer
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Flatten Layer
    tf.keras.layers.Flatten(),

    # Fully Connected Layer
    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    # Dropout Layer
    tf.keras.layers.Dropout(0.5),

    # Output Layer
    tf.keras.layers.Dense(
        10,
        activation="softmax"
    )

])

# Display Model Summary

print("\nCNN Model Architecture:")

model.summary()

# ==========================================
# 6. Compile CNN Model
# ==========================================

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

print("\nModel Compiled Successfully!")

# ==========================================
# 7. Train CNN Model
# ==========================================

print("\nStarting Model Training...")

history = model.fit(

    X_train,
    y_train,

    epochs=5,

    batch_size=64,

    validation_split=0.1

)

print("\nModel Training Completed!")

# ==========================================
# 8. Evaluate Model
# ==========================================

print("\nEvaluating Model...")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test
)

print("\nTest Loss:", test_loss)

print("Test Accuracy:", test_accuracy * 100, "%")

# ==========================================
# 9. Save Trained Model
# ==========================================

os.makedirs("models", exist_ok=True)

model.save("models/character_model.keras")

print("\nModel Saved Successfully!")

# ==========================================
# 10. Visualize Accuracy and Loss
# ==========================================

plt.figure(figsize=(12, 5))

# Accuracy Graph

plt.subplot(1, 2, 1)

plt.plot(history.history["accuracy"], label="Training Accuracy")

plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Model Accuracy")

plt.xlabel("Epochs")

plt.ylabel("Accuracy")

plt.legend()

# Loss Graph

plt.subplot(1, 2, 2)

plt.plot(history.history["loss"], label="Training Loss")

plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Model Loss")

plt.xlabel("Epochs")

plt.ylabel("Loss")

plt.legend()

plt.tight_layout()

plt.show()

print("\n===================================")
print("HANDWRITTEN DIGIT RECOGNITION DONE!")
print("===================================")
