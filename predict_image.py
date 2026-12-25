import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Load trained model
model = tf.keras.models.load_model("models/character_model.keras")

# Upload image path
image_path = input("Enter image path: ")

# Read image in grayscale
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if image is None:
    print("Error: Image not found!")
    exit()

# Step 1: Noise reduction
image = cv2.GaussianBlur(image, (5, 5), 0)

# Step 2: Convert black digit to white and background to black
_, thresh = cv2.threshold(
    image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

# Step 3: Find digit boundaries
contours, _ = cv2.findContours(
    thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

if not contours:
    print("No digit detected!")
    exit()

# Get largest contour
largest = max(contours, key=cv2.contourArea)

x, y, w, h = cv2.boundingRect(largest)

# Crop digit
digit = thresh[y:y+h, x:x+w]

# Step 4: Resize while maintaining aspect ratio
scale = 20.0 / max(w, h)

new_w = max(1, int(w * scale))
new_h = max(1, int(h * scale))

digit = cv2.resize(digit, (new_w, new_h))

# Step 5: Place digit in 28x28 black canvas
canvas = np.zeros((28, 28), dtype=np.uint8)

x_offset = (28 - new_w) // 2
y_offset = (28 - new_h) // 2

canvas[y_offset:y_offset+new_h,
       x_offset:x_offset+new_w] = digit

# Step 6: Normalize
processed_image = canvas.astype("float32") / 255.0

processed_image = processed_image.reshape(1, 28, 28, 1)

# Step 7: Predict
prediction = model.predict(processed_image, verbose=0)

predicted_digit = np.argmax(prediction)
confidence = np.max(prediction) * 100

print("\nPredicted Digit:", predicted_digit)
print("Confidence:", round(confidence, 2), "%")

# Display original and processed image
plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(canvas, cmap="gray")
plt.title(f"Processed Image - Prediction: {predicted_digit}")
plt.axis("off")

plt.show()