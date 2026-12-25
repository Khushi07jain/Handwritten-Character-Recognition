import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load trained model
model = tf.keras.models.load_model(
    "models/character_model.keras"
)

# Load MNIST test dataset
(_, _), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# Select a random image
index = np.random.randint(0, len(X_test))

image = X_test[index]

# Preprocessing
processed_image = image.astype("float32") / 255.0

processed_image = processed_image.reshape(1, 28, 28, 1)

# Prediction
prediction = model.predict(processed_image, verbose=0)

predicted_digit = np.argmax(prediction)

confidence = np.max(prediction) * 100

# Display results
print("Actual Digit:", y_test[index])
print("Predicted Digit:", predicted_digit)
print("Confidence:", round(confidence, 2), "%")

# Visualize image
plt.imshow(image, cmap="gray")
plt.title(f"Predicted: {predicted_digit} ({confidence:.2f}%)")
plt.axis("off")
plt.show()