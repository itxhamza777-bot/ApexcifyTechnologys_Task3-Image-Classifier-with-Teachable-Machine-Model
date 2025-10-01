import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load the trained model
model = tf.keras.models.load_model("keras_model.h5")

# Load the labels
with open("labels.txt", "r") as f:
    labels = f.read().splitlines()

# Load and preprocess an image
img = image.load_img("test.jpg", target_size=(224, 224))  # Replace with your image file
img_array = image.img_to_array(img) / 255.0  # Normalize
img_array = np.expand_dims(img_array, axis=0)

# Predict
predictions = model.predict(img_array)
class_idx = np.argmax(predictions[0])
print(f"Predicted Class: {labels[class_idx]}")
print(f"Confidence: {predictions[0][class_idx]:.2f}")

