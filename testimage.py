import tensorflow as tf
import cv2
import numpy as np

model = tf.keras.models.load_model("model/pothole_model.h5")

img_path = "/Users/prince/Desktop/pothole detection/dataset/potholes/3.jpg"  # path to your test image
img = cv2.imread(img_path)
img_resized = cv2.resize(img, (128, 128))
img_array = np.expand_dims(img_resized / 255.0, axis=0)

prediction = model.predict(img_array)[0][0]
label = "Pothole" if prediction > 0.5 else "Normal"
print(f"Prediction: {label}")
