import cv2
import numpy as np

from tensorflow.keras.models import load_model

model = load_model("age_model.h5")

image = cv2.imread("captured.jpg")

image = cv2.resize(image, (128, 128))

image = image / 255.0

image = np.array(image)

image = np.expand_dims(image, axis=0)

prediction = model.predict(image)

predicted_age = prediction[0][0]

print("Predicted age: ", round(predicted_age))