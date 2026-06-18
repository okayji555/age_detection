import os
import cv2
import numpy as np

dataset_path = "dataset"

images = []
ages = []

for filename in os.listdir(dataset_path):

    if not filename.endswith(".jpg"):
        continue

    age = int(filename.split("_")[0])

    image_path = os.path.join(dataset_path, filename)

    image = cv2.imread(image_path)

    if image is None:
        continue

    image = cv2.resize(image, (128, 128))
    
    image = image / 255.0

    images.append(image)
    ages.append(age)

images = np.array(images)
ages = np.array(ages)

print(images.shape)
print(ages.shape)