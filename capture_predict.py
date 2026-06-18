import cv2
import numpy as np

from tensorflow.keras.models import load_model

# Load trained model
model = load_model("age_model.h5")

# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Start webcam
camera = cv2.VideoCapture(0)

print("Press S to capture image")
print("Press Q to quit")

while True:

    # Read frame
    success, frame = camera.read()

    if not success:
        break

    # Show webcam
    cv2.imshow("Camera", frame)

    # Read keyboard key
    key = cv2.waitKey(1)

    # Press S to capture
    if key == ord('s'):

        # Save captured image
        cv2.imwrite("captured.jpg", frame)

        print("Image Captured")

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # If no face found
        if len(faces) == 0:
            print("No face detected")
            continue

        # Process first detected face
        for (x, y, w, h) in faces:

            # Crop face
            face = frame[y:y+h, x:x+w]

            # Resize face
            face = cv2.resize(face, (128, 128))

            # Normalize
            face = face / 255.0

            # Convert to array
            face = np.array(face)

            # Add batch dimension
            face = np.expand_dims(face, axis=0)

            # Predict age
            prediction = model.predict(face)

            predicted_age = int(prediction[0][0])

            print("Predicted Age:", predicted_age)

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            # Display age text
            cv2.putText(
                frame,
                f"Age: {predicted_age}",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # Show result image
            cv2.imshow("Prediction Result", frame)

            # Wait until key press
            cv2.waitKey(0)

            break

    # Press Q to quit
    if key == ord('q'):
        break

# Release camera
camera.release()

# Close all windows
cv2.destroyAllWindows()