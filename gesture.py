import cv2
import mediapipe as mp
import joblib
import numpy as np


# Load the trained model, scaler, and label encoder
clf = joblib.load('D:/SIH/model3/models/gesture_classifier.pkl')
scaler = joblib.load('D:/SIH/model3/models/scaler.pkl')
label_encoder = joblib.load('D:/SIH/model3/models/label_encoder.pkl')

# Initialize Mediapipe Hands and drawing utility
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Open the webcam feed
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    # Flip frame for mirror view
    frame = cv2.flip(frame, 1)

    # Convert the BGR image to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame and detect hands
    results = hands.process(rgb_frame)

    # Draw hand landmarks if hands are detected
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Collect hand landmarks
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            # Convert landmarks to numpy array for model prediction
            landmarks = np.array(landmarks).reshape(1, -1)
            landmarks_normalized = scaler.transform(landmarks)  # Normalize landmarks

            # Predict the gesture
            prediction = clf.predict(landmarks_normalized)
            predicted_label = label_encoder.inverse_transform(prediction)[0]

            # Display the prediction on the frame
            cv2.putText(frame, f'Gesture: {predicted_label}', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # Show the frame
    cv2.imshow('Gesture Detection', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close the window
cap.release()
cv2.destroyAllWindows()
