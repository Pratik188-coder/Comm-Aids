import pickle
import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import threading

# --- SETUP VOICE OUTPUT ---
engine = pyttsx3.init()
# Optional: Adjust voice speed (lower is slower)
engine.setProperty('rate', 150) 

def speak_letter(letter):
    """Function to speak the letter in a separate thread to avoid video lag"""
    def run_speech():
        engine.say(letter)
        engine.runAndWait()
    
    # Start speech in a new thread so video doesn't freeze
    t = threading.Thread(target=run_speech)
    t.start()

# --- LOAD THE TRAINED MODEL ---
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# --- SETUP CAMERA & MEDIAPIPE ---
cap = cv2.VideoCapture(0)  # Try 0, if it fails try 1

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# static_image_mode=True gives higher accuracy matching your training data
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

labels_dict = {
    # If your model outputs 'A', 'B' directly, we might not need this mapping.
    # But if it outputs numbers 0, 1, 2, we map them here.
    # Since your dataset folders were named 'A', 'B'... the model likely predicts 'A', 'B'.
}

last_predicted = ""

print("Starting Camera... Press 'Q' to quit.")

while True:
    data_aux = []
    x_ = []
    y_ = []

    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)
    
    if results.multi_hand_landmarks:
        # Only check the first hand detected
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # Draw the skeleton on the hand
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style()
        )

        # Collect data (Exact same math as create_dataset.py)
        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            x_.append(x)
            y_.append(y)

        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            data_aux.append(x - min(x_))
            data_aux.append(y - min(y_))

        # Prediction
        # We ensure data is the correct shape
        try:
            prediction = model.predict([np.asarray(data_aux)])
            predicted_character = str(prediction[0])
            
            # --- DISPLAY & VOICE LOGIC ---
            
            # Draw a box and the letter
            cv2.rectangle(frame, (0, 0), (160, 60), (0, 0, 0), -1) # Black box background
            cv2.putText(frame, predicted_character, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3, cv2.LINE_AA)
            
            # Speak only if the letter CHANGED (to avoid noise spam)
            if predicted_character != last_predicted:
                speak_letter(predicted_character)
                last_predicted = predicted_character
                
        except Exception as e:
            # Sometimes if hand is half-off screen, data shape is wrong. We ignore it.
            pass

    cv2.imshow('Comm-Aids Classifier', frame)
    
    # Press 'Q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()