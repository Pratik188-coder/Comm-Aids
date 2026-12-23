import os
import pickle
import mediapipe as mp
import cv2
import matplotlib.pyplot as plt

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

# Path to your dataset
DATA_DIR = './dataset'

data = []
labels = []

# Loop through every folder (A, B, C...)
for dir_ in os.listdir(DATA_DIR):
    # Only process directories (skip hidden files)
    if not os.path.isdir(os.path.join(DATA_DIR, dir_)):
        continue
        
    print(f"Processing letter: {dir_}")
    
    # Loop through every image in the folder
    for img_path in os.listdir(os.path.join(DATA_DIR, dir_)):
        data_aux = []
        x_ = []
        y_ = []

        img = cv2.imread(os.path.join(DATA_DIR, dir_, img_path))
        
        # Skip if image didn't load properly
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Detect hand landmarks
        results = hands.process(img_rgb)
        
        if results.multi_hand_landmarks:
            # We only take the first hand detected to avoid confusion
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Get all x and y coordinates first to normalize them
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                x_.append(x)
                y_.append(y)

            # Normalize data (make it relative to the hand position, not screen position)
            # This improves accuracy significantly
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                data_aux.append(x - min(x_))
                data_aux.append(y - min(y_))

            data.append(data_aux)
            labels.append(dir_)

# Save the data to a file
f = open('data.pickle', 'wb')
pickle.dump({'data': data, 'labels': labels}, f)
f.close()

print("\nSUCCESS! Dataset created and saved as data.pickle")