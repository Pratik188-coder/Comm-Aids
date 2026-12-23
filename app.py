from flask import Flask, render_template, Response
import cv2
import mediapipe as mp
import numpy as np
import pickle
import pyttsx3
import threading
import time

app = Flask(__name__)

# --- SETUP VOICE (ROBUST MODE) ---
voice_lock = threading.Lock()
engine = pyttsx3.init()
engine.setProperty('rate', 150) 

def speak(text):
    """Speak without blocking the video, skipping if busy."""
    def _speak():
       
        if voice_lock.acquire(blocking=False): 
            try:
                engine.say(text)
                engine.runAndWait()
            except:
                pass
            finally:
                voice_lock.release()
    
    t = threading.Thread(target=_speak)
    t.start()

# --- LOAD MODEL ---
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# --- SETUP MEDIAPIPE (SPEED MODE) ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# CRITICAL FIX: static_image_mode=False makes it much faster for video
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# --- VARIABLES FOR STABILITY ---
last_confirmed_char = ""
current_streak_char = ""
streak_count = 0
STREAK_THRESHOLD = 5  # Must see letter 5 times in a row to confirm it (Fixes flickering)

def generate_frames():
    global last_confirmed_char, current_streak_char, streak_count
    
    # Open Camera (Try 0, if it fails try 1)
    cap = cv2.VideoCapture(0) 
    
    # Lower resolution slightly for speed 
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # 1. Processing
        # Mirror the image 
        frame = cv2.flip(frame, 1)
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)
        
        data_aux = []
        x_ = []
        y_ = []

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Draw Skeleton
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())

            # Collect Data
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

            # Predict
            try:
                prediction = model.predict([np.asarray(data_aux)])
                predicted_char = str(prediction[0])

                # --- STABILITY LOGIC (Anti-Jitter) ---
                if predicted_char == current_streak_char:
                    streak_count += 1
                else:
                    current_streak_char = predicted_char
                    streak_count = 0
                
                # Only trust the letter if we saw it 5 times in a row
                if streak_count > STREAK_THRESHOLD:
                    
                    # Draw UI
                    cv2.rectangle(frame, (0, 0), (300, 60), (0, 0, 0), -1)
                    display_text = "DETECTED: " + current_streak_char
                    cv2.putText(frame, display_text, (10, 45), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                    
                    # Voice Logic
                    if current_streak_char != last_confirmed_char:
                        speak(current_streak_char)
                        last_confirmed_char = current_streak_char
                        
            except Exception as e:
                pass

        # 2. Encode for Web
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('gestures.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/tts')
def tts():
    return render_template('tts.html')

@app.route('/stt')
def stt():
    return render_template('stt.html')



@app.route('/visual_alerts')
def visual_alerts():
   
    return render_template('visual-alerts.html')

@app.route('/home')
def home():
    return render_template('home.html')

@app.route('/aac_board')
def aac_board():
    return render_template('aac-board.html')

@app.route('/emergency')
def emergency():
    return render_template('emergency.html')

@app.route('/help')
def help():
    return render_template('help.html')

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    app.run(debug=True, threaded=True)









