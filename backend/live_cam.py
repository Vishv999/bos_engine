import cv2
import requests
import numpy as np
import base64
import time
import threading
import winsound  # Windows hardware sound library

# --- UPDATE THIS URL TO MATCH YOUR PHONE ---
camera_url = "http://10.247.25.184:8080/video"
api_url = "http://127.0.0.1:8000/api/process"

print(f"Connecting to camera at {camera_url}...")
cap = cv2.VideoCapture(camera_url)

if not cap.isOpened():
    print("Error: Could not connect to the IP Webcam.")
    exit()

print("Connection successful!")
ref_frame = None
is_counting = False
capture_time = 0
last_beep_time = 0  # Cooldown tracker

def play_alarm():
    """Plays a high-pitched hardware beep (2500Hz) for 400 milliseconds."""
    winsound.Beep(2500, 400)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    display_frame = frame.copy() 

    # Countdown timer logic
    if is_counting:
        remaining = capture_time - time.time()
        if remaining > 0:
            cv2.putText(display_frame, f"Hands off! Locking in {int(remaining)+1}...", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            cv2.imshow("BOS Live Output", display_frame)
        else:
            ref_frame = frame.copy()
            is_counting = False
            print("Reference locked! Sending clean frames to BOS API...")
    
    elif ref_frame is None:
        cv2.putText(display_frame, "Point at pattern and press 'r'.", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("BOS Live Output", display_frame)
        
    else:
        # Send clean frames to API
        _, ref_buffer = cv2.imencode('.jpg', ref_frame)
        _, live_buffer = cv2.imencode('.jpg', frame)

        try:
            res = requests.post(
                api_url,
                files={
                    "ref": ("ref.jpg", ref_buffer.tobytes(), "image/jpeg"),
                    "live": ("live.jpg", live_buffer.tobytes(), "image/jpeg")
                },
                timeout=15.0 
            )
            data = res.json()
        except Exception as e:
            data = None

        if data and 'result_image' in data:
            
            # --- THE NEW AUDIO ALERT SYSTEM ---
            if data.get("leak_detected", False):
                current_time = time.time()
                # Implement a 1.0 second cooldown so the alarm doesn't overlap and crash
                if current_time - last_beep_time > 1.0:
                    threading.Thread(target=play_alarm, daemon=True).start()
                    last_beep_time = current_time

            # Display the AI Heatmap
            img_data = base64.b64decode(data['result_image'])
            nparr = np.frombuffer(img_data, np.uint8)
            color_flow = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            cv2.imshow("BOS Live Output", color_flow)
        else:
            cv2.putText(display_frame, "AI Loading...", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("BOS Live Output", display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('r') and not is_counting:
        is_counting = True
        capture_time = time.time() + 3.0
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
