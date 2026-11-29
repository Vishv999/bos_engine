from fastapi import FastAPI, UploadFile, File, BackgroundTasks
import cv2
import numpy as np
import base64

from bos_engine import BOSEngine
from database import init_db, log_gas_shift

app = FastAPI(title="BOS API")
init_db()

print("Initializing BOS Engine...")
engine = BOSEngine()
print("Engine Ready!")

@app.get("/")
async def root():
    return {"message": "BOS AI is running!"}

@app.post("/api/process")
async def process_frame(background_tasks: BackgroundTasks, ref: UploadFile = File(...), live: UploadFile = File(...)):
    ref_bytes = await ref.read()
    live_bytes = await live.read()
    
    ref_img = cv2.imdecode(np.frombuffer(ref_bytes, np.uint8), cv2.IMREAD_COLOR)
    live_img = cv2.imdecode(np.frombuffer(live_bytes, np.uint8), cv2.IMREAD_COLOR)

    # Run the PyTorch engine
    heatmap, detections = engine.process_frames(ref_img, live_img, min_area=150)

    # Check if any gas/heat was detected
    is_leak = False
    if detections:
        is_leak = True
        max_conf = max([d['confidence'] for d in detections]) * 100
        background_tasks.add_task(log_gas_shift, float(max_conf), float(len(detections)))

    _, buffer = cv2.imencode('.jpg', heatmap)
    
    # Send the heatmap AND the alert trigger back to the camera
    return {
        "result_image": base64.b64encode(buffer).decode('utf-8'),
        "leak_detected": is_leak
    }
