######################
## Tommy Peer
## A-PRCS
## Meerkat
######################

import os
os.chdir('C:/cyberEng/integrationDoneRight/aprcs')

import cv2 as cv
import ultralytics
from ultralytics import YOLO
from riskScorer import RiskScorer

ultralytics.checks()

######################
## CONFIGURATION
######################

MODEL_PATH     = 'models/meerkat00.pt'
CONFIDENCE     = 0.25
FRAME_SKIP     = 1

######################
## INITIALIZE
######################

model  = YOLO(MODEL_PATH)
scorer = RiskScorer(node_id='MEERKAT_01', log_dir='logs')
cap    = cv.VideoCapture(0)

assert cap.isOpened(), "[MEERKAT] Camera not found"

print("[MEERKAT] System online - press Q to quit")

frame_count        = 0
current_detections = []
current_risk       = 0.0
current_category   = 'INITIALIZING'
current_flags      = []

######################
## MAIN LOOP
######################

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame_count += 1

    # Run inference every FRAME_SKIP frames
    if frame_count % FRAME_SKIP == 0:
        results = model(frame, conf=CONFIDENCE, verbose=False)

        # Parse detections
        current_detections = []
        for result in results:
            for box in result.boxes:
                class_id   = int(box.cls[0])
                class_name = model.names[class_id]
                confidence = float(box.conf[0])
                bbox       = box.xyxy[0].tolist()

                current_detections.append({
                    'class':      class_name,
                    'confidence': confidence,
                    'box':        bbox
                })

        # Score and log
        current_risk, current_category, current_flags = scorer.process_and_log(
            current_detections
        )

    # Annotate frame
    annotated_frame = results[0].plot() if frame_count % FRAME_SKIP == 0 else frame

    # Risk color
    if current_risk >= 0.7:
        risk_color = (0, 0, 255)    # red
    elif current_risk >= 0.5:
        risk_color = (0, 165, 255)  # orange
    elif current_risk >= 0.3:
        risk_color = (0, 255, 255)  # yellow
    else:
        risk_color = (0, 255, 0)    # green

    # Overlays
    cv.putText(
        annotated_frame,
        f"RISK: {current_risk:.2f} | {current_category}",
        (10, 30),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8, risk_color, 2
    )

    cv.putText(
        annotated_frame,
        f"DETECTIONS: {len(current_detections)}",
        (10, 60),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 255), 2
    )

    if current_flags:
        cv.putText(
            annotated_frame,
            f"FLAGS: {' | '.join(current_flags)}",
            (10, 90),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 0, 255), 2
        )

    cv.imshow('MEERKAT - A-PRCS', annotated_frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

######################
## SHUTDOWN
######################

cap.release()
cv.destroyAllWindows()
print("[MEERKAT] System offline")
print(f"[MEERKAT] Activity log: {scorer.activity_log_path}")
print(f"[MEERKAT] Threat log:   {scorer.threat_log_path}")
