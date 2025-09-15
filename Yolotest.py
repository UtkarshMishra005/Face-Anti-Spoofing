import cv2
from ultralytics import YOLO
import time

# Load YOLOv8.1 model
model = YOLO("models/yolov8n.pt")

# Open webcam - we know index 0 works
cap = cv2.VideoCapture(0)

# Explicitly check if camera opened successfully
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

prev_frame_time = 0
new_frame_time = 0

while True:
    new_frame_time = time.time()

    # Read a frame
    ret, frame = cap.read()

    # Check if frame was successfully read
    if not ret or frame is None or frame.size == 0:
        print("Error: Could not read frame.")
        break

    # Run YOLOv8 inference
    results = model(frame, verbose=False)

    # Draw bounding boxes
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = box.conf[0]
            class_id = int(box.cls[0])
            label = f"{model.names[class_id]}: {confidence:.2f}"

            # Draw rectangle and text
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    fps = 1/(new_frame_time - prev_frame_time)
    prev_frame_time = new_frame_time
    print(f"FPS: {fps:.2f}")

    # Correct window title and variable
    cv2.imshow("YOLOv8 Object Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()