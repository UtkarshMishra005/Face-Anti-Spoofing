import time
import math
import cv2
import cvzone
from ultralytics import YOLO

confidence = 0.6  #R

# Load YOLOv8 model
model = YOLO("./Face_anti_spoofing/models/epo_3.pt")

# Open webcam
cap = cv2.VideoCapture(0)
cap.set(3,640)  #R
cap.set(4,480)   #R

# Check if camera opened successfully
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

# Wait for camera to initialize
#time.sleep(1)   #R

classNames = ["fake", "real"]

prev_frame_time = 0
new_frame_time = 0

try:
    while True:
        new_frame_time = time.time()

        # Read a frame
        ret, frame = cap.read()

        # Check if frame was successfully read
        if not ret or frame is None:
            print("Error: Could not read frame.")
            break

        # Make a copy of the frame for processing
        display_frame = frame.copy()

        # Run YOLOv8 inference
        results = model(display_frame, verbose=False)

        # Draw bounding boxes
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w,h = x2-x1, y2-y1
                #confidence = box.conf[0]
                conf = math.ceil((box.conf[0] * 100)) / 100  #R
                class_id = int(box.cls[0])
                label = f"{model.names[class_id]}: {confidence:.2f}"
                if conf > confidence:
                    if classNames[class_id] == 'real':
                        color = (0, 255, 0)
                    else:
                        color = (0, 0, 255)

                    cvzone.cornerRect(display_frame, (x1,y1,w,h), colorC=color,colorR=color)
                    cvzone.putTextRect(display_frame,f'{classNames[class_id].upper()} {int(conf*100)}%', (max(0,x1), max(35,y1)), scale=2, thickness=4, colorR=color, colorB=color)

                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                #cv2.putText(display_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Calculate FPS
        fps = 1 / (new_frame_time - prev_frame_time)
        prev_frame_time = new_frame_time
        fps_text = f"FPS: {fps:.2f}"

        # Add FPS to display
        cv2.putText(display_frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Display frame
        cv2.imshow("YOLOv8 Object Detection", display_frame)

        # Exit if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"Error in main loop: {e}")

finally:
    # Release resources
    cap.release()
    cv2.destroyAllWindows()