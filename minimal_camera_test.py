import cv2
import time

# Open webcam
cap = cv2.VideoCapture(0)

# Check if camera opened successfully
if not cap.isOpened():
    print("Error: Camera not opened")
    exit()

# Wait a moment for camera to initialize
time.sleep(1)

count = 0
while count < 30:  # Try for 30 frames
    # Capture frame
    ret, frame = cap.read()

    # Check frame
    if not ret:
        print(f"Failed to capture frame {count}")
        time.sleep(0.1)
        continue

    print(f"Frame {count} captured successfully, shape: {frame.shape}")

    # Display frame
    cv2.imshow("Test Camera", frame)

    # Wait for 100ms
    key = cv2.waitKey(100)
    if key == ord('q'):
        break

    count += 1

# Release resources
cap.release()
cv2.destroyAllWindows()
print("Test completed")