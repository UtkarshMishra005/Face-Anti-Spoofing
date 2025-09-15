import cv2

# Try all possible camera indices from 0 to 5
for i in range(6):
    print(f"Trying camera index {i}...")
    cap = cv2.VideoCapture(i)

    if cap.isOpened():
        print(f"Success! Camera index {i} is working.")
        ret, frame = cap.read()
        if ret:
            print(f"Successfully captured frame of size {frame.shape}")
            # Save a test image to verify
            cv2.imwrite(f"camera_{i}_test.jpg", frame)
        else:
            print(f"Camera {i} opened but couldn't read frame.")
    else:
        print(f"Failed to open camera {i}")

    cap.release()

print("Test completed.")