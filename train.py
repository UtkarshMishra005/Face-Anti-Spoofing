
from ultralytics import YOLO

model = YOLO('models/yolov8n.pt')

def main():
    model.train(data='./Face_anti_spoofing/Dataset/SplitData/dataOffline.yaml', epochs=1)


if __name__ == '__main__':
    main()