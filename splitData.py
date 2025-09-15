import os
import random
import shutil
from itertools import islice

# Paths
outputFolderPath = "./Face_anti_spoofing/Dataset/SplitData"
inputFolderPath = "./Face_anti_spoofing/Dataset/all"

# Split ratio
splitRatio = {"train": 0.7, "val": 0.2, "test": 0.1}
classes = ["fake", "real"]

# Remove output folder if exists
if os.path.exists(outputFolderPath):
    shutil.rmtree(outputFolderPath)

# Create required directories
os.makedirs(f"{outputFolderPath}/train/images", exist_ok=True)
os.makedirs(f"{outputFolderPath}/train/labels", exist_ok=True)
os.makedirs(f"{outputFolderPath}/val/images", exist_ok=True)
os.makedirs(f"{outputFolderPath}/val/labels", exist_ok=True)
os.makedirs(f"{outputFolderPath}/test/images", exist_ok=True)
os.makedirs(f"{outputFolderPath}/test/labels", exist_ok=True)

# Get all filenames (without extension)
allFiles = os.listdir(inputFolderPath)
uniqueNames = list(set(name.split('.')[0] for name in allFiles))

# Shuffle dataset
random.shuffle(uniqueNames)

# Determine split sizes
lenData = len(uniqueNames)
lenTrain = int(lenData * splitRatio['train'])
lenVal = int(lenData * splitRatio['val'])
lenTest = lenData - (lenTrain + lenVal)  # Ensure all data is used

# Split data
lengthToSplit = [lenTrain, lenVal, lenTest]
Input = iter(uniqueNames)
Output = [list(islice(Input, elem)) for elem in lengthToSplit]

print(f'Total Images: {lenData} \nSplit: {len(Output[0])} {len(Output[1])} {len(Output[2])}')

# List of possible image extensions
image_extensions = [".jpg", ".jpeg", ".png"]

# Function to find image file with any valid extension
def find_image_file(base_path, file_name):
    for ext in image_extensions:
        full_path = f"{base_path}/{file_name}{ext}"
        if os.path.exists(full_path):
            return full_path
    return None

# Copy images and labels
sequence = ['train', 'val', 'test']
for i, subset in enumerate(Output):
    for fileName in subset:
        image_path = find_image_file(inputFolderPath, fileName)
        label_path = f'{inputFolderPath}/{fileName}.txt'

        if image_path:
            shutil.copy(image_path, f'{outputFolderPath}/{sequence[i]}/images/{fileName}.jpg')
        else:
            print(f"Warning: No image found for {fileName}")

        if os.path.exists(label_path):
            shutil.copy(label_path, f'{outputFolderPath}/{sequence[i]}/labels/{fileName}.txt')
        else:
            print(f"Warning: No label found for {fileName}")

print("Split Process Completed...")

# Create data.yaml file
dataYaml = f"""path: ../Data
train: ../train/images
val: ../val/images
test: ../test/images

nc: {len(classes)}
names: {classes}
"""

with open(f"{outputFolderPath}/data.yaml", 'w') as f:
    f.write(dataYaml)

print("Data.yaml file Created...")
