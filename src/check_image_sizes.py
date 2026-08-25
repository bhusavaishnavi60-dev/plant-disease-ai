import os
from PIL import Image

dataset_path = "data/color"

# Take the first class
classes = os.listdir(dataset_path)
first_class = classes[0]

class_path = os.path.join(dataset_path, first_class)

print("First class:", first_class)
print("Class path:", class_path)

# Get files
files = os.listdir(class_path)

print("Number of files:", len(files))
print("First 5 files:", files[:5])

# Open first image
first_image = os.path.join(class_path, files[0])

print("\nFirst image:", first_image)

image = Image.open(first_image)

print("Image size:", image.size)
print("Image mode:", image.mode)