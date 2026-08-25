import os
from PIL import Image

dataset_path = "data/color"

corrupted_images = []
total_images = 0

for class_name in os.listdir(dataset_path):

    class_path = os.path.join(dataset_path, class_name)

    if not os.path.isdir(class_path):
        continue

    for file_name in os.listdir(class_path):

        if not file_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        total_images += 1

        image_path = os.path.join(class_path, file_name)

        try:
            with Image.open(image_path) as image:
                image.verify()

        except Exception:
            corrupted_images.append(image_path)

print("Total images checked:", total_images)
print("Corrupted images:", len(corrupted_images))

if corrupted_images:
    print("\nCorrupted files:")
    for image in corrupted_images:
        print(image)
else:
    print("All images are healthy and readable!")