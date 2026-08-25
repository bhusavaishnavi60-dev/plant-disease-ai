import os

dataset_path = "data/color"

classes = sorted([
    folder for folder in os.listdir(dataset_path)
    if os.path.isdir(os.path.join(dataset_path, folder))
])

print("Number of classes:", len(classes))

print("\nImages in each class:")

total_images = 0

for cls in classes:

    class_path = os.path.join(dataset_path, cls)

    images = [
        file for file in os.listdir(class_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    count = len(images)

    print(f"{cls}: {count}")

    total_images += count

print("\nTotal images:", total_images)