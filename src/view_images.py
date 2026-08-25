import os
import matplotlib.pyplot as plt
from PIL import Image

dataset_path = "data/color"

classes = sorted([
    folder for folder in os.listdir(dataset_path)
    if os.path.isdir(os.path.join(dataset_path, folder))
])

# Select first 6 classes
selected_classes = classes[:6]

plt.figure(figsize=(12, 8))

for i, cls in enumerate(selected_classes):

    class_path = os.path.join(dataset_path, cls)

    images = [
        file for file in os.listdir(class_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    image_path = os.path.join(class_path, images[0])

    image = Image.open(image_path)

    plt.subplot(2, 3, i + 1)
    plt.imshow(image)
    plt.title(cls, fontsize=8)
    plt.axis("off")

plt.tight_layout()
plt.show()