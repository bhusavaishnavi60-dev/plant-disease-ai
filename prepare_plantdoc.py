import os
import shutil

# =========================================================
# PATHS
# =========================================================

SOURCE = "PlantDoc-Dataset/train"
DESTINATION = "data/plantdoc_mapped"

# =========================================================
# PLANTDOC → YOUR 38 CLASSES
# =========================================================

class_mapping = {

    # Apple
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Apple Scab Leaf": "Apple___Apple_scab",

    # Pepper
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",

    # Blueberry
    "Blueberry leaf": "Blueberry___healthy",

    # Cherry
    "Cherry leaf": "Cherry_(including_sour)___healthy",

    # Corn
    "Corn Gray leaf spot":
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",

    "Corn leaf blight":
        "Corn_(maize)___Northern_Leaf_Blight",

    "Corn rust leaf":
        "Corn_(maize)___Common_rust_",

    # Grape
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",

    # Peach
    "Peach leaf": "Peach___healthy",

    # Potato
    "Potato leaf early blight":
        "Potato___Early_blight",

    "Potato leaf late blight":
        "Potato___Late_blight",

    # Raspberry
    "Raspberry leaf": "Raspberry___healthy",

    # Soybean
    "Soyabean leaf": "Soybean___healthy",

    # Squash
    "Squash Powdery mildew leaf":
        "Squash___Powdery_mildew",

    # Strawberry
    "Strawberry leaf": "Strawberry___healthy",

    # Tomato
    "Tomato Early blight leaf":
        "Tomato___Early_blight",

    "Tomato leaf":
        "Tomato___healthy",

    "Tomato leaf bacterial spot":
        "Tomato___Bacterial_spot",

    "Tomato leaf late blight":
        "Tomato___Late_blight",

    "Tomato leaf mosaic virus":
        "Tomato___Tomato_mosaic_virus",

    "Tomato leaf yellow virus":
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus",

    "Tomato mold leaf":
        "Tomato___Leaf_Mold",

    "Tomato Septoria leaf spot":
        "Tomato___Septoria_leaf_spot",

    "Tomato two spotted spider mites leaf":
        "Tomato___Spider_mites Two-spotted_spider_mite"
}


# =========================================================
# CREATE DESTINATION
# =========================================================

os.makedirs(DESTINATION, exist_ok=True)


# =========================================================
# COPY IMAGES
# =========================================================

total_copied = 0

for source_class, target_class in class_mapping.items():

    source_folder = os.path.join(
        SOURCE,
        source_class
    )

    target_folder = os.path.join(
        DESTINATION,
        target_class
    )

    if not os.path.exists(source_folder):
        print("WARNING - Folder not found:", source_class)
        continue

    os.makedirs(
        target_folder,
        exist_ok=True
    )

    files = os.listdir(source_folder)

    copied = 0

    for filename in files:

        if filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):

            source_file = os.path.join(
                source_folder,
                filename
            )

            target_file = os.path.join(
                target_folder,
                filename
            )

            # Avoid overwriting files with same name
            if os.path.exists(target_file):

                name, extension = os.path.splitext(filename)

                counter = 1

                while os.path.exists(target_file):

                    new_name = (
                        f"{name}_{counter}{extension}"
                    )

                    target_file = os.path.join(
                        target_folder,
                        new_name
                    )

                    counter += 1

            shutil.copy2(
                source_file,
                target_file
            )

            copied += 1
            total_copied += 1

    print(
        f"{source_class} -> "
        f"{target_class}: {copied} images"
    )


# =========================================================
# RESULT
# =========================================================

print("\n===================================")
print("PlantDoc mapping completed!")
print("===================================")

print(
    "Total images copied:",
    total_copied
)

print(
    "Mapped dataset:",
    DESTINATION
)