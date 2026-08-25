import os
import tensorflow as tf
import numpy as np
from PIL import Image

# ==========================================
# SETTINGS
# ==========================================

MODEL_PATH = "models/mobilenetv2.keras"
TEST_PATH = "PlantDoc-Dataset/test"

IMG_SIZE = (224, 224)

# ==========================================
# CLASS NAMES
# ==========================================

class_names = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

# ==========================================
# LOAD MODEL
# ==========================================

print("\n==============================")
print("LOADING MODEL")
print("==============================")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# ==========================================
# FIND IMAGES
# ==========================================

image_extensions = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")

images = []

for root, dirs, files in os.walk(TEST_PATH):

    for file in files:

        if file.endswith(image_extensions):

            images.append(
                os.path.join(root, file)
            )

print("\nTotal PlantDoc test images found:", len(images))

# ==========================================
# TEST IMAGES
# ==========================================

print("\n==============================")
print("TESTING PLANTDOC IMAGES")
print("==============================")

for image_path in images[:20]:

    try:

        image = Image.open(image_path).convert("RGB")

        image = image.resize(IMG_SIZE)

        image_array = np.array(image)

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # MobileNetV2 preprocessing
        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )

        # Prediction
        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        best_index = int(
            np.argmax(predictions)
        )

        predicted_class = class_names[best_index]

        confidence = float(
            predictions[best_index] * 100
        )

        print("\n--------------------------------")
        print("Image:", os.path.basename(image_path))
        print("Actual Folder:", os.path.basename(os.path.dirname(image_path)))
        print("Predicted:", predicted_class)
        print(f"Confidence: {confidence:.2f}%")

    except Exception as e:

        print("\nError processing:")
        print(image_path)
        print(e)

print("\n==============================")
print("TESTING COMPLETED")
print("==============================")