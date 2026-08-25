import tensorflow as tf
import numpy as np
import os


# ==========================================
# SETTINGS
# ==========================================

MODEL_PATH = "models/mobilenetv2_finetuned.keras"

IMAGE_PATH = "test_images/leaf.jpg"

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
# CHECK IMAGE
# ==========================================

if not os.path.exists(IMAGE_PATH):

    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )


# ==========================================
# LOAD MODEL
# ==========================================

print("Loading fine-tuned MobileNetV2 model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully!")


# ==========================================
# LOAD IMAGE
# ==========================================

image = tf.keras.utils.load_img(
    IMAGE_PATH,
    target_size=IMG_SIZE
)


image_array = tf.keras.utils.img_to_array(
    image
)


image_array = tf.expand_dims(
    image_array,
    axis=0
)


# ==========================================
# PREPROCESS IMAGE
# ==========================================

image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
    image_array
)


# ==========================================
# PREDICTION
# ==========================================

predictions = model.predict(
    image_array,
    verbose=0
)


probabilities = predictions[0]


# ==========================================
# GET TOP 3 PREDICTIONS
# ==========================================

top_3_indices = np.argsort(
    probabilities
)[-3:][::-1]


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n===================================")
print("🌿 PLANT DISEASE PREDICTION")
print("===================================")


for rank, index in enumerate(
    top_3_indices,
    start=1
):

    disease = class_names[index]

    confidence = probabilities[index] * 100

    print(
        f"{rank}. {disease}"
    )

    print(
        f"   Confidence: {confidence:.2f}%"
    )

    print()


# ==========================================
# FINAL PREDICTION
# ==========================================

best_index = top_3_indices[0]

best_disease = class_names[best_index]

best_confidence = probabilities[best_index] * 100


print("===================================")
print("FINAL PREDICTION")
print("===================================")


print(
    "Disease:",
    best_disease
)


print(
    f"Confidence: {best_confidence:.2f}%"
)


print("\n===================================")
print("PREDICTION COMPLETED")
print("===================================")