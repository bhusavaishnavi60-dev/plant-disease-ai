# =========================================================
# ORIGINAL 38 MODEL CLASSES
# =========================================================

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


# =========================================================
# PLANTDOC → ORIGINAL MODEL CLASS
# =========================================================

plantdoc_to_model = {

    "Apple___Apple_scab":
        "Apple___Apple_scab",

    "Apple___Cedar_apple_rust":
        "Apple___Cedar_apple_rust",

    "Apple___healthy":
        "Apple___healthy",

    "Blueberry___healthy":
        "Blueberry___healthy",

    "Cherry_(including_sour)___healthy":
        "Cherry_(including_sour)___healthy",

    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot":
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",

    "Corn_(maize)___Common_rust_":
        "Corn_(maize)___Common_rust_",

    "Corn_(maize)___Northern_Leaf_Blight":
        "Corn_(maize)___Northern_Leaf_Blight",

    "Grape___Black_rot":
        "Grape___Black_rot",

    "Grape___healthy":
        "Grape___healthy",

    "Peach___healthy":
        "Peach___healthy",

    "Pepper,_bell___Bacterial_spot":
        "Pepper,_bell___Bacterial_spot",

    "Pepper,_bell___healthy":
        "Pepper,_bell___healthy",

    "Potato___Early_blight":
        "Potato___Early_blight",

    "Potato___Late_blight":
        "Potato___Late_blight",

    "Raspberry___healthy":
        "Raspberry___healthy",

    "Soybean___healthy":
        "Soybean___healthy",

    "Squash___Powdery_mildew":
        "Squash___Powdery_mildew",

    "Strawberry___healthy":
        "Strawberry___healthy",

    "Tomato___Bacterial_spot":
        "Tomato___Bacterial_spot",

    "Tomato___Early_blight":
        "Tomato___Early_blight",

    "Tomato___healthy":
        "Tomato___healthy",

    "Tomato___Late_blight":
        "Tomato___Late_blight",

    "Tomato___Leaf_Mold":
        "Tomato___Leaf_Mold",

    "Tomato___Septoria_leaf_spot":
        "Tomato___Septoria_leaf_spot",

    "Tomato___Spider_mites Two-spotted_spider_mite":
        "Tomato___Spider_mites Two-spotted_spider_mite",

    "Tomato___Tomato_mosaic_virus":
        "Tomato___Tomato_mosaic_virus",

    "Tomato___Tomato_Yellow_Leaf_Curl_Virus":
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus"
}


# =========================================================
# CREATE MODEL INDEX MAPPING
# =========================================================

model_index = {
    name: index
    for index, name in enumerate(class_names)
}


print("Total original model classes:", len(class_names))
print("PlantDoc mapped classes:", len(plantdoc_to_model))

print("\nPlantDoc class → Model index")

for plantdoc_class, model_class in plantdoc_to_model.items():

    print(
        plantdoc_class,
        "→",
        model_class,
        "→",
        model_index[model_class]
    )