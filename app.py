# ============================================================
# 🌿 PLANT DISEASE AI
# AI-POWERED PLANT DISEASE DETECTION
# ============================================================

import os
import hashlib
from datetime import datetime
from io import BytesIO

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

from reportlab.lib.styles import getSampleStyleSheet


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Plant Disease AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #E8F5E9 0%,
        #F1F8E9 50%,
        #E8F5E9 100%
    );
}

.main-title {
    text-align: center;
    color: #1B5E20;
    font-size: 44px;
    font-weight: 800;
    margin-top: 10px;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #388E3C;
    font-size: 18px;
    font-weight: 500;
    margin-bottom: 30px;
}

.card {
    background: rgba(255,255,255,0.97);
    padding: 25px;
    border-radius: 20px;
    margin-top: 10px;
    margin-bottom: 10px;
    border: 1px solid #C8E6C9;
    box-shadow: 0 6px 20px rgba(27,94,32,0.12);
}

.small-title {
    color: #1B5E20;
    font-weight: 800;
    font-size: 24px;
    margin-bottom: 10px;
}

.upload-description {
    color: #555555;
    font-size: 16px;
    margin-top: 10px;
    margin-bottom: 5px;
    line-height: 1.6;
}

[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 2px dashed #4CAF50 !important;
    border-radius: 20px !important;
    padding: 20px !important;
    margin-top: 0px !important;
    margin-bottom: 25px !important;
    box-shadow: 0 6px 20px rgba(27,94,32,0.13) !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #F7FFF7 !important;
    border-radius: 15px !important;
    padding: 20px !important;
}

[data-testid="stFileUploader"]:hover {
    border-color: #1B5E20 !important;
    box-shadow: 0 8px 25px rgba(27,94,32,0.20) !important;
}

[data-testid="stFileUploader"] section {
    border: none !important;
}

[data-testid="stFileUploader"] button {
    background-color: #2E7D32 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 8px 20px !important;
}

[data-testid="stFileUploader"] button:hover {
    background-color: #1B5E20 !important;
    color: white !important;
}

.result-box {
    background: #FFFFFF;
    padding: 25px;
    border-radius: 18px;
    border-left: 7px solid #2E7D32;
    margin-top: 10px;
    margin-bottom: 20px;
    box-shadow: 0 5px 18px rgba(27,94,32,0.12);
}

.result-title {
    color: #1B5E20;
    font-size: 30px;
    font-weight: 800;
}

.feature-card {
    background: #FFFFFF;
    padding: 22px;
    border-radius: 17px;
    min-height: 165px;
    border: 1px solid #C8E6C9;
    box-shadow: 0 4px 15px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

.feature-card h3 {
    color: #2E7D32;
    font-size: 20px;
    margin-bottom: 10px;
}

.feature-card p {
    color: #555555;
    font-size: 15px;
    line-height: 1.6;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 15px;
    border-radius: 14px;
    border: 1px solid #C8E6C9;
    box-shadow: 0 3px 12px rgba(0,0,0,0.07);
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #E8F5E9,
        #F1F8E9
    );
}

[data-testid="stSidebar"] h1 {
    color: #1B5E20;
}

.stButton > button {
    border-radius: 10px !important;
    font-weight: 700 !important;
    border: 1px solid #2E7D32 !important;
}

.stButton > button:hover {
    border-color: #1B5E20 !important;
}

.stDownloadButton > button {
    background-color: #2E7D32 !important;
    color: white !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    border: none !important;
}

.stDownloadButton > button:hover {
    background-color: #1B5E20 !important;
}

[data-testid="stAlert"] {
    border-radius: 12px !important;
}

h1, h2, h3 {
    color: #1B5E20;
}

[data-testid="stImage"] img {
    border-radius: 16px;
}

[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

[data-testid="stProgressBar"] > div > div {
    background-color: #2E7D32;
}

</style>
""",
    unsafe_allow_html=True
)


# ============================================================
# PROJECT SETTINGS
# ============================================================

MODEL_PATH = "models/mobilenetv2_finetuned.keras"

IMG_SIZE = (224, 224)


# ============================================================
# PLANTVILLAGE 38 CLASSES
# ============================================================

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


# ============================================================
# DISEASE INFORMATION
# ============================================================

disease_info = {

    "Apple___Apple_scab": {
        "disease": "Apple Scab",
        "type": "Fungal Disease",
        "symptoms": "Olive-green to brown spots may appear on leaves and fruit. Severe infection can cause leaf drop and fruit blemishes.",
        "cause": "Caused by the fungus Venturia inaequalis.",
        "treatment": "Remove fallen and infected plant material where practical. Use an appropriate fungicide according to local agricultural recommendations.",
        "prevention": "Maintain orchard sanitation, remove fallen leaves, prune for good airflow and avoid prolonged leaf wetness.",
        "affected_part": "Leaves and fruits"
    },

    "Apple___Black_rot": {
        "disease": "Apple Black Rot",
        "type": "Fungal Disease",
        "symptoms": "Purple or brown leaf spots, fruit rot and dark sunken lesions may develop.",
        "cause": "Caused by the fungus Botryosphaeria obtusa.",
        "treatment": "Remove infected fruit and dead plant material. Follow appropriate disease-management practices for apple orchards.",
        "prevention": "Remove mummified fruit and dead wood. Maintain good orchard airflow and sanitation.",
        "affected_part": "Leaves, branches and fruits"
    },

    "Apple___Cedar_apple_rust": {
        "disease": "Cedar Apple Rust",
        "type": "Fungal Disease",
        "symptoms": "Yellow-orange spots develop on leaves and may later form dark structures on the underside.",
        "cause": "Caused by Gymnosporangium fungi and involves apple and cedar/juniper hosts.",
        "treatment": "Remove severely affected plant material where practical and use suitable fungicide programs when recommended.",
        "prevention": "Maintain orchard sanitation and manage alternate hosts where appropriate.",
        "affected_part": "Leaves and fruits"
    },

    "Apple___healthy": {
        "disease": "Healthy Apple",
        "type": "Healthy",
        "symptoms": "Leaves appear green and healthy without visible characteristic disease symptoms.",
        "cause": "No disease symptoms detected by the model.",
        "treatment": "Continue normal apple-tree care and regularly inspect leaves, branches and fruit.",
        "prevention": "Maintain proper watering, nutrition, pruning and orchard sanitation.",
        "affected_part": "None detected"
    },

    "Blueberry___healthy": {
        "disease": "Healthy Blueberry",
        "type": "Healthy",
        "symptoms": "Leaves appear healthy with normal green coloration and no characteristic disease symptoms.",
        "cause": "No disease symptoms detected by the model.",
        "treatment": "Continue normal blueberry care.",
        "prevention": "Maintain acidic soil, proper watering, sunlight and good airflow.",
        "affected_part": "None detected"
    },

    "Cherry_(including_sour)___Powdery_mildew": {
        "disease": "Cherry Powdery Mildew",
        "type": "Fungal Disease",
        "symptoms": "White powder-like fungal growth can appear on leaves and young shoots. Leaves may curl or become distorted.",
        "cause": "Caused by powdery mildew fungi.",
        "treatment": "Remove severely affected material where practical and use an appropriate fungicide according to local recommendations.",
        "prevention": "Maintain good airflow, avoid overcrowding and monitor new growth regularly.",
        "affected_part": "Leaves and young shoots"
    },

    "Cherry_(including_sour)___healthy": {
        "disease": "Healthy Cherry",
        "type": "Healthy",
        "symptoms": "Leaves appear healthy without characteristic disease symptoms.",
        "cause": "No disease symptoms detected by the model.",
        "treatment": "Continue normal cherry-tree care.",
        "prevention": "Maintain sunlight, appropriate watering, pruning and good airflow.",
        "affected_part": "None detected"
    },

    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "disease": "Corn Gray Leaf Spot",
        "type": "Fungal Disease",
        "symptoms": "Long rectangular gray to tan lesions develop between leaf veins.",
        "cause": "Caused primarily by Cercospora species.",
        "treatment": "Use appropriate disease-management practices and fungicides when recommended for the crop and local conditions.",
        "prevention": "Use resistant varieties where available, manage crop residue and maintain suitable crop rotation.",
        "affected_part": "Leaves"
    },

    "Corn_(maize)___Common_rust_": {
        "disease": "Corn Common Rust",
        "type": "Fungal Disease",
        "symptoms": "Small reddish-brown rust-colored pustules appear on leaves.",
        "cause": "Caused by the fungus Puccinia sorghi.",
        "treatment": "Use resistant varieties and appropriate fungicide management when necessary.",
        "prevention": "Use resistant cultivars and monitor fields during favorable conditions.",
        "affected_part": "Leaves"
    },

    "Corn_(maize)___Northern_Leaf_Blight": {
        "disease": "Corn Northern Leaf Blight",
        "type": "Fungal Disease",
        "symptoms": "Long gray-green to tan cigar-shaped lesions appear on leaves.",
        "cause": "Caused by the fungus Exserohilum turcicum.",
        "treatment": "Use resistant varieties and appropriate fungicide management where recommended.",
        "prevention": "Use resistant hybrids, rotate crops and manage infected crop residue.",
        "affected_part": "Leaves"
    },

    "Corn_(maize)___healthy": {
        "disease": "Healthy Corn",
        "type": "Healthy",
        "symptoms": "Leaves appear green and healthy without characteristic disease lesions.",
        "cause": "No disease symptoms detected by the model.",
        "treatment": "Continue normal crop management.",
        "prevention": "Maintain proper irrigation, nutrition, spacing and field sanitation.",
        "affected_part": "None detected"
    },

    "Grape___Black_rot": {
        "disease": "Grape Black Rot",
        "type": "Fungal Disease",
        "symptoms": "Brown circular leaf spots may develop, followed by dark lesions and shriveled black fruit.",
        "cause": "Caused by the fungus Guignardia bidwellii.",
        "treatment": "Remove infected fruit and plant debris. Use an appropriate fungicide program when recommended.",
        "prevention": "Remove mummified fruit, improve canopy airflow and maintain vineyard sanitation.",
        "affected_part": "Leaves and grapes"
    },

    "Grape___Esca_(Black_Measles)": {
        "disease": "Grape Esca (Black Measles)",
        "type": "Fungal Disease Complex",
        "symptoms": "Leaves can develop interveinal discoloration and fruit may develop dark spotting.",
        "cause": "Associated with a complex of wood-infecting fungi.",
        "treatment": "Remove severely affected plant material where practical and follow local vineyard disease-management recommendations.",
        "prevention": "Use clean planting material, protect pruning wounds and maintain vineyard sanitation.",
        "affected_part": "Leaves, shoots and fruit"
    },

    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "disease": "Grape Leaf Blight",
        "type": "Fungal Disease",
        "symptoms": "Dark brown to reddish spots can develop on leaves and may expand under favorable conditions.",
        "cause": "Associated with fungal infection caused by Isariopsis-related pathogens.",
        "treatment": "Remove affected material and use an appropriate fungicide where recommended.",
        "prevention": "Maintain good canopy ventilation and avoid prolonged leaf wetness.",
        "affected_part": "Leaves"
    },

    "Grape___healthy": {
        "disease": "Healthy Grape",
        "type": "Healthy",
        "symptoms": "Leaves appear healthy without characteristic disease symptoms.",
        "cause": "No disease symptoms detected by the model.",
        "treatment": "Continue normal vineyard care.",
        "prevention": "Maintain good sunlight, irrigation, pruning and canopy airflow.",
        "affected_part": "None detected"
    },

    "Orange___Haunglongbing_(Citrus_greening)": {
        "disease": "Citrus Huanglongbing (Citrus Greening)",
        "type": "Bacterial Disease",
        "symptoms": "Leaves may show uneven yellowing and blotchy mottling. Fruits may remain small or develop uneven coloration.",
        "cause": "Associated with Candidatus Liberibacter bacteria and spread primarily by psyllid insect vectors.",
        "treatment": "There is no simple curative treatment for infected trees. Follow local citrus disease-management recommendations and manage insect vectors.",
        "prevention": "Use healthy planting material, monitor psyllid populations and follow local citrus-health recommendations.",
        "affected_part": "Leaves, shoots and fruits"
    },

    "Peach___Bacterial_spot": {
        "disease": "Peach Bacterial Spot",
        "type": "Bacterial Disease",
        "symptoms": "Small dark or water-soaked spots may appear on leaves and fruit. Severe infection can cause premature leaf drop.",
        "cause": "Caused by Xanthomonas species.",
        "treatment": "Remove severely affected material where practical and follow locally recommended bacterial disease-management practices.",
        "prevention": "Use resistant varieties where available, maintain airflow and avoid unnecessary leaf wetness.",
        "affected_part": "Leaves and fruits"
    },

    "Peach___healthy": {
        "disease": "Healthy Peach",
        "type": "Healthy",
        "symptoms": "Leaves appear green and healthy without characteristic disease symptoms.",
        "cause": "No disease symptoms detected by the model.",
        "treatment": "Continue normal peach-tree care.",
        "prevention": "Maintain proper sunlight, watering, pruning and nutrition.",
        "affected_part": "None detected"
    },

    "Pepper,_bell___Bacterial_spot": {
        "disease": "Bell Pepper Bacterial Spot",
        "type": "Bacterial Disease",
        "symptoms": "Small dark water-soaked spots can appear on leaves, stems and fruit.",
        "cause": "Caused by Xanthomonas species.",
        "treatment": "Remove severely infected material and follow suitable bacterial disease-management practices.",
        "prevention": "Use clean seed and planting material, avoid overhead irrigation and maintain field sanitation.",
        "affected_part": "Leaves, stems and fruits"
    },

    "Pepper,_bell___healthy": {
        "disease": "Healthy Bell Pepper",
        "type": "Healthy",
        "symptoms": "Leaves appear green and healthy without characteristic disease symptoms.",
        "cause": "No disease symptoms detected by the model.",
        "treatment": "Continue normal pepper plant care.",
        "prevention": "Provide adequate sunlight, irrigation, nutrition and good airflow.",
        "affected_part": "None detected"
    },

    "Potato___Early_blight": {
        "disease": "Potato Early Blight",
        "type": "Fungal Disease",
        "symptoms": "Dark brown circular lesions with concentric rings may develop on older leaves.",
        "cause": "Caused mainly by Alternaria solani.",
        "treatment": "Remove severely affected leaves where practical and use an appropriate fungicide according to local recommendations.",
        "prevention": "Use healthy planting material, rotate crops, manage crop residue and avoid prolonged leaf wetness.",
        "affected_part": "Leaves and tubers"
    },

    "Potato___Late_blight": {
        "disease": "Potato Late Blight",
        "type": "Fungal Disease",
        "symptoms": "Water-soaked dark lesions can rapidly enlarge on leaves. Tubers may also develop brown or dark rot.",
        "cause": "Caused by Phytophthora infestans.",
        "treatment": "Remove infected material where practical and use locally recommended late-blight management measures.",
        "prevention": "Avoid prolonged leaf wetness, use healthy seed tubers and monitor disease-favorable conditions.",
        "affected_part": "Leaves and tubers"
    },

    "Potato___healthy": {
        "disease": "Healthy Potato",
        "type": "Healthy",
        "symptoms": "Leaves appear healthy without characteristic disease symptoms.",
        "cause": "No disease symptoms detected by the model.",
        "treatment": "Continue normal potato crop management.",
        "prevention": "Maintain good soil drainage, proper irrigation and crop rotation.",
        "affected_part": "None detected"
    },

    "Raspberry___healthy": {
        "disease": "Healthy Raspberry",
        "type": "Healthy",
        "symptoms": "Leaves appear healthy without characteristic disease symptoms.",
        "cause": "No disease symptoms detected by the model.",
        "treatment": "Continue normal raspberry plant care.",
        "prevention": "Maintain good sunlight, watering, soil drainage and airflow.",
        "affected_part": "None detected"
    },

    "Soybean___healthy": {
        "disease": "Healthy Soybean",
        "type": "Healthy",
        "symptoms": "Leaves appear healthy without characteristic disease symptoms.",
        "cause": "No disease symptoms detected by the model.",
        "treatment": "Continue normal crop management.",
        "prevention": "Maintain proper irrigation, soil fertility, spacing and pest monitoring.",
        "affected_part": "None detected"
    },

    "Squash___Powdery_mildew": {
        "disease": "Squash Powdery Mildew",
        "type": "Fungal Disease",
        "symptoms": "White powder-like patches develop on leaves and stems. Severely affected leaves may yellow and decline.",
        "cause": "Caused by powdery mildew fungi.",
        "treatment": "Remove severely affected leaves where practical and use an appropriate fungicide according to local recommendations.",
        "prevention": "Maintain airflow, avoid overcrowding and monitor plants regularly.",
        "affected_part": "Leaves and stems"
    },

    "Strawberry___Leaf_scorch": {
        "disease": "Strawberry Leaf Scorch",
        "type": "Fungal Disease",
        "symptoms": "Small dark purple or reddish spots develop on leaves and may enlarge, giving the leaf a scorched appearance.",
        "cause": "Caused by the fungus Diplocarpon earlianum.",
        "treatment": "Remove severely affected leaves and use appropriate disease-management practices.",
        "prevention": "Improve airflow, avoid prolonged leaf wetness and remove infected plant debris.",
        "affected_part": "Leaves"
    },

    "Strawberry___healthy": {
        "disease": "Healthy Strawberry",
        "type": "Healthy",
        "symptoms": "Leaves appear healthy without characteristic disease symptoms.",
        "cause": "No disease symptoms detected by the model.",
        "treatment": "Continue normal strawberry care.",
        "prevention": "Maintain proper irrigation, sunlight, nutrition and good airflow.",
        "affected_part": "None detected"
    },

    "Tomato___Bacterial_spot": {
        "disease": "Tomato Bacterial Spot",
        "type": "Bacterial Disease",
        "symptoms": "Small dark spots may develop on leaves, stems and fruit. Severe infections can cause leaf loss.",
        "cause": "Caused by Xanthomonas species.",
        "treatment": "Remove severely infected material where practical and follow locally recommended bacterial disease-management practices.",
        "prevention": "Use clean seed and transplants, avoid overhead watering and maintain good field sanitation.",
        "affected_part": "Leaves, stems and fruits"
    },

    "Tomato___Early_blight": {
        "disease": "Tomato Early Blight",
        "type": "Fungal Disease",
        "symptoms": "Dark brown circular spots with concentric rings commonly appear on older leaves.",
        "cause": "Caused mainly by Alternaria solani.",
        "treatment": "Remove severely affected leaves and use an appropriate fungicide according to local recommendations.",
        "prevention": "Avoid overhead watering, maintain plant spacing and remove infected plant debris.",
        "affected_part": "Leaves, stems and fruits"
    },

    "Tomato___Late_blight": {
        "disease": "Tomato Late Blight",
        "type": "Fungal Disease",
        "symptoms": "Dark water-soaked lesions can rapidly enlarge on leaves and stems. Fruit may also become affected.",
        "cause": "Caused by Phytophthora infestans.",
        "treatment": "Remove infected material where practical and follow locally recommended late-blight management practices.",
        "prevention": "Reduce prolonged leaf wetness, maintain airflow and avoid working with wet foliage.",
        "affected_part": "Leaves, stems and fruits"
    },

    "Tomato___Leaf_Mold": {
        "disease": "Tomato Leaf Mold",
        "type": "Fungal Disease",
        "symptoms": "Yellow patches appear on the upper leaf surface while olive-green to gray fungal growth can develop underneath.",
        "cause": "Caused by the fungus Passalora fulva.",
        "treatment": "Remove severely affected leaves and improve ventilation. Use an appropriate fungicide where recommended.",
        "prevention": "Reduce humidity, increase airflow and avoid overcrowding.",
        "affected_part": "Leaves"
    },

    "Tomato___Septoria_leaf_spot": {
        "disease": "Tomato Septoria Leaf Spot",
        "type": "Fungal Disease",
        "symptoms": "Small circular spots with dark margins and lighter centers appear mainly on older leaves.",
        "cause": "Caused by the fungus Septoria lycopersici.",
        "treatment": "Remove affected lower leaves and infected debris. Use suitable fungicide management when recommended.",
        "prevention": "Avoid overhead watering, maintain spacing and remove infected plant debris.",
        "affected_part": "Leaves"
    },

    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "disease": "Tomato Two-Spotted Spider Mite",
        "type": "Pest",
        "symptoms": "Fine stippling or yellow speckling appears on leaves. Webbing may be visible during severe infestations.",
        "cause": "Feeding damage caused by two-spotted spider mites.",
        "treatment": "Use appropriate integrated pest-management practices and suitable mite-control products where necessary.",
        "prevention": "Monitor leaves regularly, reduce plant stress and encourage beneficial predators where appropriate.",
        "affected_part": "Leaves"
    },

    "Tomato___Target_Spot": {
        "disease": "Tomato Target Spot",
        "type": "Fungal Disease",
        "symptoms": "Brown circular lesions with concentric rings may appear on leaves, stems and fruit.",
        "cause": "Caused by Corynespora cassiicola.",
        "treatment": "Remove severely infected material and use appropriate fungicide management when recommended.",
        "prevention": "Maintain good airflow, avoid prolonged leaf wetness and remove infected debris.",
        "affected_part": "Leaves, stems and fruits"
    },

    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "disease": "Tomato Yellow Leaf Curl Virus",
        "type": "Viral Disease",
        "symptoms": "Leaves may curl upward, become yellow and remain small. Plants may show reduced growth.",
        "cause": "Caused by Tomato yellow leaf curl virus and commonly spread by whiteflies.",
        "treatment": "There is no direct cure for infected plants. Remove severely infected plants where appropriate and manage whitefly populations.",
        "prevention": "Use healthy planting material, monitor whiteflies and use appropriate vector-management practices.",
        "affected_part": "Leaves and whole plant"
    },

    "Tomato___Tomato_mosaic_virus": {
        "disease": "Tomato Mosaic Virus",
        "type": "Viral Disease",
        "symptoms": "Leaves may show green and light-green mosaic patterns, distortion and reduced growth.",
        "cause": "Caused by Tomato mosaic virus.",
        "treatment": "There is no direct cure. Remove severely infected plants and maintain strict sanitation.",
        "prevention": "Use clean seed, sanitize tools and hands and avoid spreading plant sap between plants.",
        "affected_part": "Leaves and whole plant"
    },

    "Tomato___healthy": {
        "disease": "Healthy Tomato",
        "type": "Healthy",
        "symptoms": "Leaves appear green and healthy without characteristic disease symptoms.",
        "cause": "No disease symptoms detected by the model.",
        "treatment": "Continue normal tomato plant care.",
        "prevention": "Maintain appropriate sunlight, watering, nutrition, spacing and airflow.",
        "affected_part": "None detected"
    }
}


# ============================================================
# PLANT CARE DATABASE
# ============================================================

plant_care = {

    "Apple": {
        "sunlight": "Full sunlight, generally around 6–8 hours daily.",
        "watering": "Water deeply when needed and avoid prolonged waterlogging.",
        "fertilizer": "Use a balanced fruit-tree fertilizer based on soil and tree needs.",
        "soil": "Well-drained fertile soil.",
        "tip": "Prune appropriately to improve sunlight penetration and airflow."
    },

    "Blueberry": {
        "sunlight": "Full sunlight is preferred.",
        "watering": "Keep the soil consistently moist but not waterlogged.",
        "fertilizer": "Use fertilizer suitable for acid-loving plants.",
        "soil": "Acidic, organic-rich and well-drained soil.",
        "tip": "Maintain suitable soil acidity and use mulch to conserve moisture."
    },

    "Cherry_(including_sour)": {
        "sunlight": "Full sunlight.",
        "watering": "Water deeply during dry periods while avoiding waterlogging.",
        "fertilizer": "Use an appropriate fruit-tree fertilizer.",
        "soil": "Well-drained fertile soil.",
        "tip": "Prune appropriately to maintain good airflow."
    },

    "Corn_(maize)": {
        "sunlight": "Full sunlight.",
        "watering": "Provide regular moisture, especially during important growth stages.",
        "fertilizer": "Use balanced crop nutrition based on soil requirements.",
        "soil": "Fertile, well-drained soil.",
        "tip": "Avoid prolonged drought stress and maintain appropriate crop spacing."
    },

    "Grape": {
        "sunlight": "Full sunlight.",
        "watering": "Water deeply while avoiding waterlogged soil.",
        "fertilizer": "Use balanced vineyard nutrition according to soil needs.",
        "soil": "Well-drained soil.",
        "tip": "Prune and train vines to maintain good canopy airflow."
    },

    "Orange": {
        "sunlight": "Full sunlight.",
        "watering": "Water deeply when needed, especially during dry conditions.",
        "fertilizer": "Use fertilizer formulated for citrus trees.",
        "soil": "Well-drained soil.",
        "tip": "Monitor leaves regularly for pests and disease symptoms."
    },

    "Peach": {
        "sunlight": "Full sunlight.",
        "watering": "Provide consistent moisture without waterlogging.",
        "fertilizer": "Use an appropriate fruit-tree fertilizer.",
        "soil": "Well-drained fertile soil.",
        "tip": "Prune appropriately to maintain airflow and sunlight."
    },

    "Pepper,_bell": {
        "sunlight": "Around 6–8 hours of sunlight.",
        "watering": "Keep soil evenly moist without excessive watering.",
        "fertilizer": "Use balanced vegetable fertilizer according to soil needs.",
        "soil": "Fertile, well-drained soil.",
        "tip": "Avoid waterlogging and maintain good airflow."
    },

    "Potato": {
        "sunlight": "Around 6–8 hours of sunlight.",
        "watering": "Keep soil evenly moist but avoid waterlogging.",
        "fertilizer": "Use suitable fertilizer based on soil requirements.",
        "soil": "Loose, fertile and well-drained soil.",
        "tip": "Maintain good soil drainage and avoid prolonged wet foliage."
    },

    "Raspberry": {
        "sunlight": "Full sunlight is preferred.",
        "watering": "Provide consistent moisture, especially during fruit development.",
        "fertilizer": "Use fertilizer appropriate for berry crops.",
        "soil": "Well-drained soil rich in organic matter.",
        "tip": "Remove weak or damaged canes and maintain good airflow."
    },

    "Soybean": {
        "sunlight": "Full sunlight.",
        "watering": "Provide adequate moisture during important growth stages.",
        "fertilizer": "Follow soil-test-based nutrient recommendations.",
        "soil": "Fertile and well-drained soil.",
        "tip": "Monitor regularly for pests and disease symptoms."
    },

    "Squash": {
        "sunlight": "Full sunlight.",
        "watering": "Water consistently at the soil level.",
        "fertilizer": "Use balanced vegetable fertilizer.",
        "soil": "Rich, fertile and well-drained soil.",
        "tip": "Avoid prolonged leaf wetness and provide enough space between plants."
    },

    "Strawberry": {
        "sunlight": "Full sunlight.",
        "watering": "Provide regular moisture without waterlogging.",
        "fertilizer": "Use fertilizer suitable for strawberry and berry crops.",
        "soil": "Well-drained, fertile soil.",
        "tip": "Avoid prolonged wet foliage and maintain good airflow around plants."
    },

    "Tomato": {
        "sunlight": "Around 6–8 hours of sunlight.",
        "watering": "Water consistently, preferably at the soil level, and avoid prolonged wet foliage.",
        "fertilizer": "Use balanced tomato/vegetable fertilizer according to plant growth stage.",
        "soil": "Fertile, well-drained soil rich in organic matter.",
        "tip": "Maintain good spacing and airflow between plants."
    }
}


# ============================================================
# SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction_id" not in st.session_state:
    st.session_state.last_prediction_id = None


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        return None

    try:
        return tf.keras.models.load_model(MODEL_PATH)

    except Exception as e:
        st.error(f"Model loading error: {e}")
        return None


# ============================================================
# PDF REPORT
# ============================================================

def create_pdf_report(
    plant,
    disease,
    confidence,
    status,
    treatment,
    prevention,
    symptoms
):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer
    )

    styles = getSampleStyleSheet()

    story = [

        Paragraph(
            "Plant Disease AI Report",
            styles["Title"]
        ),

        Spacer(1, 15),

        Paragraph(
            f"Date: {datetime.now().strftime('%d-%m-%Y %I:%M %p')}",
            styles["Normal"]
        ),

        Spacer(1, 10),

        Paragraph(
            f"Plant: {plant}",
            styles["Normal"]
        ),

        Spacer(1, 8),

        Paragraph(
            f"Prediction: {disease}",
            styles["Normal"]
        ),

        Spacer(1, 8),

        Paragraph(
            f"Confidence: {confidence:.2f}%",
            styles["Normal"]
        ),

        Spacer(1, 8),

        Paragraph(
            f"Status: {status}",
            styles["Normal"]
        ),

        Spacer(1, 12),

        Paragraph(
            "Symptoms:",
            styles["Heading3"]
        ),

        Paragraph(
            symptoms,
            styles["Normal"]
        ),

        Spacer(1, 10),

        Paragraph(
            "Treatment / Control:",
            styles["Heading3"]
        ),

        Paragraph(
            treatment,
            styles["Normal"]
        ),

        Spacer(1, 10),

        Paragraph(
            "Prevention:",
            styles["Heading3"]
        ),

        Paragraph(
            prevention,
            styles["Normal"]
        )
    ]

    document.build(story)

    buffer.seek(0)

    return buffer


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🌿 Plant Disease AI")

page = st.sidebar.radio(
    "Select Section",
    [
        "🏠 Home & Detection",
        "📊 Model Performance",
        "📚 Disease Library",
        "🕒 Prediction History",
        "ℹ️ About Project"
    ]
)


# ============================================================
# HOME & DETECTION
# ============================================================

if page == "🏠 Home & Detection":

    st.markdown(
        '<div class="main-title">🌿 Plant Disease AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered plant disease detection using Deep Learning</div>',
        unsafe_allow_html=True
    )


    # ========================================================
    # UPLOAD CARD
    # ========================================================

    # IMPORTANT:
    # There are NO blank lines inside this HTML block.
    # This prevents Streamlit from displaying the HTML as code.

    st.markdown(
        """<div class="card"><div class="small-title">📷 Upload Plant Leaf Image</div><div class="upload-description">Upload a clear JPG, JPEG or PNG image of a plant leaf to analyze its health condition using Artificial Intelligence.</div></div>""",
        unsafe_allow_html=True
    )


    # ========================================================
    # IMAGE UPLOADER
    # ========================================================

    uploaded_file = st.file_uploader(
        "🌿 Choose a leaf image",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear plant leaf image for AI disease detection."
    )


    # ========================================================
    # NO IMAGE
    # ========================================================

    if uploaded_file is None:

        st.info(
            "👆 Please upload a plant leaf image above to start detection."
        )

        st.markdown(
            "## 🌱 Application Features"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.markdown(
                """
                <div class="feature-card">
                <h3>🔍 Disease Detection</h3>
                <p>
                Detect plant diseases using the trained
                MobileNetV2 deep learning model.
                </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:

            st.markdown(
                """
                <div class="feature-card">
                <h3>📊 AI Analysis</h3>
                <p>
                View prediction confidence, top predictions,
                charts and risk level.
                </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col3:

            st.markdown(
                """
                <div class="feature-card">
                <h3>🌿 Plant Guidance</h3>
                <p>
                Get disease information, treatment suggestions,
                prevention and plant-care information.
                </p>
                </div>
                """,
                unsafe_allow_html=True
            )


        col4, col5, col6 = st.columns(3)

        with col4:

            st.markdown(
                """
                <div class="feature-card">
                <h3>📚 Disease Library</h3>
                <p>
                Explore information about all 38
                supported plant-health classes.
                </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col5:

            st.markdown(
                """
                <div class="feature-card">
                <h3>📄 PDF Reports</h3>
                <p>
                Generate and download a report
                for every prediction.
                </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col6:

            st.markdown(
                """
                <div class="feature-card">
                <h3>🕒 Prediction History</h3>
                <p>
                Keep track of previous predictions
                and export them as CSV.
                </p>
                </div>
                """,
                unsafe_allow_html=True
            )


    # ========================================================
    # IMAGE UPLOADED
    # ========================================================

    else:

        model = load_model()

        if model is None:

            st.error(
                "❌ Trained model was not found."
            )

            st.write(
                "Expected model location:"
            )

            st.code(
                "models/mobilenetv2_finetuned.keras"
            )

            st.stop()


        # ====================================================
        # READ IMAGE
        # ====================================================

        try:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

        except Exception:

            st.error(
                "❌ Unable to read this image. Please upload a valid JPG, JPEG or PNG file."
            )

            st.stop()


        # ====================================================
        # IMAGE DISPLAY
        # ====================================================

        st.markdown(
            "## 📷 Uploaded Leaf Image"
        )

        image_col1, image_col2 = st.columns(
            [1, 2]
        )

        with image_col1:

            st.image(
                image,
                caption="Uploaded Plant Leaf",
                use_container_width=True
            )

        with image_col2:

            st.markdown(
                "### 🌿 Image Information"
            )

            info1, info2 = st.columns(2)

            with info1:

                st.metric(
                    "Image Width",
                    f"{image.width}px"
                )

            with info2:

                st.metric(
                    "Image Height",
                    f"{image.height}px"
                )

            st.write(
                f"**File Name:** {uploaded_file.name}"
            )

            st.write(
                f"**File Type:** {uploaded_file.type}"
            )


        # ====================================================
        # IMAGE PREPROCESSING
        # ====================================================

        resized_image = image.resize(
            IMG_SIZE
        )

        image_array = np.array(
            resized_image,
            dtype=np.float32
        )

        image_batch = np.expand_dims(
            image_array,
            axis=0
        )

        processed_image = (
            tf.keras.applications.mobilenet_v2
            .preprocess_input(
                image_batch
            )
        )


        # ====================================================
        # PREDICTION
        # ====================================================

        with st.spinner(
            "🤖 AI is analyzing the plant leaf..."
        ):

            prediction = model.predict(
                processed_image,
                verbose=0
            )[0]


        # ====================================================
        # MODEL OUTPUT CHECK
        # ====================================================

        if len(prediction) != len(class_names):

            st.error(
                f"""
                ❌ Model output contains {len(prediction)} classes,
                but the application has {len(class_names)} class names.

                Please check that this is the correct trained model.
                """
            )

            st.stop()


        # ====================================================
        # PREDICTION
        # ====================================================

        predicted_index = int(
            np.argmax(prediction)
        )

        confidence = float(
            prediction[predicted_index] * 100
        )

        disease = class_names[
            predicted_index
        ]

        plant = disease.split(
            "___"
        )[0]


        # ====================================================
        # INFORMATION
        # ====================================================

        info = disease_info.get(
            disease,
            {
                "disease": disease.replace(
                    "___",
                    " → "
                ),
                "type": "Unknown",
                "symptoms": "Information not available.",
                "cause": "Information not available.",
                "treatment": "Please consult a qualified agricultural expert.",
                "prevention": "Maintain general plant hygiene and monitor the plant.",
                "affected_part": "Unknown"
            }
        )


        # ====================================================
        # STATUS
        # ====================================================

        if "healthy" in disease.lower():

            status = "Healthy 🌱"

        else:

            status = "Disease Detected ⚠️"


        # ====================================================
        # SEVERITY
        # ====================================================

        if "healthy" in disease.lower():

            severity = "Low Risk"

        elif confidence >= 90:

            severity = "High Risk"

        elif confidence >= 75:

            severity = "Medium Risk"

        else:

            severity = "Low Confidence"


        # ====================================================
        # AI PREDICTION
        # ====================================================

        st.markdown(
            "## 🎯 AI Prediction"
        )

        st.markdown(
            f"""
            <div class="result-box">
                <div class="result-title">
                    🌿 {info["disease"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


        # ====================================================
        # DETAILS
        # ====================================================

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "🌱 Plant",
                plant
            )

        with col2:

            st.metric(
                "🦠 Disease Type",
                info["type"]
            )

        with col3:

            st.metric(
                "🎯 Confidence",
                f"{confidence:.2f}%"
            )

        with col4:

            st.metric(
                "⚠️ Risk Level",
                severity
            )


        # ====================================================
        # STATUS
        # ====================================================

        if "healthy" in disease.lower():

            st.success(
                "🟢 HEALTHY — The model classified this leaf as healthy."
            )

        else:

            st.warning(
                "⚠️ DISEASE DETECTED — Please review the information below."
            )


        # ====================================================
        # CONFIDENCE
        # ====================================================

        st.markdown(
            "## 🎯 Prediction Confidence"
        )

        st.progress(
            min(
                max(
                    confidence / 100,
                    0.0
                ),
                1.0
            )
        )

        st.write(
            f"The model confidence for this prediction is **{confidence:.2f}%**."
        )


        # ====================================================
        # DISEASE INFORMATION
        # ====================================================

        st.markdown(
            "## 🩺 Disease Information"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(
                "### 🔴 Symptoms"
            )

            st.info(
                info["symptoms"]
            )

            st.markdown(
                "### 🦠 Cause"
            )

            st.info(
                info["cause"]
            )

            st.markdown(
                "### 🌿 Affected Part"
            )

            st.info(
                info["affected_part"]
            )

        with col2:

            st.markdown(
                "### 💊 Treatment / Control"
            )

            st.info(
                info["treatment"]
            )

            st.markdown(
                "### 🛡️ Prevention"
            )

            st.success(
                info["prevention"]
            )


        # ====================================================
        # PLANT CARE GUIDE
        # ====================================================

        st.markdown(
            "## 🌱 Plant Care Guide"
        )

        if plant in plant_care:

            care = plant_care[
                plant
            ]

            col1, col2 = st.columns(2)

            with col1:

                st.markdown(
                    f"☀️ **Sunlight:** {care['sunlight']}"
                )

                st.markdown(
                    f"💧 **Watering:** {care['watering']}"
                )

                st.markdown(
                    f"🌿 **Fertilizer:** {care['fertilizer']}"
                )

            with col2:

                st.markdown(
                    f"🌍 **Soil:** {care['soil']}"
                )

                st.markdown(
                    f"🌱 **Care Tip:** {care['tip']}"
                )

        else:

            st.info(
                "Plant-care information is not available."
            )


        # ====================================================
        # TOP 3 PREDICTIONS
        # ====================================================

        st.markdown(
            "## 📊 Top 3 AI Predictions"
        )

        top_indices = np.argsort(
            prediction
        )[-3:][::-1]

        top_predictions = []

        for i in top_indices:

            prediction_name = class_names[
                i
            ].replace(
                "___",
                " → "
            )

            top_predictions.append(
                {
                    "Prediction": prediction_name,
                    "Confidence (%)": round(
                        float(
                            prediction[i] * 100
                        ),
                        2
                    )
                }
            )


        confidence_df = pd.DataFrame(
            top_predictions
        )


        st.dataframe(
            confidence_df,
            use_container_width=True,
            hide_index=True
        )


        # ====================================================
        # BAR CHART
        # ====================================================

        st.markdown(
            "### 📈 Confidence Comparison"
        )

        chart_df = confidence_df.set_index(
            "Prediction"
        )

        st.bar_chart(
            chart_df
        )


        # ====================================================
        # PIE CHART
        # ====================================================

        st.markdown(
            "### 🥧 Prediction Distribution"
        )

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.pie(
            confidence_df["Confidence (%)"],
            labels=confidence_df["Prediction"],
            autopct="%1.1f%%"
        )

        ax.set_title(
            "Top 3 Model Predictions"
        )

        st.pyplot(
            fig
        )

        plt.close(fig)


        # ====================================================
        # SEVERITY
        # ====================================================

        st.markdown(
            "## ⚠️ Disease Severity Meter"
        )

        if "healthy" in disease.lower():

            st.success(
                "🟢 LOW RISK — Healthy prediction."
            )

        elif confidence >= 90:

            st.error(
                "🔴 HIGH RISK — High-confidence disease prediction."
            )

        elif confidence >= 75:

            st.warning(
                "🟡 MEDIUM RISK — Moderate-confidence disease prediction."
            )

        else:

            st.info(
                "🔵 LOW CONFIDENCE — Consider uploading a clearer leaf image."
            )


        # ====================================================
        # HISTORY
        # ====================================================

        image_bytes = uploaded_file.getvalue()

        prediction_id = hashlib.md5(
            image_bytes
        ).hexdigest()


        if (
            st.session_state.last_prediction_id
            != prediction_id
        ):

            history_record = {

                "Time": datetime.now().strftime(
                    "%d-%b-%Y %I:%M %p"
                ),

                "Plant": plant,

                "Prediction": info["disease"],

                "Confidence": f"{confidence:.2f}%",

                "Status": status,

                "Severity": severity,

                "Image": uploaded_file.name
            }

            st.session_state.history.append(
                history_record
            )

            st.session_state.last_prediction_id = (
                prediction_id
            )


        # ====================================================
        # PDF REPORT
        # ====================================================

        st.markdown(
            "## 📄 Download Report"
        )

        pdf = create_pdf_report(
            plant,
            info["disease"],
            confidence,
            status,
            info["treatment"],
            info["prevention"],
            info["symptoms"]
        )


        st.download_button(
            label="📄 Download PDF Report",
            data=pdf,
            file_name=f"{plant}_Plant_Disease_Report.pdf",
            mime="application/pdf"
        )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "📊 Model Performance":

    st.markdown(
        '<div class="main-title">📊 Model Performance</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Performance of the trained plant disease classification model</div>',
        unsafe_allow_html=True
    )


    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Training Accuracy",
            "93.22%"
        )

    with col2:

        st.metric(
            "Validation Accuracy",
            "94.73%"
        )

    with col3:

        st.metric(
            "Test Accuracy",
            "94.69%"
        )

    with col4:

        st.metric(
            "Test Loss",
            "0.1662"
        )


    st.markdown(
        "## 🧠 Model Details"
    )


    details_df = pd.DataFrame(
        {
            "Parameter": [
                "Model",
                "Architecture",
                "Framework",
                "Input Image",
                "Classes",
                "Dataset",
                "Batch Size",
                "Training Epochs"
            ],

            "Value": [
                "MobileNetV2 Fine-Tuned",
                "CNN / Transfer Learning",
                "TensorFlow / Keras",
                "224 × 224",
                "38",
                "PlantVillage",
                "32",
                "5"
            ]
        }
    )


    st.dataframe(
        details_df,
        use_container_width=True,
        hide_index=True
    )


    st.markdown(
        "## 📈 Accuracy Comparison"
    )


    accuracy_df = pd.DataFrame(
        {
            "Dataset": [
                "Training",
                "Validation",
                "Test"
            ],

            "Accuracy": [
                93.22,
                94.73,
                94.69
            ]
        }
    )


    st.bar_chart(
        accuracy_df.set_index(
            "Dataset"
        )
    )


    st.markdown(
        "## 🔬 Model Overview"
    )


    st.info(
        """
        The application uses a fine-tuned MobileNetV2 model
        for plant leaf image classification.

        MobileNetV2 provides a lightweight convolutional
        architecture suitable for image classification.

        Transfer learning allows the model to reuse visual
        features learned from a large image dataset and adapt
        them to the PlantVillage plant disease classes.
        """
    )


    st.markdown(
        "## 🌿 Dataset"
    )


    dataset_col1, dataset_col2 = st.columns(2)

    with dataset_col1:

        st.metric(
            "Number of Classes",
            "38"
        )

    with dataset_col2:

        st.metric(
            "Dataset",
            "PlantVillage"
        )


# ============================================================
# DISEASE LIBRARY
# ============================================================

elif page == "📚 Disease Library":

    st.markdown(
        '<div class="main-title">📚 Disease Library</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Explore plant disease information and care guidance</div>',
        unsafe_allow_html=True
    )


    st.write(
        "Explore disease information for all 38 PlantVillage classes."
    )


    search_text = st.text_input(
        "🔎 Search plant or disease"
    )


    if search_text:

        results = [
            name
            for name in class_names
            if (
                search_text.lower()
                in name.lower()
            )
            or (
                search_text.lower()
                in disease_info.get(
                    name,
                    {}
                ).get(
                    "disease",
                    ""
                ).lower()
            )
        ]

    else:

        results = class_names


    st.write(
        f"Showing {len(results)} class(es)"
    )


    if results:

        selected_class = st.selectbox(
            "Select a plant disease",
            results,
            format_func=lambda x:
                disease_info.get(
                    x,
                    {}
                ).get(
                    "disease",
                    x.replace(
                        "___",
                        " → "
                    )
                )
        )


        selected_info = disease_info.get(
            selected_class
        )


        if selected_info:

            plant_name = selected_class.split(
                "___"
            )[0]


            st.markdown(
                f"## 🌿 {selected_info['disease']}"
            )


            col1, col2, col3 = st.columns(3)


            with col1:

                st.metric(
                    "Plant",
                    plant_name
                )


            with col2:

                st.metric(
                    "Type",
                    selected_info["type"]
                )


            with col3:

                st.metric(
                    "Affected Part",
                    selected_info["affected_part"]
                )


            st.markdown(
                "### 🔴 Symptoms"
            )

            st.info(
                selected_info["symptoms"]
            )


            st.markdown(
                "### 🦠 Cause"
            )

            st.info(
                selected_info["cause"]
            )


            st.markdown(
                "### 💊 Treatment / Control"
            )

            st.info(
                selected_info["treatment"]
            )


            st.markdown(
                "### 🛡️ Prevention"
            )

            st.success(
                selected_info["prevention"]
            )


            if plant_name in plant_care:

                care = plant_care[
                    plant_name
                ]

                st.markdown(
                    "### 🌱 Plant Care Guide"
                )


                col1, col2 = st.columns(2)


                with col1:

                    st.write(
                        f"☀️ **Sunlight:** {care['sunlight']}"
                    )

                    st.write(
                        f"💧 **Watering:** {care['watering']}"
                    )

                    st.write(
                        f"🌿 **Fertilizer:** {care['fertilizer']}"
                    )


                with col2:

                    st.write(
                        f"🌍 **Soil:** {care['soil']}"
                    )

                    st.write(
                        f"🌱 **Care Tip:** {care['tip']}"
                    )


    else:

        st.warning(
            "No disease or plant found."
        )


# ============================================================
# PREDICTION HISTORY
# ============================================================

elif page == "🕒 Prediction History":

    st.markdown(
        '<div class="main-title">🕒 Prediction History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">View and export your previous AI predictions</div>',
        unsafe_allow_html=True
    )


    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history[::-1]
        )


        st.markdown(
            "## 📊 History Summary"
        )


        col1, col2, col3 = st.columns(3)


        with col1:

            st.metric(
                "Total Predictions",
                len(history_df)
            )


        with col2:

            disease_count = sum(
                "Disease Detected"
                in str(x)
                for x in history_df["Status"]
            )


            st.metric(
                "Diseases Detected",
                disease_count
            )


        with col3:

            healthy_count = sum(
                "Healthy"
                in str(x)
                for x in history_df["Status"]
            )


            st.metric(
                "Healthy Predictions",
                healthy_count
            )


        st.markdown(
            "## 📋 Prediction Records"
        )


        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )


        csv_data = history_df.to_csv(
            index=False
        ).encode(
            "utf-8"
        )


        st.download_button(
            label="📥 Download History CSV",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv"
        )


        st.markdown(
            "### 🗑️ History Management"
        )


        if st.button(
            "🗑️ Clear History"
        ):

            st.session_state.history = []

            st.session_state.last_prediction_id = None

            st.rerun()


    else:

        st.info(
            "No prediction history available yet. Upload a leaf image to create your first prediction."
        )


# ============================================================
# ABOUT PROJECT
# ============================================================

elif page == "ℹ️ About Project":

    st.markdown(
        '<div class="main-title">ℹ️ About Plant Disease AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered plant health analysis using Computer Vision</div>',
        unsafe_allow_html=True
    )


    st.write(
        """
        Plant Disease AI is an AI-based Computer Vision
        application for detecting plant diseases from leaf images.

        The application uses a fine-tuned MobileNetV2 model
        trained using the PlantVillage dataset.

        The system can classify plant leaf images into
        38 different plant-health classes and provides
        disease information, treatment guidance, prevention
        recommendations and plant-care information.
        """
    )


    st.markdown(
        "## 🛠️ Technologies Used"
    )


    technologies_df = pd.DataFrame(
        {
            "Technology": [
                "Python",
                "TensorFlow",
                "Keras",
                "MobileNetV2",
                "NumPy",
                "Pandas",
                "Matplotlib",
                "Pillow",
                "Streamlit",
                "ReportLab"
            ],

            "Purpose": [
                "Programming",
                "Deep Learning",
                "Neural Network Development",
                "Transfer Learning",
                "Numerical Processing",
                "Data Processing",
                "Visualization",
                "Image Processing",
                "Web Application",
                "PDF Reports"
            ]
        }
    )


    st.dataframe(
        technologies_df,
        use_container_width=True,
        hide_index=True
    )


    st.markdown(
        "## 📌 Project Results"
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Training Accuracy",
            "93.22%"
        )


    with col2:

        st.metric(
            "Validation Accuracy",
            "94.73%"
        )


    with col3:

        st.metric(
            "Test Accuracy",
            "94.69%"
        )


    st.markdown(
        "## ✨ Main Features"
    )


    feature_col1, feature_col2 = st.columns(2)


    with feature_col1:

        st.markdown(
            """
            ### 🤖 AI Disease Prediction

            ### 📊 Top-3 Predictions

            ### 🎯 Confidence Analysis

            ### 🩺 Disease Information

            ### 💊 Treatment & Control Guidance

            ### 🛡️ Disease Prevention

            ### 🌱 Plant Care Guide

            ### 📷 Leaf Image Upload
            """
        )


    with feature_col2:

        st.markdown(
            """
            ### 📚 Disease Library

            ### 🕒 Prediction History

            ### 📥 CSV History Export

            ### 📄 PDF Reports

            ### 📈 Model Performance

            ### 🔬 Computer Vision Application

            ### ⚠️ Disease Severity Analysis

            ### 🌿 38 Plant-Health Classes
            """
        )


    st.markdown(
        "## 🧠 AI Model"
    )


    model_info_col1, model_info_col2 = st.columns(2)


    with model_info_col1:

        st.info(
            """
            **Model:** MobileNetV2 Fine-Tuned

            **Framework:** TensorFlow / Keras

            **Input Size:** 224 × 224

            **Classes:** 38
            """
        )


    with model_info_col2:

        st.info(
            """
            **Dataset:** PlantVillage

            **Architecture:** CNN

            **Technique:** Transfer Learning

            **Application:** Computer Vision
            """
        )


    st.warning(
        """
        ⚠️ This is an educational AI/ML project.

        Disease and treatment information shown by the
        application should be treated as general guidance
        and verified with a qualified agricultural expert.
        """
    )


# ============================================================
# END OF APPLICATION
# ============================================================