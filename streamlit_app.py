
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd
import os

st.set_page_config(page_title="Plant Disease Detection AI", page_icon="🌿", layout="wide")

st.markdown("""
<style>

/* Background */
.stApp{
    background: linear-gradient(to bottom,#e8f5e9,#f8fff8);
}

/* Hero Banner */
.hero{
    background:#14532d;
    color:white;
    padding:20px;
    border-radius:15px;
    text-align:center;
}

/* Prediction Box */
.prediction{
    background:#dcfce7;
    padding:15px;
    border-left:8px solid green;
    border-radius:10px;
}

/* ========== SIDEBAR CSS ========== */

/* Sidebar Background */
section[data-testid="stSidebar"]{
    background: linear-gradient(180deg,#14532d,#16a34a);
}

/* Sidebar Text */
section[data-testid="stSidebar"] *{
    color:white !important;
}

/* Navigation Buttons */
div[role="radiogroup"] > label{
    background:#1b5e20;
    padding:10px;
    border-radius:10px;
    margin-bottom:8px;
}

/* Hover Effect */
div[role="radiogroup"] > label:hover{
    background:#2e7d32;
}

</style>
""", unsafe_allow_html=True)
if os.path.exists("assets/banner.jpg"):
    st.image("assets/banner.jpg", width="stretch")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/mobilenetv2.keras")

model = load_model()

class_names = [
    "Apple___Apple_scab",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Grape___Black_rot",
    "Grape___healthy",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus"
]
# Match model output size
outputs = model.output_shape[-1]
while len(class_names) < outputs:
    class_names.append(f"Unknown_Class_{len(class_names)}")
class_names = class_names[:outputs]

disease_db = {
    "Early blight":{
        "Symptoms":"Brown spots with yellow halo.",
        "Cause":"Fungal infection.",
        "Treatment":"Apply fungicide and remove infected leaves.",
        "Care":"Water near roots."
    },
    "Late blight":{
        "Symptoms":"Dark lesions on leaves.",
        "Cause":"Phytophthora fungus.",
        "Treatment":"Use copper fungicide.",
        "Care":"Avoid excess humidity."
    },
    "Healthy":{
        "Symptoms":"Healthy green leaves.",
        "Cause":"No disease detected.",
        "Treatment":"No treatment required.",
        "Care":"Regular watering and sunlight."
    }
}
####
if "history" not in st.session_state:
    st.session_state.history=[]

st.sidebar.markdown("""
## 🌿 Plant Disease AI

**Developer:** Vaishnavi Bhusa

---
""")
#####
st.markdown('<div class="hero"><h1>🌿 Plant Disease Detection AI</h1><p>Computer Vision using MobileNetV2</p></div>', unsafe_allow_html=True)

page = st.sidebar.radio("Navigation",[
    "🏠 Dashboard",
    "🤖 AI Prediction",
    "🩺 Disease Information",
    "🌱 Plant Care Guide",
    "📜 Prediction History",
    "📖 About Project"
])

if page=="🏠 Dashboard":
    st.title("Dashboard")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Classes", outputs)
    c2.metric("Model","MobileNetV2")
    c3.metric("Input","224x224")
    c4.metric("Dataset","PlantDoc")

elif page=="🤖 AI Prediction":
    st.title("AI Disease Prediction")

    uploaded=st.file_uploader("Upload Leaf Image", type=["jpg","jpeg","png"])

    if uploaded:
        image=Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Leaf", width=350)

        if st.button("🔍 Predict Disease"):
            img=image.resize((224,224))
            arr=np.array(img)/255.0
            arr=np.expand_dims(arr,0)

            pred=model.predict(arr, verbose=0)[0]
            idx=int(np.argmax(pred))
            conf=float(np.max(pred))

            disease=class_names[idx].replace("___"," → ").replace("_"," ")

            st.markdown(f"""
            <div class="prediction">
            <h2>{disease}</h2>
            <h3>Confidence: {conf*100:.2f}%</h3>
            </div>
            """, unsafe_allow_html=True)

            st.progress(conf)

            st.subheader("🏆 Top 3 Predictions")
            top=np.argsort(pred)[-3:][::-1]
            top_df=pd.DataFrame({
                "Disease":[class_names[i].replace("___"," → ").replace("_"," ") for i in top],
                "Probability (%)":[round(float(pred[i])*100,2) for i in top]
            })
            st.dataframe(top_df, width="stretch", hide_index=True)

            st.subheader("📊 Prediction Probability Chart")
            st.bar_chart(top_df.set_index("Disease"))

            st.subheader("🩺 Disease Information")
            found=False
            for key,val in disease_db.items():
                if key.lower() in disease.lower():
                    st.info(f"Symptoms: {val['Symptoms']}")
                    st.warning(f"Cause: {val['Cause']}")
                    st.success(f"Treatment: {val['Treatment']}")
                    st.write("🌱 Plant Care:", val["Care"])
                    found=True
                    break
            if not found:
                st.info("General plant care is recommended.")

            report=f"Disease: {disease}\nConfidence: {conf*100:.2f}%\n"
            st.download_button("📥 Download Report", report,
                               file_name="plant_disease_report.txt",
                               mime="text/plain")

            st.session_state.history.append({
                "Disease": disease,
                "Confidence (%)": round(conf*100,2)
            })

elif page=="🩺 Disease Information":
    st.title("Disease Information")
    for k,v in disease_db.items():
        with st.expander(k):
            st.write("Symptoms:", v["Symptoms"])
            st.write("Cause:", v["Cause"])
            st.write("Treatment:", v["Treatment"])
            st.write("Plant Care:", v["Care"])

elif page=="🌱 Plant Care Guide":
    st.title("Plant Care Guide")
    st.markdown("""
    - 💧 Water in the morning.
    - ☀️ Give 6–8 hours of sunlight.
    - 🌿 Use compost and balanced fertilizer.
    - 🛡 Remove infected leaves and clean tools.
    """)

elif page=="📜 Prediction History":
    st.title("Prediction History")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), width="stretch")
        if st.button("🗑 Clear History"):
            st.session_state.history=[]
            st.success("History cleared.")
    else:
        st.info("No predictions yet.")

elif page=="📖 About Project":
    st.title("About Project")
    st.write("**Developer:** Vaishnavi Bhusa")
    st.write("**Domain:** Computer Vision + Deep Learning")
    st.write("**Model:** MobileNetV2")
    st.write("**Dataset:** PlantDoc")

st.markdown("---")
st.markdown("<center>Made with ❤️ by Vaishnavi Bhusa</center>", unsafe_allow_html=True)
