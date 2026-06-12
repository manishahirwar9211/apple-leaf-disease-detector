import streamlit as st
import pandas as pd
import numpy as np
import pickle
from PIL import Image
import onnxruntime as rt  # Heavy TensorFlow ki jagah yeh light runtime use hoga

# ── 1. Page Configuration & Mobile Responsive Theme ──────────────────────────
st.set_page_config(
    page_title="Apple Leaf Inspector",
    page_icon="🍎",
    layout="centered" # Phone view ke liye best centered configuration
)

# Custom Styling for Big Buttons and Image Previews
st.markdown("""
    <style>
    .stButton>button {
        width: 100% !important;
        height: 50px;
        font-size: 18px !important;
        border-radius: 8px;
    }
    </style>
    """, unsafe_allow_html=True)

# Pre-trained ONNX model aur classes ko load karein (No TensorFlow Hang!)
@st.cache_resource
def load_lightweight_assets():
    try:
        session = rt.InferenceSession("apple_model.onnx")
        with open('apple_classes.pkl', 'rb') as f:
            class_names = pickle.load(f)
        return session, class_names
    except Exception as e:
        return None, None

session, class_names = load_lightweight_assets()

if session is None:
    st.error("### 🛑 Model Files Missing!")
    st.info("Kripya check karein ki 'apple_model.onnx' aur 'apple_classes.pkl' dono files isi folder mein hain.")
    st.stop()

# App Headers
st.title("🍎 Apple Leaf Quality Diagnostics")
st.write("Upload an apple leaf image below to run deep computer vision classification on crop health.")
st.divider()

# ── 2. Image Uploader Box (Perfect for Phone Gallery/Camera) ─────────────────
uploaded_file = st.file_uploader("Drop apple leaf photo here...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Image ko load aur screen par display karein
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Specimen Sample", use_container_width=True)
    st.write("")
    
    # Predict button
    predict_btn = st.button("🔬 RUN NEURAL ASSESSMENT", type="primary")
    
    if predict_btn:
        with st.spinner("Processing tissue cells arrays..."):
            # 1. Image Preprocessing (224x224 shape aur pixels ko 0-1 range mein scale karein)
            img = image.resize((224, 224))
            img_array = np.array(img, dtype=np.float32) / 255.0  # Rescaling(1./255) ka kaam yahan ho gaya
            
            # Extra dimension add karein batch format ke liye -> (1, 224, 224, 3)
            img_batch = np.expand_dims(img_array, axis=0)
            
            # 2. ONNX Model Inference Execution (Bina TensorFlow ke predict)
            input_name = session.get_inputs()[0].name
            raw_predictions = session.run(None, {input_name: img_batch})
            
            # Sahi output array format extract karein (Index [0][0] lagakar format set hoga)
            predictions = raw_predictions[0][0]
            
            # Max probability class index aur confidence score nikalna
            predicted_class_idx = np.argmax(predictions)
            result_class_name = class_names[predicted_class_idx]
            confidence_score = float(predictions[predicted_class_idx])

            
            st.divider()
            st.subheader("📊 Diagnostic Report Details")
            
            # ── 3. DYNAMIC MULTICLASS ASSESSMENTS OUTPUTS (3 Risk Conditions) ──
            if "HEALTHY" in result_class_name:
                st.success(f"✅ **PASS:** Foliage verified as HEALTHY! (Confidence: {confidence_score:.1%})")
                st.info("👉 **Status:** Normal cell synchronization tracking. Standard irrigation parameters authorized.")
                
            elif "ROT" in result_class_name:
                st.error(f"🚨 **REJECT:** Critical Apple Rot Infection Detected! (Confidence: {confidence_score:.1%})")
                st.info("👉 **Status:** Severe fungal spread identified. Isolate infected trees immediately to guard healthy canopy layers.")
                
            elif "BLOTCH" in result_class_name:
                st.warning(f"⚠️ **ALERT:** Alternaria Leaf Blotch Detected. (Confidence: {confidence_score:.1%})")
                st.info("👉 **Status:** Early to mid-stage surface spots tracks spotted. Administer standard anti-fungal metrics treatment.")
                
            elif "SCAB" in result_class_name:
                st.error(f"🚨 **ALERT:** Apple Scab Disease Target Found! (Confidence: {confidence_score:.1%})")
                st.info("👉 **Status:** Lesion structures tracing severe parameters on skin cells. Chemical foliage treatment regimen required.")
            
            st.progress(confidence_score)

