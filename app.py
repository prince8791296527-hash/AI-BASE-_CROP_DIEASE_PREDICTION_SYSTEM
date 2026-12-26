import streamlit as st
from PIL import Image
from backend.predictor import CropDiseasePredictor, ModelLoadError, PredictionError

st.set_page_config(
    page_title="AI Crop Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main {background-color: #f7faf7;}
.block-container {padding-top: 2rem; max-width: 1150px;}
.hero {padding: 1.5rem; border-radius: 16px; background: linear-gradient(120deg,#e8f5e9,#f1f8e9);}
.hero h1 {color:#1b5e20; margin-bottom:.25rem;}
.hero p {color:#365b3b; font-size:1.05rem;}
.result {padding:1rem 1.2rem; border-radius:12px; background:#e8f5e9; border-left:5px solid #2e7d32;}
.small-note {color:#647067; font-size:.9rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading trained CNN model...")
def load_predictor():
    return CropDiseasePredictor()

with st.sidebar:
    st.title("🌱 Crop Disease AI")
    st.caption("CNN-based leaf image classification")
    st.divider()
    st.subheader("About this project")
    st.write("Upload a clear crop-leaf image. The trained model will predict the most likely class.")
    st.info("The model was trained using the PlantVillage dataset.")
    st.caption("Model input: 128 × 128 RGB image")

st.markdown("""
<div class="hero">
  <h1>🌿 AI Based Crop Disease Prediction System</h1>
  <p>Detect possible crop diseases from leaf images using Deep Learning (CNN).</p>
</div>
""", unsafe_allow_html=True)

st.write("")
left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Upload leaf image")
    uploaded_file = st.file_uploader(
        "Choose a JPG, JPEG or PNG image",
        type=["jpg", "jpeg", "png"],
        help="For better results, upload a clear image showing one leaf."
    )
    if uploaded_file:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded leaf image", use_container_width=True)
        except Exception:
            st.error("The uploaded file could not be opened as an image.")
            image = None
    else:
        image = None
        st.info("Upload an image to start prediction.")

with right:
    st.subheader("Prediction result")
    if image is not None:
        if st.button("🔍 Predict Disease", type="primary", use_container_width=True):
            try:
                predictor = load_predictor()
                with st.spinner("Analysing leaf image..."):
                    label, confidence = predictor.predict(image)
                st.markdown(
                    f'<div class="result"><h3>Predicted class</h3>'
                    f'<h2>{label.replace("_", " ")}</h2>'
                    f'<p><b>Model confidence:</b> {confidence:.2f}%</p></div>',
                    unsafe_allow_html=True,
                )
                st.progress(min(max(int(confidence), 0), 100))
                if confidence < 60:
                    st.warning("The model confidence is relatively low. Try a clearer image and treat this result as an AI prediction, not a confirmed diagnosis.")
                else:
                    st.caption("This is a model prediction, not a professional agricultural diagnosis.")
            except ModelLoadError as exc:
                st.error(str(exc))
            except PredictionError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")
    else:
        st.write("Your prediction will appear here after you upload an image.")

st.divider()
st.subheader("How it works")
c1, c2, c3 = st.columns(3)
c1.metric("Model", "CNN")
c2.metric("Input size", "128 × 128")
c3.metric("Validation accuracy", "81%")
st.caption("Validation accuracy is taken from the project's existing README. Actual prediction quality can vary by image and dataset.")
