import streamlit as st
from transformers import pipeline
from PIL import Image
import pytesseract

# ---------------------------- CONFIG ----------------------------
st.set_page_config(page_title="AI Translation Tool", layout="wide")
st.title("🌍 AI Translation Tool")
st.markdown("Translate text or scanned images using an AI model (Hugging Face Transformers).")

# ---------------------------- AI MODEL ----------------------------
@st.cache_resource
def load_model():
    # Helsinki-NLP models for neural machine translation
    models = {
        "English → Hindi": "Helsinki-NLP/opus-mt-en-hi",
        "Hindi → English": "Helsinki-NLP/opus-mt-hi-en",
        "English → French": "Helsinki-NLP/opus-mt-en-fr",
        "French → English": "Helsinki-NLP/opus-mt-fr-en",
        "English → German": "Helsinki-NLP/opus-mt-en-de",
        "German → English": "Helsinki-NLP/opus-mt-de-en",
        "English → Spanish": "Helsinki-NLP/opus-mt-en-es",
        "Spanish → English": "Helsinki-NLP/opus-mt-es-en",
    }
    return models

models = load_model()

# ---------------------------- USER INPUT ----------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Input")
    input_text = st.text_area("Enter text to translate:", height=200, placeholder="Type or paste text here...")
    uploaded_file = st.file_uploader("Or upload an image (for OCR)", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        with st.spinner("Extracting text via OCR..."):
            ocr_text = pytesseract.image_to_string(image)
        input_text += "\n" + ocr_text
        st.success("✅ OCR completed and added to input text.")

with col2:
    st.subheader("Translation Settings")
    direction = st.selectbox("Select translation direction:", list(models.keys()))
    translate_btn = st.button("🚀 Translate")

# ---------------------------- TRANSLATION ----------------------------
if translate_btn:
    if not input_text.strip():
        st.error("Please enter or upload text first.")
    else:
        with st.spinner(f"Translating using {direction} model..."):
            model_name = models[direction]
            translator = pipeline("translation", model=model_name)
            result = translator(input_text.strip(), max_length=400)
            output_text = result[0]["translation_text"]
        st.success("✅ Translation Complete!")
        st.text_area("Translated Output:", output_text, height=200)

        # Optional download
        st.download_button("⬇️ Download Translation", output_text, file_name="translation.txt")

