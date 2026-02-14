import streamlit as st
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch

st.title("🖼️ Image Caption Generator")

# Load model
@st.cache_resource
def load_model():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model

processor, model = load_model()

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    inputs = processor(images=image, return_tensors="pt")

    outputs = model.generate(
    **inputs,
    max_length=40,
    do_sample=True,
    top_k=50,
    top_p=0.95,
    temperature=1.2,
    num_return_sequences=4
)


    st.subheader("Generated Captions:")

    for i, output in enumerate(outputs):
        caption = processor.decode(output, skip_special_tokens=True)
        st.write(f"{i+1}. {caption}")
