import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import io

# Load your trained pothole model
@st.cache_resource
def load_pothole_model():
    model = load_model('pothole_model.h5')
    return model

model = load_pothole_model()

# Streamlit UI
st.set_page_config(page_title="Pothole Detection", layout="centered")
st.title("🕳️ Pothole Detection System")
st.write("Upload a road image to check if a pothole is detected.")

# File uploader
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image_data = Image.open(uploaded_file)
    st.image(image_data, caption="Uploaded Image", use_container_width=True)

    # Preprocess the image for model
    img = image_data.resize((224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    pred = model.predict(img_array)
    result = "🚧 Pothole Detected" if pred[0][0] > 0.5 else "✅ Normal Road"

    st.subheader("Prediction Result:")
    st.success(result)
