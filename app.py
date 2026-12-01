import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦")

class_names = [
    "Speed limit (20 km/h)", "Speed limit (30 km/h)", "Speed limit (50 km/h)",
    "Speed limit (60 km/h)", "Speed limit (70 km/h)", "Speed limit (80 km/h)",
    "End of speed limit (80 km/h)", "Speed limit (100 km/h)", "Speed limit (120 km/h)",
    "No passing", "No passing for vehicles over 3.5 tons", "Right-of-way at next intersection",
    "Priority road", "Yield", "Stop", "No vehicles", "Vehicles over 3.5 tons prohibited",
    "No entry", "General caution", "Dangerous curve to the left", "Dangerous curve to the right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right", "Road work",
    "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing", "Beware of ice/snow",
    "Wild animals crossing", "End of all speed and passing limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing", "End of no passing for vehicles over 3.5 tons"
]

try:
    model = tf.keras.models.load_model("/content/drive/MyDrive/TrafficSignRecognition/traffic_sign_cnn.keras")
except Exception as e:
    st.warning("Model could not be loaded from Google Drive. Displaying UI only.")
    model = None

st.title("🚦 Traffic Sign Recognition")
st.write("Upload a traffic sign image to identify it.")

uploaded_file = st.file_uploader("Choose a traffic sign image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Traffic Sign")
    if st.button("Predict Traffic Sign"):
        if model is not None:
            image_resized = image.resize((32, 32))
            image_array = np.array(image_resized).astype("float32") / 255.0
            image_array = np.expand_dims(image_array, axis=0)
            prediction = model.predict(image_array, verbose=0)
            predicted_class = np.argmax(prediction)
            confidence = np.max(prediction) * 100
            st.success("Prediction Completed!")
            st.subheader("Predicted Traffic Sign:")
            st.write(class_names[predicted_class])
            st.subheader("Confidence:")
            st.write(f"{confidence:.2f}%")
        else:
            st.error("Model is not loaded. Cannot perform prediction.")
