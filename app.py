import streamlit as st
from ultralytics import YOLO
from PIL import Image

st.title("SchistoDx - Egg Detection Prototype")
st.write("Upload a microscope image to detect Schistosomiasis eggs")

model = YOLO('best.pt')

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width=500)
    
    st.write("Running detection...")
    results = model(image)
    
    annotated_img = results[0].plot()
    st.image(annotated_img, caption="Detection Result", width=500, channels="BGR")
    
    if len(results[0].boxes) > 0:
        st.write(f"Found {len(results[0].boxes)} potential egg(s)")
        for box in results[0].boxes:
            conf = box.conf.item()
            st.write(f"- Confidence: {conf:.2%}")
    else:
        st.write("No eggs detected in this image.")

st.caption("Prototype model — trained on 664 public images for research/demo purposes only. Not for clinical use.")