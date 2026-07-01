import streamlit as st
import cv2
from ultralytics import YOLO
import tempfile

st.title("Object Detection and Tracking")

model = YOLO("yolov8n.pt")

uploaded_file = st.file_uploader(
    "Upload an image or video",
    type=["jpg", "jpeg", "png", "mp4"]
)

if uploaded_file is not None:

    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.write(uploaded_file.read())
    file_path = temp_file.name

    if uploaded_file.type.startswith("image"):
        image = cv2.imread(file_path)

        results = model(image)

        annotated = results[0].plot()

        st.image(
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            caption="Detected Objects"
        )

    else:
        cap = cv2.VideoCapture(file_path)

        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break

            results = model.track(frame, persist=True)

            annotated = results[0].plot()

            stframe.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                channels="RGB"
            )

        cap.release()