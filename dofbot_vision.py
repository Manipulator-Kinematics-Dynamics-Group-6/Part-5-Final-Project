import cv2
import ipywidgets as widgets
from IPython.display import display

camera = cv2.VideoCapture(0, cv2.CAP_V4L2)

if not camera.isOpened():
    raise RuntimeError("Could not open DOFBOT camera.")

ret, frame = camera.read()
camera.release()

if not ret:
    raise RuntimeError("Could not read camera frame.")

image_widget = widgets.Image(format="jpeg")
display(image_widget)

success, encoded = cv2.imencode(".jpg", frame)

if success:
    image_widget.value = encoded.tobytes()