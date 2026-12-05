import cv2
import numpy as np
import matplotlib.pyplot as plt

# only needed if running with IPYNB files on Jupyter, comment out otherwise 
import import_ipynb 
import constants as const
import dofbot_vision as vision
import dofbot_camera_calibration as calibration

object_points = []
image_points = []

frame = vision.capture_frame()

success = calibration.collect_calibration_image(
    frame,
    image_points,
    object_points
)

print("Image accepted:", success)
print("Calibration images:", len(image_points))