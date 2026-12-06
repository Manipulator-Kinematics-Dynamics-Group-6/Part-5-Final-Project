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

importlib.reload(calibration)

rms, camera_matrix, dist_coeffs = calibration.calibrate_camera(
    object_points,
    image_points,
    image_size
)

print("RMS reprojection error:", rms)
print("\nCamera matrix:\n", camera_matrix)
print("\nDistortion coefficients:\n", dist_coeffs)

#####

import cv2
import matplotlib.pyplot as plt
import dofbot_vision as vision

annotated, detections = vision.get_objects()

print("Detected objects:", len(detections))

for obj in detections:
    print(obj["color"], obj["pixel"], obj["area_px"])

plt.figure(figsize=(10, 6))
plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()