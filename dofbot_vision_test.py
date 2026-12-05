import cv2
import numpy as np
import matplotlib.pyplot as plt

# only needed if running with IPYNB files on Jupyter, comment out otherwise 
# import import_ipynb 
import constants as const
import dofbot_vision as vision
import dofbot_camera_calibration as calibration

frame = vision.capture_frame()

preview, corners = calibration.find_checkerboard(
    frame,
    const.CHECKERBOARD_SIZE
)

print("Checkerboard detected:", corners is not None)

plt.figure(figsize=(9, 6))
plt.imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()