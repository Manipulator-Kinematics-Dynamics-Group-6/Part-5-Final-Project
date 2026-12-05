import cv2
import numpy as np
import matplotlib.pyplot as plt

import constants as const
import dofbot_vision as vision

frame = vision.capture_frame()

preview, corners = vision.find_checkerboard(
    frame,
    const.BOARD
)

print("Checkerboard detected:", corners is not None)

plt.figure(figsize=(9, 6))
plt.imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()