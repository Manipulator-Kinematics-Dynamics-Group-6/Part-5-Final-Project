# ==========================================
# DOFBOT CAMERA CALIBRATION
# ==========================================
# Detects checkerboard corners for camera calibration.
# ==========================================

import cv2
import numpy as np

# only needed if running with IPYNB files on Jupyter, comment out otherwise 
# import import_ipynb 
import constants as const

# ==========================================
# CHECKERBOARD DETECTION
# ==========================================

def find_checkerboard(frame):

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCorners(
        gray,
        const.CHECKERBOARD_SIZE,
        cv2.CALIB_CB_ADAPTIVE_THRESH
        + cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    annotated = frame.copy()

    if found:
        criteria = (
            cv2.TERM_CRITERIA_EPS
            + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )

        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )

        cv2.drawChessboardCorners(
            annotated,
            const.CHECKERBOARD_SIZE,
            corners,
            found
        )
    else:
        corners = None

    return annotated, corners