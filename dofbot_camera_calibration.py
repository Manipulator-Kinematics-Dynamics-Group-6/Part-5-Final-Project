# ==========================================
# DOFBOT CAMERA CALIBRATION
# ==========================================
# Detects checkerboard corners for camera calibration.
# ==========================================

import cv2
import numpy as np

# only needed if running with IPYNB files on Jupyter, comment out otherwise 
import import_ipynb 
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

def collect_calibration_image(frame, image_points, object_points):
    """
    Detect checkerboard corners and add a valid frame
    to the calibration dataset.
    """

    _, corners = find_checkerboard(frame)

    if corners is None:
        return False

    # Physical checkerboard coordinates in meters
    objp = np.zeros(
        (const.CHECKERBOARD_SIZE[0] * const.CHECKERBOARD_SIZE[1], 3),
        dtype=np.float32
    )

    objp[:, :2] = (
        np.mgrid[
            0:const.CHECKERBOARD_SIZE[0],
            0:const.CHECKERBOARD_SIZE[1]
        ].T.reshape(-1, 2)
        * const.CHECKERBOARD_SQUARE_SIZE
    )

    object_points.append(objp)
    image_points.append(corners)

    return True

def calibrate_camera(object_points, image_points, image_size):
    """
    Calculate camera intrinsics from checkerboard observations.
    Save the results for future use.
    """

    if len(image_points) < 10:
        raise ValueError("At least 10 calibration images recommended.")

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None
    )

    # Save calibration results
    import os

    os.makedirs(
        os.path.dirname(const.CAMERA_CALIBRATION_FILE),
        exist_ok=True
    )

    np.savez(
        const.CAMERA_CALIBRATION_FILE,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        image_size=np.array(image_size),
        rms=rms
    )

    return rms, camera_matrix, dist_coeffs

def estimate_board_pose(frame, K, dist):
    """
    Estimate checkerboard pose relative to the camera.

    Returns:
        rvec: checkerboard rotation relative to camera
        tvec: checkerboard translation relative to camera
    """

    _, corners = find_checkerboard(frame)

    if corners is None:
        raise RuntimeError("Checkerboard not detected.")

    nx, ny = const.CHECKERBOARD_SIZE
    square = const.CHECKERBOARD_SQUARE_SIZE

    object_points = np.zeros((nx * ny, 3), dtype=np.float32)

    object_points[:, :2] = (
        np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * square
    )

    success, rvec, tvec = cv2.solvePnP(
        object_points,
        corners,
        K,
        dist
    )

    if not success:
        raise RuntimeError("Checkerboard pose estimation failed.")

    return rvec, tvec

# ==========================================
# RUN CAMERA CALIBRATION
# ==========================================

if __name__ == "__main__":

    data = np.load("checkerboard_points.npz")

    object_points = list(data["object_points"])
    image_points = list(data["image_points"])
    image_size = tuple(data["image_size"])

    print(f"Loaded {len(image_points)} calibration images")

    rms, camera_matrix, dist_coeffs = calibrate_camera(
        object_points,
        image_points,
        image_size
    )

    print("\nRMS reprojection error:", rms)
    print("\nCamera matrix:\n", camera_matrix)
    print("\nDistortion coefficients:\n", dist_coeffs)
    print("\nCalibration saved to:", const.CAMERA_CALIBRATION_FILE)
    
    # ==========================================
    # COMPARE FIXED PRINCIPAL POINT CALIBRATION
    # ==========================================

    K_initial = np.array([
        [914.76, 0, image_size[0] / 2],
        [0, 914.47, image_size[1] / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    rms_fixed, K_fixed, dist_fixed, _, _ = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        K_initial,
        None,
        flags=(
            cv2.CALIB_USE_INTRINSIC_GUESS |
            cv2.CALIB_FIX_PRINCIPAL_POINT
        )
    )

    print("\nOriginal RMS:", rms)
    print("Fixed principal point RMS:", rms_fixed)
    print("\nFixed principal point camera matrix:\n", K_fixed)
    print("\nFixed distortion coefficients:\n", dist_fixed)
    
    # ==========================================
    # SIMPLIFIED DISTORTION CALIBRATION
    # ==========================================

    K_simple = np.array([
        [935.0, 0, image_size[0] / 2],
        [0, 935.0, image_size[1] / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    rms_simple, K_simple, dist_simple, _, _ = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        K_simple,
        np.zeros((5, 1), dtype=np.float64),
        flags=(
            cv2.CALIB_USE_INTRINSIC_GUESS
            | cv2.CALIB_FIX_PRINCIPAL_POINT
            | cv2.CALIB_ZERO_TANGENT_DIST
            | cv2.CALIB_FIX_K3
        )
    )

    print("\nSimplified model RMS:", rms_simple)
    print("Camera matrix:\n", K_simple)
    print("Distortion coefficients:\n", dist_simple)