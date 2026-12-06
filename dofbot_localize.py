"""DOFBOT: checkerboard-referenced planar color-object localization (NO MOTOR COMMANDS).

Run on the Jetson, in the folder containing dofbot_vision.py and calibration/: 
    python3 dofbot_localize.py setup
    python3 dofbot_localize.py detect
Or use %run dofbot_localize.py setup/detect in JupyterLab.

Setup: checkerboard placed on same plane as objects, arm/camera held fixed.
Detect: remove checkerboard, place objects, KEEP ARM/CAMERA FIXED.
Outputs checkerboard-frame positions, NOT validated robot coordinates or grasp targets.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import dofbot_vision as vision

BOARD_SIZE = (7, 5)  # Internal corners, 8 x 6 squares
SQUARE_M = 0.031      # 31 mm
CALIBRATION = Path('calibration/camera_intrinsics_simple.npz')
FALLBACK_CALIBRATION = Path('calibration/camera_intrinsics.npz')
POSE_FILE = Path('calibration/board_pose_stationary.npz')
OUTPUT_JSON = Path('calibration/detections_board_xy.json')
OUTPUT_IMAGE = Path('calibration/located_objects.jpg')


def load_intrinsics():
    path = CALIBRATION if CALIBRATION.exists() else FALLBACK_CALIBRATION
    if not path.exists():
        raise FileNotFoundError('Missing camera calibration .npz in calibration/ folder')
    with np.load(str(path)) as data:
        keys = set(data.files)
        kname = 'camera_matrix' if 'camera_matrix' in keys else 'K'
        dname = 'dist_coeffs' if 'dist_coeffs' in keys else 'distortion'
        K = np.asarray(data[kname], dtype=np.float64)
        D = np.asarray(data[dname], dtype=np.float64)
        imsize = np.asarray(data['image_size']).reshape(-1).tolist() if 'image_size' in keys else None
    return K, D, imsize, path


def capture_frame():
    return vision.capture_frame()


def chessboard_points():
    nx, ny = BOARD_SIZE
    p = np.zeros((nx*ny, 3), dtype=np.float32)
    p[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * SQUARE_M
    return p


def find_board(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, BOARD_SIZE, flags)
    if not found:
        raise RuntimeError('Could not detect all 35 checkerboard corners. Keep full board in view.')
    criterion = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criterion)


def show_camera_image(frame, filename='calibration/checkerboard_preview.jpg', title='Checkerboard camera preview'):
    """Save and show camera view, even when checkerboard detection fails."""
    out = Path(filename)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    print(f'Camera image saved: {out.resolve()}')
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10, 7))
            plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            plt.title(title)
            plt.axis('off')
            plt.show()
        else:
            print('Open the saved JPG to view the image.')
    except ImportError:
        print('Open the saved JPG to view the image.')


def preview():
    """Take a fresh picture and show corner detection without saving a pose."""
    frame = capture_frame()
    annotated = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, BOARD_SIZE, flags)
    if found:
        cv2.drawChessboardCorners(annotated, BOARD_SIZE, corners, True)
        print('PASS: Detected all 35 internal corners.')
    else:
        print('NOT DETECTED: Move the board until ALL 8 x 6 squares are in view, sharp, and well lit.')
    show_camera_image(annotated, title='Camera view / checkerboard detection')
    return found

def setup():
    K, D, size, cal_path = load_intrinsics()
    frame = capture_frame()
    actual = [int(frame.shape[1]), int(frame.shape[0])]
    if size is not None and actual != [int(size[0]), int(size[1])]:
        raise ValueError(f'Camera size {actual} differs from calibration {size}; do not continue.')
    # Show the live camera capture BEFORE trying to estimate a pose.
    # If corner detection fails, preview is still displayed and saved.
    show_camera_image(frame, title='Checkerboard setup: camera view')
    corners = find_board(frame)
    ok, rvec, tvec = cv2.solvePnP(chessboard_points(), corners, K, D)
    if not ok:
        raise RuntimeError('solvePnP failed')
    reproj, _ = cv2.projectPoints(chessboard_points(), rvec, tvec, K, D)
    err = float(np.sqrt(np.mean(np.sum((reproj.reshape(-1,2)-corners.reshape(-1,2))**2, axis=1))))
    POSE_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(POSE_FILE), rvec=rvec, tvec=tvec, camera_matrix=K, dist_coeffs=D,
             image_size=actual, pose_rms_px=err)
    annotated = frame.copy()
    cv2.drawChessboardCorners(annotated, BOARD_SIZE, corners, True)
    cv2.imwrite(str(POSE_FILE.with_suffix('.jpg')), annotated)
    print(f'Using intrinsics: {cal_path}')
    print('Saved stationary camera-to-board pose:', POSE_FILE)
    print(f'Board pose reprojection RMS: {err:.2f} px')
    print('Board frame origin = first detected INNER corner; board X/Y follow corner ordering.')
    print('IMPORTANT: Do not move arm/camera between setup and detect.')


def pixel_to_board(u, v, K, D, rvec, tvec):
    """Undistort pixel, intersect camera ray with checkerboard Z=0 plane."""
    p = np.asarray([[[float(u), float(v)]]], dtype=np.float64)
    ray = cv2.undistortPoints(p, K, D).reshape(2)
    ray = np.array([ray[0], ray[1], 1.], dtype=np.float64)
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3)
    n_cam = R[:, 2]
    denom = float(n_cam @ ray)
    if abs(denom) < 1e-8:
        raise ValueError('Ray almost parallel to checkerboard plane')
    alpha = float((n_cam @ t) / denom)
    if alpha <= 0:
        raise ValueError('Checkerboard plane is behind camera for this pixel')
    p_cam = alpha * ray
    p_board = R.T @ (p_cam-t)
    return [float(p_board[0]), float(p_board[1])]


def detect():
    if not POSE_FILE.exists():
        raise FileNotFoundError('Run setup first, with the checkerboard visible.')
    with np.load(str(POSE_FILE)) as data:
        K = data['camera_matrix']
        D = data['dist_coeffs']
        rvec = data['rvec']
        tvec = data['tvec']
        size = tuple(int(x) for x in data['image_size'])
    frame = capture_frame()
    if (frame.shape[1], frame.shape[0]) != size:
        raise ValueError('Image resolution changed since setup')
    annotated, found = vision.detect_objects(frame)
    results = []
    for obj in found:
        try:
            # Centroid projected onto BOARD PLANE, not the block's real top-center in 3D.
            x, y = pixel_to_board(*obj['pixel'], K, D, rvec, tvec)
        except ValueError as ex:
            print(f"Skipped {obj['color']}: {ex}")
            continue
        item = {**obj, 'board_xy_m': [x, y], 'board_xy_mm': [round(1000*x, 1), round(1000*y, 1)]}
        results.append(item)
        px, py = obj['pixel']
        text = f"{obj['color']} {item['board_xy_mm'][0]:.1f}, {item['board_xy_mm'][1]:.1f} mm"
        cv2.putText(annotated, text, (max(0, px-110), min(frame.shape[0]-8, py+24)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255,255,255), 2)
        print(f"{obj['color']} ({obj['category']}): board XY = ({1000*x:.1f}, {1000*y:.1f}) mm -> {obj['destination']}")
    OUTPUT_JSON.parent.mkdir(exist_ok=True, parents=True)
    OUTPUT_JSON.write_text(json.dumps({'reference_frame':'checkerboard-inner-corner',
        'plane':'checkerboard Z=0', 'arm_pose':'must be unchanged since setup',
        'grasp_ready':False,'detections':results}, indent=2))
    cv2.imwrite(str(OUTPUT_IMAGE), annotated)
    print(f'Saved: {OUTPUT_JSON}, {OUTPUT_IMAGE}')
    print('Coordinates are BOARD-FRAME plane intersections, not robot-base / 3D grasp coordinates.')
    # Optional notebook display; never required for CLI.
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10,6))
            plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            plt.axis('off')
            plt.show()
    except ImportError:
        pass
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['preview', 'setup', 'detect'])
    command = parser.parse_args().command
    if command == 'preview':
        preview()
    elif command == 'setup':
        setup()
    else:
        detect()
