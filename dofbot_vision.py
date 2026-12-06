# ==========================================
# DOFBOT OBJECT DETECTION & LOCALIZATION
# ==========================================
# Detects colored objects and extracts their
# pixel positions using OpenCV.
# Robot-frame localization will be added later.
# ==========================================

import cv2
import numpy as np

# only needed if running with IPYNB files on Jupyter, comment out otherwise 
# import import_ipynb 
import constants as const


# ==========================================
# CAMERA CONTROL
# ==========================================

# Captures a single frame from the DOFBOT camera.
def capture_frame():

    camera = cv2.VideoCapture(const.CAMERA_ID, cv2.CAP_V4L2)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open DOFBOT camera.")

    try:
        # Allow automatic exposure to stabilize
        for _ in range(15):
            camera.read()

        success, frame = camera.read()

        if not success:
            raise RuntimeError("Could not capture camera frame.")

        return frame

    finally:
        camera.release()


# ==========================================
# OBJECT DETECTION
# ==========================================

# Detects colored objects and returns annotated image and detections.
def detect_objects(frame):

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    annotated = frame.copy()
    detections = []

    kernel = np.ones((5, 5), np.uint8)

    for color, ranges in const.COLOR_RANGES.items():

        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

        for lower, upper in ranges:
            mask |= cv2.inRange(
                hsv,
                np.array(lower, dtype=np.uint8),
                np.array(upper, dtype=np.uint8)
            )

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel
        )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:

            area = cv2.contourArea(contour)

            # ==========================================
            # FILTER DETECTED OBJECTS
            # ==========================================

            # Reject objects outside expected size range
            if not (const.MIN_CONTOUR_AREA <= area <= const.MAX_CONTOUR_AREA):
                continue

            # Bounding box
            x, y, w, h = cv2.boundingRect(contour)

            # Reject unusually long or thin regions
            aspect_ratio = w / max(h, 1)

            if not (
                const.MIN_ASPECT_RATIO
                <= aspect_ratio
                <= const.MAX_ASPECT_RATIO
            ):
                continue

            moments = cv2.moments(contour)

            if moments["m00"] == 0:
                continue

            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])

            x, y, w, h = cv2.boundingRect(contour)

            category = const.COLOR_CATEGORIES[color]

            detections.append({
                "color": color,
                "category": category,
                "destination": const.BIN_NAMES[category],
                "pixel": [cx, cy],
                "bbox": [x, y, w, h],
                "area_px": float(area)
            })

            draw_color = const.DRAW_COLORS[color]

            cv2.rectangle(
                annotated,
                (x, y),
                (x + w, y + h),
                draw_color,
                2
            )

            cv2.circle(
                annotated,
                (cx, cy),
                4,
                (255, 255, 255),
                -1
            )

            cv2.putText(
                annotated,
                f"{color} - {category}: ({cx}, {cy})",
                (x, max(y - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                draw_color,
                2
            )

    return annotated, detections


# ==========================================
# OBJECT RETRIEVAL
# ==========================================

# Captures an image and identifies colored objects.
def get_objects():

    frame = capture_frame()

    annotated, detections = detect_objects(frame)

    return annotated, detections


# ==========================================
# OBJECT LOCALIZATION
# ==========================================

def calibrate_tabletop(pixel_points, robot_points):
    """
    pixel_points: Nx2 image coordinates
    robot_points: Nx2 robot XY coordinates (meters)
    """
    pixel_points = np.asarray(pixel_points, dtype=np.float32)
    robot_points = np.asarray(robot_points, dtype=np.float32)

    if len(pixel_points) < 4:
        raise ValueError("At least 4 reference points required.")

    H, mask = cv2.findHomography(pixel_points, robot_points)

    if H is None:
        raise RuntimeError("Could not calculate tabletop homography.")

    return H


def pixel_to_robot(u, v, H):
    point = np.array([[[u, v]]], dtype=np.float32)

    transformed = cv2.perspectiveTransform(point, H)

    x, y = transformed[0, 0]
    return float(x), float(y)


# ==========================================
# TEST CONFIGURATIONS
# ==========================================

def test_config():

    print("\n==========================================")
    print("DOFBOT VISION TEST")
    print("==========================================")

    annotated, detections = get_objects()

    print(f"Detected objects: {len(detections)}")

    for obj in detections:
        print(
            f"Color: {obj['color']} | "
            f"Category: {obj['category']} | "
            f"Destination: {obj['destination']} | "
            f"Center: {obj['pixel']}"
        )

    return annotated, detections


# ==========================================
# MAIN - VISION TEST
# ==========================================

if __name__ == "__main__":
    test_config()
