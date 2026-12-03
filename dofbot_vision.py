# ==========================================
# DOFBOT OBJECT DETECTION & LOCALIZATION
# ==========================================
# Detects colored objects and extracts their
# pixel positions using OpenCV.
# Robot-frame localization will be added later.
# ==========================================

import cv2
import numpy as np


# ==========================================
# COLOR DETECTION SETTINGS
# ==========================================

CAMERA_ID = 0
MIN_CONTOUR_AREA = 300

# OpenCV HSV: H = 0-179, S/V = 0-255
COLOR_RANGES = {
    "RED": [
        ((0, 100, 70), (10, 255, 255)),
        ((170, 100, 70), (179, 255, 255))
    ],
    "GREEN": [
        ((35, 70, 50), (85, 255, 255))
    ],
    "BLUE": [
        ((90, 70, 50), (130, 255, 255))
    ],
    "YELLOW": [
        ((20, 100, 100), (35, 255, 255))
    ]
}

DRAW_COLORS = {
    "RED": (0, 0, 255),
    "GREEN": (0, 255, 0),
    "BLUE": (255, 0, 0),
    "YELLOW": (0, 255, 255)
}

# ==========================================
# WASTE CLASSIFICATION
# ==========================================

COLOR_CATEGORIES = {
    "RED": "TRASH",
    "BLUE": "TRASH",
    "GREEN": "RECYCLABLE",
    "YELLOW": "RECYCLABLE"
}

BIN_NAMES = {
    "TRASH": "TRASH_BIN",
    "RECYCLABLE": "RECYCLING_BIN"
}


# ==========================================
# CAMERA CONTROL
# ==========================================

# Captures a single frame from the DOFBOT camera.
def capture_frame():

    camera = cv2.VideoCapture(CAMERA_ID, cv2.CAP_V4L2)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open DOFBOT camera.")

    try:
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

    for color, ranges in COLOR_RANGES.items():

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

            if area < MIN_CONTOUR_AREA:
                continue

            moments = cv2.moments(contour)

            if moments["m00"] == 0:
                continue

            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])

            x, y, w, h = cv2.boundingRect(contour)

            category = COLOR_CATEGORIES[color]

            detections.append({
                "color": color,
                "category": category,
                "destination": BIN_NAMES[category],
                "pixel": [cx, cy],
                "bbox": [x, y, w, h],
                "area_px": float(area)
            })

            draw_color = DRAW_COLORS[color]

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
