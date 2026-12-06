# ==========================================
# DOFBOT CONFIGURATION AND CONSTANTS
# ==========================================
#
# Description:
#     Centralizes configuration settings for the Yahboom DOFBOT robotic arm.
#
#     Defines robot geometry, joint limits, trajectory parameters, 
#     and inverse kinematics solver settings.
#
#     Configures simulation and hardware operation, servo position tolerances, 
#     feedback sampling, and logging.
#
#     Stores predefined robot command sequences and selects the active 
#     sequence for execution.
#
#     Edit this file to change experiment settings without modifying 
#     the controller or kinematics modules.
#
# ==========================================

import numpy as np


# ==========================================
# QUICK SETTINGS - EDIT MOST OFTEN
# ==========================================

# True = simulation only; False = command the physical DOFBOT
TEST = False

# Duration of each MOVE_TO trajectory (seconds)
TOTAL_TIME = 3

# Record actual joint feedback once every this many trajectory frames
TRACKING_INTERVAL = 5

# Enable or disable PID feedback control
PID_ENABLED = True

# Calculate PID every this many trajectory frames
PID_UPDATE_INTERVAL = 5

# Simulate gradual servo movement instead of immediately reaching the commanded position
SIMULATE_SERVO_LAG = True


# ==========================================
# COMMAND SEQUENCES - EDIT AS NEEDED
# ==========================================

# Each entry is (command, target joint angles).
# MOVE_TO targets contain five angles in degrees.
# GRAB / DROP do not require target joint angles.
PICK_AND_PLACE = [
    ("MOVE_TO", [45, 120, 140, 100, 95]),
    ("GRAB", None),
    ("MOVE_TO", [90, 90, 90, 90, 90]),
    ("DROP", None),
]

TEST_SEQUENCE = [
    ("MOVE_TO", [45, 120, 140, 100, 95]),
    ("MOVE_TO", [90, 90, 90, 90, 90]),
]

RESET = [
    ("MOVE_TO", [90, 90, 90, 90, 90]),
    ("DROP", None),
]

RESET_OTHER = [
    ("MOVE_TO", [45, 120, 140, 100, 95]),
    ("GRAB", None),
]

# Choose the sequence to run (change only this line).
ACTIVE_SEQUENCE = RESET


# ==========================================
# SERVO SETTINGS
# ==========================================

# Gripper servo number and target angles (degrees).
GRIPPER_ID = 6
GRIPPER_OPEN = 60
GRIPPER_CLOSED = 130
GRIPPER_WAIT = 1.5  # Seconds; retained for existing callers.

# Joint limits in degrees. Verify against the actual robot before hardware use.
JOINT_MIN = np.array([0, 0, 0, 0, 0], dtype=float)
JOINT_MAX = np.array([180, 180, 180, 180, 180], dtype=float)


# ==========================================
# SIMULATED SERVO RESPONSE
# ==========================================

# Servo response time constant (seconds).
# Larger values produce slower servo response.
SIM_SERVO_TAU = 0.15


# ==========================================
# FEEDBACK AND POSITION VERIFICATION
# ==========================================

# Joint target verification.
JOINT_POSITION_TOL = 2.0       # Degrees
JOINT_POSITION_TIMEOUT = 5.0   # Seconds
JOINT_FEEDBACK_INTERVAL = 0.05 # Seconds between feedback reads
JOINT_READ_WAIT = 0.07 # Seconds

# Gripper target verification.
GRIPPER_POSITION_TOL = 2.0       # Degrees
GRIPPER_POSITION_TIMEOUT = 5.0   # Seconds
GRIPPER_FEEDBACK_INTERVAL = 0.05 # Seconds between feedback reads
GRIPPER_READ_WAIT = 0.07 # Seconds


# ==========================================
# TRAJECTORY AND ROBOT GEOMETRY
# ==========================================

# Number of points per MOVE_TO trajectory.
N = 100
lam = np.linspace(0, 1, N)

# Measured/assumed robot link lengths (meters).
# Normally keep these fixed unless recalibrating the robot model.
l0 = 0.061
l1 = 0.0435
l2 = 0.08285
l3 = 0.08285
l4 = 0.07385
l5 = 0.05457

LINK_LENGTHS = [l0, l1, l2, l3, l4, l5]


# ==========================================
# PID FEEDBACK CONTROL SETTINGS
# ==========================================

# Movement without an object
PID_UNLOADED = {
    "KP": np.array([0.6, 0.7, 0.7, 0.5, 0.4]),
    "KI": np.array([0.7, 0.5, 0.7, 0.5, 0.6]),
    "KD": np.zeros(5)
}

# Movement while carrying an object
PID_LOADED = {
    "KP": np.array([0.6, 0.7, 0.7, 0.5, 0.4]),
    "KI": np.array([0.7, 0.5, 0.7, 0.5, 0.6]),
    "KD": np.zeros(5)
}

PID_MAX_CORRECTION = 2.0
PID_INTEGRAL_LIMIT = 5.0


# ==========================================
# INVERSE KINEMATICS SETTINGS
# ==========================================

POSITION_TOL = 1e-4      # Meters
ORIENTATION_TOL = 1e-3   # Radians
IK_ATTEMPTS = 24         # Number of solver attempts


# ==========================================
# CAMERA VISION SETTINGS
# ==========================================

CAMERA_ID = 0

# HSV color detection ranges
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

# BGR colors for drawing annotations
DRAW_COLORS = {
    "RED": (0, 0, 255),
    "GREEN": (0, 255, 0),
    "BLUE": (255, 0, 0),
    "YELLOW": (0, 255, 255)
}

# Object classification
COLOR_CATEGORIES = {
    "RED": "TRASH",
    "BLUE": "TRASH",
    "GREEN": "RECYCLABLE",
    "YELLOW": "RECYCLABLE"
}

# Sorting destinations
BIN_NAMES = {
    "TRASH": "TRASH_BIN",
    "RECYCLABLE": "RECYCLING_BIN"
}

MIN_CONTOUR_AREA = 900
MAX_CONTOUR_AREA = 20000

MIN_SOLIDITY = 0.85
MIN_EXTENT = 0.55

MIN_ASPECT_RATIO = 0.5
MAX_ASPECT_RATIO = 2.0


# ==========================================
# CAMERA CALIBRATION SETTINGS
# ==========================================

# Checkerboard dimensions
CHECKERBOARD_SIZE = (7, 5)   # 8x6 squares = 7x5 internal corners
CHECKERBOARD_SQUARE_SIZE = 0.031  # meters

# Checkerboard position relative to robot base (meters)
CHECKERBOARD_ORIGIN = np.array([
    0.160,    # X
    -0.124,   # Y
    0.0       # Z (assumed)
])

# Calibration output
CAMERA_CALIBRATION_FILE = "calibration/camera_intrinsics.npz"


# ==========================================
# LOGGING AND REPORT FILES
# ==========================================

# INFO: minimal events in console; DEBUG: detailed events in log file.
CONSOLE_LOG_LEVEL = "INFO"
FILE_LOG_LEVEL = "DEBUG"
LOG_FOLDER = "reports"
