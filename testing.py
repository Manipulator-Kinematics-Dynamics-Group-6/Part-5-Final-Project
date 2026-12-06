"""Supervised one-block DOFBOT pickup using existing detection JSON and controller.

IMPORTANT: The supplied board offset is not sufficient to define robot coordinates.
Edit/verify BOARD_INNER_CORNER_BASE_XY_M, BOARD_X_AXIS_YAW_DEG and grasp height,
then use --plan and confirm positions before --execute. Never move camera between setup and detect.

Usage:
  python3 dofbot_pick_once.py --plan
  python3 dofbot_pick_once.py --execute

Requires: dofbot_kinematics.py, dofbot_controller.py, constants.py,
          calibration/detections_board_xy.json
"""
import argparse
import json
from pathlib import Path
import numpy as np

# ==========================================
# VERIFY THESE BEFORE ALLOWING ROBOT MOTION
# ==========================================
# Supplied 160/-124 mm robot->board offset has an UNKNOWN reference corner.
# It is NOT safe to assume the first INNER corner is that point.
BOARD_INNER_CORNER_BASE_XY_M = None  # e.g. (0.160, -0.124) ONLY IF VERIFIED
BOARD_X_AXIS_YAW_DEG = None          # board +X axis angle relative to base +X
TABLE_Z_BASE_M = None               # measured/verified table height in robot base frame
BLOCK_GRASP_Z_OFFSET_M = None       # desired end-effector grasp point above table
APPROACH_CLEARANCE_M = 0.05
# Existing known joint pose as a tool orientation template. Check physical tool orientation.
GRASP_ORIENTATION_JOINTS_DEG = [45, 120, 140, 100, 95]
DATA_FILE = Path('calibration/detections_board_xy.json')


def select_target():
    if not DATA_FILE.exists():
        raise FileNotFoundError('Missing detection JSON. Run: %run dofbot_localize.py detect')
    data = json.loads(DATA_FILE.read_text())
    objects = data.get('detections', [])
    if not objects:
        raise RuntimeError('No colored objects found. Improve detection first.')
    # Largest detection first; user can remove other blocks for a one-block test.
    obj = max(objects, key=lambda o: o.get('area_px', 0))
    p = np.asarray(obj['board_xy_m'], dtype=float)
    print('Selected:', obj['color'], obj['category'], 'pixel', obj['pixel'],
          'board XY (mm)', np.round(p * 1000, 1))
    return obj, p


def board_to_base(p):
    if BOARD_INNER_CORNER_BASE_XY_M is None or BOARD_X_AXIS_YAW_DEG is None:
        raise RuntimeError('Board-to-base transform UNVERIFIED. Set the INNER corner origin and axis angle first.')
    origin = np.asarray(BOARD_INNER_CORNER_BASE_XY_M, dtype=float)
    if origin.shape != (2,):
        raise ValueError('BOARD_INNER_CORNER_BASE_XY_M must be two numbers')
    angle = np.deg2rad(BOARD_X_AXIS_YAW_DEG)
    R = np.array([[np.cos(angle), -np.sin(angle)],
                  [np.sin(angle), np.cos(angle)]])
    return origin + R @ p


def plan():
    obj, p = select_target()
    xy = board_to_base(p)
    if TABLE_Z_BASE_M is None or BLOCK_GRASP_Z_OFFSET_M is None:
        raise RuntimeError('Verify TABLE_Z_BASE_M and BLOCK_GRASP_Z_OFFSET_M before planning.')
    grasp = np.array([xy[0], xy[1], TABLE_Z_BASE_M + BLOCK_GRASP_Z_OFFSET_M])
    approach = grasp + np.array([0.0, 0.0, APPROACH_CLEARANCE_M])
    if not np.isfinite(grasp).all() or np.linalg.norm(grasp[:2]) > 0.31 or grasp[2] < 0.01:
        raise ValueError('Target out of broad safety bounds; do not move robot.')
    import dofbot_kinematics as kin
    R, _ = kin.fwdkin_Dofbot(np.asarray(GRASP_ORIENTATION_JOINTS_DEG))
    # IK output is shape (5, n); prefer a valid near-by solution.
    import dofbot_controller as controller
    q_now = np.asarray(controller.get_joint_angles(), dtype=float)
    qa = kin.invkin_Dofbot(R, approach, qstart=q_now)
    if qa.size == 0:
        raise RuntimeError('No IK solution for approach position and selected orientation.')
    q_approach = qa[:, np.argmin(np.linalg.norm(qa-q_now[:,None], axis=0))]
    qg = kin.invkin_Dofbot(R, grasp, qstart=q_approach)
    if qg.size == 0:
        raise RuntimeError('No IK solution for grasp position and selected orientation.')
    q_grasp = qg[:, np.argmin(np.linalg.norm(qg-q_approach[:,None], axis=0))]
    print('BASE target XY (m):', np.round(xy, 4))
    print('Approach XYZ (m):', np.round(approach, 4))
    print('Grasp XYZ (m):   ', np.round(grasp, 4))
    print('Approach joints:', np.round(q_approach, 1))
    print('Grasp joints:   ', np.round(q_grasp, 1))
    print('Check these coordinates physically BEFORE moving anything.')
    return obj, q_approach, q_grasp


def move_to(q_target, grip):
    import dofbot_kinematics as kin
    import dofbot_controller as controller
    q_now = np.asarray(controller.get_joint_angles(), dtype=float)
    kin.generate_trajectory(q_now, q_target)
    controller.execute_trajectory(grip)


def execute():
    import constants as const
    import dofbot_controller as controller
    if const.TEST:
        print('TEST=True: moving simulated robot ONLY.')
    else:
        print('HARDWARE MODE: ensure clear workspace and an accessible power cutoff.')
    obj, q_approach, q_grasp = plan()
    ack = input('Verify board frame, target XY, tool direction and clearance. Type APPROACH to proceed: ')
    if ack != 'APPROACH':
        print('Cancelled.'); return
    controller.command_gripper(const.GRIPPER_OPEN)
    move_to(q_approach, const.GRIPPER_OPEN)
    ack = input('At approach pose. Check alignment and collision clearance. Type LOWER to proceed: ')
    if ack != 'LOWER':
        print('Stopped at approach.'); return
    move_to(q_grasp, const.GRIPPER_OPEN)
    ack = input('At grasp pose. Check gripper alignment. Type GRAB to close: ')
    if ack != 'GRAB':
        print('Stopped at grasp.'); return
    controller.command_gripper(const.GRIPPER_CLOSED)
    ack = input('Ready to lift? Type LIFT to return to approach pose: ')
    if ack == 'LIFT':
        move_to(q_approach, const.GRIPPER_CLOSED)
    print('Pickup attempt complete (no automatic bin movement).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--execute', action='store_true')
    a = parser.parse_args()
    if a.execute:
        execute()
    else:
        plan()
