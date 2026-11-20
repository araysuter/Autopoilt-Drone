"""Verify stopped-goal teacher evidence before admitting v2 replay inputs."""
from __future__ import annotations

import re

import numpy as np

from .catalog_collection import launch_conditions
from .hold_collection import HOLD_CONFIG, verify_hold
from .recovery96_env import GOAL_DISTANCE_M, GOAL_HOLD_STEPS, GOAL_SPEED_M_S
from .real_slam_data import signature

HOLD_SOURCE_FILES = ('hold_collection.py', 'hold_replay.py')
LAUNCH_TOLERANCE = 1e-6


def verify_goalhold_manifest(manifest):
    if manifest.get('goal_hold') != HOLD_CONFIG:
        raise ValueError('Stopped-goal replay must use the historical Full60 hold criterion')


def verify_goalhold_evidence(record, *, route):
    """Prove the hold and classify the verified physical launch for loss labels."""
    capture = record.get('original_capture', {})
    if not all(isinstance(capture.get(key), str) and re.fullmatch(r'[0-9a-f]{64}', capture[key])
               for key in ('manifest_sha256', 'data_sha256', 'qa_sha256')):
        raise ValueError(f'Missing original physical capture lineage: {record["route_id"]}')
    with np.load(record['path'], allow_pickle=False) as data, np.load(record['qa_path'], allow_pickle=False) as qa:
        verify_hold(data, qa, record)
        states = qa['physics_state']
        hold = qa['goal_hold_steps']
        distance = qa['goal_distance_m']
        speed = qa['horizontal_speed_m_s']
    n = record['n']
    if (states.ndim != 2 or states.shape[0] != 12*n + 1 or states.shape[1] < 16
            or not np.isfinite(states).all() or distance.dtype != np.float64 or speed.dtype != np.float64
            or signature(record['path']) != record['signature'] or signature(record['qa_path']) != record['qa_signature']):
        raise ValueError(f'Malformed stopped-goal state trace: {record["route_id"]}')
    after_control = states[12::12]
    goal = np.array([*route['goal'], 1.], dtype=np.float64)
    measured_distance = np.linalg.norm(after_control[:, :3] - goal, axis=1)
    measured_speed = np.linalg.norm(after_control[:, 10:12], axis=1)
    if (not np.allclose(distance, measured_distance, atol=1e-8, rtol=0)
            or not np.allclose(speed, measured_speed, atol=1e-8, rtol=0)
            or record['goal_radius_m'] != GOAL_DISTANCE_M
            or not np.isclose(record['goal_distance_m'], measured_distance[-1], atol=1e-8, rtol=0)
            or record['required_clearance_m'] != route['radius']
            or not np.allclose(record['altitude_range_m'], [states[:, 2].min(), states[:, 2].max()], atol=1e-8, rtol=0)):
        raise ValueError(f'Stopped-goal QA differs from post-control physics: {record["route_id"]}')
    valid = (measured_distance < GOAL_DISTANCE_M) & (measured_speed < GOAL_SPEED_M_S)
    consecutive = 0
    for index, inside in enumerate(valid):
        consecutive = consecutive + 1 if inside else 0
        if hold[index] != consecutive or (consecutive >= GOAL_HOLD_STEPS and index != n - 1):
            raise ValueError(f'Invalid stopped-goal control sequence: {record["route_id"]}')
    position, velocity, angular, yaw = launch_conditions(route)
    initial = states[0]
    yaw_delta = np.arctan2(np.sin(initial[9] - yaw), np.cos(initial[9] - yaw))
    expected = np.r_[position, velocity, angular, 0.]
    measured = np.r_[initial[:3], initial[10:16], yaw_delta]
    if not np.allclose(measured, expected, rtol=0, atol=LAUNCH_TOLERANCE):
        raise ValueError(f'Physical launch differs from reviewed provenance: {record["route_id"]}')
    wrapped_yaw = np.arctan2(np.sin(initial[9]), np.cos(initial[9]))
    return bool(np.any(np.abs(np.r_[initial[10:16], wrapped_yaw]) > LAUNCH_TOLERANCE))
