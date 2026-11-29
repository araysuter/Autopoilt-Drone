"""Opt-in, simulator-only OpenVINS input for a 19-channel policy.

A live caller feeds its own completed causal estimator update and 13-channel
sensor state at each pre-control exposure. Recorded playback is valid for the
same trajectory only. The availability mask is separate from the model input.
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .metric_vio_goal import MetricVioGoal
from .openvins_goal_qualification import VALIDATION_BASELINES, assess
from .simulator_goal_history import ExposureHistory
from .simulator_goal_velocity import from_gps
from .vio_replay_benchmark import import_csv

CONTRACT = 'sim-openvins-floor-goal-dense19-v1'
IMU_SLOTS = [3, 4, 5, 6, 7, 9, 10, 11]


class OpenVinsPolicyStream:
    def __init__(self, mission, extrinsic):
        self.estimator = MetricVioGoal(mission, extrinsic)
        self.key = None
        self.last_position = None
        self.history = None
        self.start = None
        self.step = 0

    def update(self, stamp, imu_state13, T_map_camera, lineage, observer_position=None, observer_yaw=None):
        state = np.asarray(imu_state13)
        if state.shape != (13,) or not np.isfinite(state[IMU_SLOTS]).all():
            raise ValueError('Expected eight finite policy IMU and attitude channels')
        if type(lineage) not in (int, np.int32, np.int64) or lineage < -1:
            raise ValueError('Expected an integer map lineage or -1 for unavailable VIO')
        if not np.isclose(stamp, self.step / 20, rtol=0, atol=1e-8):
            raise ValueError('Expected one update per 20 Hz pre-control exposure')
        goal = self.estimator.update(stamp, T_map_camera, lineage, observer_position, observer_yaw)
        self.step += 1
        out = np.zeros(19, dtype=np.float32)
        out[3:8], out[9:12] = state[3:8], state[9:12]
        if not goal[3]:
            self.key = self.last_position = self.history = None
            return out, False
        key = (self.estimator.source, int(lineage))
        point = np.asarray(self.estimator.position, dtype=np.float64)
        if self.key != key:
            self.history = ExposureHistory()
            self.start = stamp
            velocity = np.zeros(3)
        else:
            velocity = 20 * (point - self.last_position)
        measures = np.array([*goal[:3], np.hypot(*velocity[:2]), np.linalg.norm(goal[:3])], dtype=np.float32)
        out[:3], out[8], out[12] = measures[:3], measures[3], measures[4]
        out[13:15] = from_gps(measures, self.estimator.yaw, velocity)
        out[15:] = self.history.update(stamp-self.start, measures)
        self.key, self.last_position = key, point.copy()
        return out, True


def from_recording(root):
    """Read pose and inertial observations only. No simulator truth is loaded."""
    with np.load(root/'sensors.npz', allow_pickle=False) as sensors:
        stamps, extrinsic = sensors['camera_timestamps_s'], sensors['T_body_camera']
    poses = import_csv(root/'poses.csv', stamps, elapsed=0)
    estimator = OpenVinsPolicyStream(json.loads((root/'mission.json').read_text()), extrinsic)
    with np.load(root/'ground.npz', allow_pickle=False) as ground, np.load(root/'imu.npz', allow_pickle=False) as imu:
        if (not np.array_equal(imu['timestamps'], stamps) or not np.array_equal(ground['camera_timestamps_s'], stamps)
                or imu['state'].shape != (len(stamps), 13)):
            raise ValueError('Exposure times and policy IMU samples must align exactly')
        xyz, yaw, ready = ground['launch_body_xyz_m'], ground['launch_yaw_rad'], ground['available']
        states = imu['state']
        if xyz.shape != (len(stamps), 3) or yaw.shape != stamps.shape or ready.shape != stamps.shape:
            raise ValueError('Bootstrap stream length differs from exposure stream')
        output = np.empty((len(stamps), 19), np.float32)
        mask = np.empty(len(stamps), bool)
        for i, stamp in enumerate(stamps):
            output[i], mask[i] = estimator.update(stamp, states[i], poses['T_world_camera'][i], poses['lineage'][i],
                                                  xyz[i] if ready[i] else None, yaw[i] if ready[i] else None)
    return stamps, output, mask


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('recording', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--purpose', choices=['diagnostic', 'training'], required=True)
    cli.add_argument('--validation-root', type=Path)
    cli.add_argument('--split-manifest', type=Path, help='Frozen train manifest required for training export')
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Output exists; choose a fresh destination')
    if args.purpose == 'training':
        from .openvins_goal_qualification import score_validation
        if args.validation_root is None or args.split_manifest is None:
            cli.error('Training requires independent validation recordings and a train manifest')
        report = assess(score_validation(args.validation_root))
        if not report['passed']:
            cli.error(f"OpenVINS terminal qualification failed on {len(VALIDATION_BASELINES)-report['passed_routes']} routes")
        manifest = json.loads(args.split_manifest.read_text())
        capture = json.loads((args.recording/'metadata.json').read_text())
        records = [r for r in manifest['episodes'] if r['directory'] == capture['route_id']]
        if (manifest['split'] != 'train' or len(records) != 1 or records[0]['split'] != 'train'
                or capture['imu_mode'] != 'physics-240hz' or capture['camera_hz'] != 20
                or capture['imu_hz'] != 240 or capture['camera_frames'] != records[0]['n']
                or records[0]['sha256'] != capture['source_sha256']['data.npz']
                or records[0]['qa_sha256'] != capture['source_sha256']['qa.npz']):
            cli.error('Only source-matched training episodes may produce training features')
        from .attitude_collection import file_hash
        frozen = args.split_manifest.parent / records[0]['directory'] / 'data.npz'
        if file_hash(frozen) != records[0]['sha256']:
            cli.error('Recorded training archive differs from its manifest')
        with np.load(frozen, allow_pickle=False) as archive, np.load(args.recording/'imu.npz', allow_pickle=False) as imu:
            states = archive['state']
            mission = json.loads((args.recording/'mission.json').read_text())
            if (not np.array_equal(archive['timestamps'], imu['timestamps'])
                    or not np.array_equal(states[:, IMU_SLOTS], imu['state'][:, IMU_SLOTS])
                    or not np.array_equal(states[0, :3], mission)):
                cli.error('IMU or launch command differs from the selected recorded training flight')
    stamps, state, available = from_recording(args.recording)
    if args.purpose == 'training' and not available.all():
        cli.error('Unavailable geometry needs an explicit policy mask before training')
    with NamedTemporaryFile(dir=args.output.parent) as pending:
        np.savez_compressed(pending, timestamps=stamps, state=state, available=available,
                            contract=CONTRACT, purpose=args.purpose)
        pending.flush()
        os.link(pending.name, args.output)


if __name__ == '__main__':
    main()
