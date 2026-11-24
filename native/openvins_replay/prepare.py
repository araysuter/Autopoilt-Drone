"""Convert public sensor fields to an offline OpenVINS replay directory."""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def prepare(capture: Path, source: Path, output: Path) -> None:
    upstream = source / "config" / "euroc_mav"
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    with np.load(capture / "sensors.npz", allow_pickle=False) as sensors:
        times = sensors["camera_timestamps_s"]
        offsets = sensors["slam_frame_jpeg_offsets"]
        encoded = sensors["slam_frame_jpeg_bytes"]
        if len(offsets) != len(times) + 1 or offsets[-1] != len(encoded):
            raise ValueError("Camera frame offsets do not match camera timestamps")
        with (output / "camera.txt").open("w") as camera:
            for i, stamp in enumerate(times):
                name = f"images/{i:06d}.jpg"
                (output / name).write_bytes(encoded[offsets[i]:offsets[i + 1]].tobytes())
                camera.write(f"{stamp:.17g} {name}\n")
        imu_times = sensors["imu_timestamps_s"]
        if len(imu_times) < 2 or np.any(np.diff(imu_times) <= 0) or np.any(np.diff(times) <= 0):
            raise ValueError("Invalid sensor timestamps")
        imu = np.column_stack((imu_times, sensors["gyro_body_rad_s"], sensors["accel_body_m_s2"]))
        if not np.isfinite(imu).all():
            raise ValueError("Nonfinite IMU measurements")
        np.savetxt(output / "imu.txt", imu, fmt="%.17g")
        rate = 1 / np.median(np.diff(imu_times))
        k = sensors["camera_matrix"]
        h, w = sensors["image_size_hw"]
        extrinsic_rows = "\n".join("    - " + json.dumps(row.tolist()) for row in sensors["T_body_camera"])
        intrinsics = [k[0, 0], k[1, 1], k[0, 2], k[1, 2]]
    (output / "kalibr_imucam_chain.yaml").write_text(
        f"%YAML:1.0\ncam0:\n  T_imu_cam:\n{extrinsic_rows}\n"
        f"  camera_model: pinhole\n  distortion_model: radtan\n  intrinsics: {intrinsics_as_yaml(intrinsics)}\n"
        f"  distortion_coeffs: [0., 0., 0., 0.]\n  resolution: [{w}, {h}]\n  timeshift_cam_imu: 0.0\n"
    )
    imu_config = (upstream / "kalibr_imu_chain.yaml").read_text()
    (output / "kalibr_imu_chain.yaml").write_text(
        re.sub(r"(?m)^(  update_rate:).*", rf"\g<1> {rate:.9g}", imu_config)
    )
    config = (upstream / "estimator_config.yaml").read_text()
    settings = {"use_stereo": "false", "max_cameras": "1", "calib_cam_extrinsics": "false",
                "calib_cam_intrinsics": "false", "calib_cam_timeoffset": "false",
                "gravity_mag": "9.8", "init_dyn_use": "true", "num_opencv_threads": "1",
                "init_dyn_mle_max_threads": "1"}
    for key, value in settings.items():
        config, count = re.subn(rf"(?m)^{key}:.*", f"{key}: {value}", config)
        if count != 1:
            raise ValueError(f"Missing upstream setting {key}")
    (output / "estimator_config.yaml").write_text(config)


def intrinsics_as_yaml(values):
    return json.dumps([float(value) for value in values])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("capture", "source", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    prepare(args.capture, args.source, args.output)
