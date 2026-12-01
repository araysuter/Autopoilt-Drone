import numpy as np
import pytest
from camera_depth_fusion import CameraProfile, DepthResult, WideCenterDepth, project_scan


def test_calibrated_projection_and_unknown():
    profile = CameraProfile.simulator_90deg(size=8, pitch_deg=0)
    z = np.full((8, 8), np.nan, np.float32)
    z[4, 4] = 2.
    seen = np.isfinite(z)
    result = DepthResult(z, seen.astype(np.float32), seen, 0)
    scan = project_scan(result, profile, bins=360)
    assert np.isclose(scan[0], 2.06)
    assert np.count_nonzero(np.isfinite(scan)) == 1
    # A 90 degree yaw rotation maps forward to left; camera offset rotates too.
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    turned = project_scan(result, profile, body_to_level=rot)
    assert np.isclose(turned[90], 2.06)


def test_wide_center_single_batch_schedule_and_conflicts():
    class Backend:
        calls = 0
        def __call__(self, images):
            self.calls += 1
            assert len(images) == 2 and images[0].shape == images[1].shape == (8, 8, 3)
            wide = np.full((8, 8), 2., np.float32)
            wide[0, 0] = np.nan
            return np.stack([wide, np.full((8, 8), 4., np.float32)])
    backend = Backend()
    fusion = WideCenterDepth(CameraProfile.simulator_90deg(8, 0), backend, interval_steps=3)
    image = np.full((8, 8, 3), 127, np.uint8)
    before = image.copy()
    output = fusion.update(image, 0)
    assert np.array_equal(image, before)
    assert not output.observed[0, 0] and np.isnan(output.optical_z_m[0, 0])
    assert output.optical_z_m[4, 4] == 2 and output.confidence[4, 4] == pytest.approx(.1)
    assert fusion.update(image, 2) is output and backend.calls == 1
    assert fusion.update(image, 3).step == 3 and backend.calls == 2
    with pytest.raises(ValueError):
        fusion.update(image, 2)
    fusion.reset()
    assert fusion.update(image, 0).step == 0


def test_invalid_extrinsics_rejected():
    with pytest.raises(ValueError):
        CameraProfile(8, 8, 4, 4, 4, 4, np.eye(3) * 2)


def test_conflicting_near_return_is_kept_but_unknown_stays_unknown():
    p = CameraProfile.simulator_90deg(8, 0)
    def backend(images):
        wide = np.full((8, 8), np.nan, np.float32)
        wide[4, 4] = 2.25
        center = np.full((8, 8), .89, np.float32)
        # Leave a pixel outside the center crop unobserved.
        return np.stack([wide, center])
    fusion = WideCenterDepth(p, backend)
    result = fusion.update(np.zeros((8, 8, 3), dtype=np.uint8), 0)
    assert result.optical_z_m[4, 4] == pytest.approx(.89)
    assert result.confidence[4, 4] == pytest.approx(.1)
    scan = project_scan(result, p)
    assert scan[0] <= .95 + 1e-6
    assert np.isnan(scan[180])
