import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from drone_nav.stella_anchor_pilot import extract_prefixes, feature_bridge, radial_errors, write_results


class RadialErrorTests(unittest.TestCase):
    def test_scale_is_fitted_before_holdout_and_separately_per_map(self):
        rows = []
        for lineage, scale in [(0, 2.), (1, 5.)]:
            for index in range(12):
                truth = np.array([index * .1, 0., 0.])
                estimate = truth * scale + 90 * lineage
                if index >= 6:
                    estimate[0] += scale * .3
                rows.append((lineage, estimate, truth))
        np.testing.assert_allclose(radial_errors(rows), [.3] * 12)

    def test_low_excitation_does_not_yield_a_calibrated_error(self):
        rows = [(0, np.array([i, 0, 0]), np.zeros(3)) for i in range(20)]
        self.assertEqual(radial_errors(rows), [])

    def test_manifest_extracts_only_the_aligned_prefix_and_rejects_modified_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            route = root / 'train-0'
            route.mkdir()
            stamps = np.arange(3) / 20.
            np.savez(route / 'data.npz', timestamps=stamps, slam_frame_jpeg_offsets=[0, 1, 3, 4],
                     slam_frame_jpeg_bytes=np.array([4, 3, 2, 1], dtype=np.uint8))
            xyz = np.arange(21).reshape(7, 3)
            np.savez(route / 'qa.npz', timestamps=stamps, physics_state=xyz)
            row = dict(directory=route.name, n=3, family='example', scenario='baseline')
            for name, key in [('data.npz', 'sha256'), ('qa.npz', 'qa_sha256')]:
                row[key] = hashlib.sha256((route / name).read_bytes()).hexdigest()
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps(dict(split='train', camera={}, mapper_config={}, episodes=[row])))
            out = root / 'clips'
            out.mkdir()
            extract_prefixes(manifest, [route.name], 2, out)
            metadata = json.loads((out / route.name / 'clip.json').read_text())
            self.assertEqual(metadata['physics_xyz'], xyz[[0, 2]].tolist())
            self.assertEqual((out / route.name / 'jpeg.bin').read_bytes(), bytes([4, 3, 2]))
            with (route / 'qa.npz').open('ab') as stream:
                stream.write(b'altered')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                extract_prefixes(manifest, [route.name], 2, out)

    def test_feature_override_changes_only_the_private_config_passed_to_the_bridge(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / 'camera config.yaml'
            config.write_text('Camera: {}\n')
            bridge = Path(temp) / 'mock bridge'
            bridge.write_text('#!/bin/sh\ncat "$1"\nprintf "%s" "$2"\n')
            bridge.chmod(0o700)
            with feature_bridge(bridge, 400) as wrapper:
                stdout = subprocess.check_output([wrapper, config, 'vocabulary'], text=True)
            self.assertEqual(stdout, 'Camera: {}\n\nPreprocessing:\n  min_size: 400\nvocabulary')
            with feature_bridge(bridge, None) as unmodified:
                self.assertEqual(unmodified, bridge)

    def test_results_publish_once_and_invalid_output_is_never_visible(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'result.json'
            with self.assertRaises(ValueError):
                write_results(path, [float('nan')])
            self.assertFalse(path.exists())
            write_results(path, [1])
            with self.assertRaises(FileExistsError):
                write_results(path, [2])
            self.assertEqual(json.loads(path.read_text()), [1])
