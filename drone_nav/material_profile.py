"""Training-only, episode-consistent independent material sampling.

Geometry, family, goal direction and evaluation palettes are not sampler inputs.
Independent keyed streams draw materials subject to an explicit ground-contrast
constraint; colors are never resampled during an episode.
"""
from __future__ import annotations

import colorsys
from copy import deepcopy
import hashlib
import json
import random

PROFILE_VERSION = 'episode-independent-materials-v1'
OBJECT_SLOTS = 160
_METADATA = {'version': PROFILE_VERSION, 'scope': 'training_and_grouped_validation_only',
    'sampling': 'sha256_keyed_component_streams_hsv_uniform_with_ground_contrast',
    'ground_hsv_ranges': [[0., 1.], [.05, .55], [.25, .70]],
    'object_hsv_ranges': [[0., 1.], [.25, .90], [.20, .95]],
    'crown_hsv_ranges': [[0., 1.], [.20, .85], [.20, .90]],
    'goal_hsv_ranges': [[0., 1.], [.50, .95], [.70, .98]],
    'object_slots': OBJECT_SLOTS, 'crown_slots': OBJECT_SLOTS, 'alpha': 1., 'resample_per_frame': False,
    'minimum_ground_luminance_difference': {'objects': .18, 'crowns': .15, 'goal': .23},
    'luminance': 'linear_weighted_rgb_0.2126_0.7152_0.0722_no_gamma_claim',
    'max_rejection_draws': 128, 'fallback': 'contrast_safe_grayscale_0.95_or_0.05',
    'independence': 'separate_rng_stream_per_ground_object_index_crown_goal;contrast_is_conditional_on_ground',
    'student_visibility': 'rendered_rgb_only_no_material_identifiers'}


def profile_metadata():
    return deepcopy(_METADATA)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def luminance(rgb):
    return sum(float(channel) * weight for channel, weight in zip(rgb[:3], (.2126, .7152, .0722)))


def material_assignment(appearance_seed):
    if type(appearance_seed) is not int or not 0 <= appearance_seed < 2**63:
        raise ValueError('appearance_seed must be an integer in0..2**63-1')
    def stream(name):
        return random.Random(int(hashlib.sha256(f'{PROFILE_VERSION}:{appearance_seed}:{name}'.encode()).hexdigest(), 16))
    def draw(name, ranges, floor=None, contrast=0.):
        rng = stream(name)
        for _ in range(_METADATA['max_rejection_draws']):
            color = list(colorsys.hsv_to_rgb(*(rng.uniform(*limits) for limits in ranges))) + [1.]
            if floor is None or abs(luminance(color) - luminance(floor)) >= contrast:
                return color
        gray = .95 if luminance(floor) < .5 else .05
        return [gray, gray, gray, 1.]
    floor = draw('ground', _METADATA['ground_hsv_ranges'])
    objects = [draw(f'object:{index}', _METADATA['object_hsv_ranges'], floor, .18)
               for index in range(OBJECT_SLOTS)]
    crowns = [draw(f'crown:{index}', _METADATA['crown_hsv_ranges'], floor, .15)
              for index in range(OBJECT_SLOTS)]
    return {'ground_rgba': floor, 'base_rgba': objects[0], 'obstacle_rgba': objects,
            'tree_rgba': crowns[0], 'crown_rgba': crowns,
            'goal_rgba': draw('goal', _METADATA['goal_hsv_ranges'], floor, .23)}
