"""24 m remembered raster of the causal depth/VIO surrogate, not visual SLAM.

Cells remain .25 m, while the egocentric crop grows from32 to96 cells. Sensor
range stays8 m. Unknown regions remain zero, including occluded cells; the
larger crop supplies remembered evidence, never unseen scene geometry.
"""
from dataclasses import dataclass
from .slam_observation import SlamConfig as _Map32Config, SimulatedSlam as _Map32Slam

SLAM_OBSERVATION_CONTRACT = 'simulated-noisy-vio-localgoal13-visibledepth-map3x96-v1'
CONTRACT = SLAM_OBSERVATION_CONTRACT


@dataclass(frozen=True)
class SlamConfig(_Map32Config):
    ego_size: int = 96

    def __post_init__(self):
        if self.ego_size != 96:
            raise ValueError('This version requires a 96-cell ego grid')
        # Delegate every other validation without weakening the old contract.
        _Map32Config(**{**self.__dict__, 'ego_size': 32})


class SimulatedSlam(_Map32Slam):
    def __init__(self, config=None):
        config = SlamConfig() if config is None else config
        if not isinstance(config, SlamConfig):
            raise TypeError('Expected map96 SlamConfig')
        super().__init__(config)

    def metadata(self):
        return {**super().metadata(), 'observation_contract': CONTRACT,
            'student_inputs': ['estimated_state13','visible_depth_map3x96'],
            'map_axes': 'robot[48,48]; forward decreases row; left decreases column',
            'map_resolution_m': .25, 'map_extent_m': 24., 'map_shape': [3,96,96],
            'unknown': 'all zero; no inferred occupancy or clearing outside measured rays'}
