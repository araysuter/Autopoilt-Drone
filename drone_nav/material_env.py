"""Visual-material adapter; old scene, physics, cadence and observations are inherited."""
from copy import deepcopy

from .planner_sim import PlannerEnv, planner_settings
from .scene_suite import DIVERSE_SUITE
from .material_profile import PROFILE_VERSION, material_assignment, canonical_hash


def environment_metadata():
    value = planner_settings(DIVERSE_SUITE)
    value['appearance_version'] = PROFILE_VERSION
    return value


class MaterialEnv(PlannerEnv):
    """Change PyBullet visual colors before the first RGB frame, never collision shapes."""
    def __init__(self, *, appearance_seed, suite=DIVERSE_SUITE, **kwargs):
        if suite != DIVERSE_SUITE:
            raise ValueError('Material pilot requires the unchanged diverse20 geometry suite')
        self.materials = material_assignment(appearance_seed)
        self.appearance_seed = appearance_seed
        self.materials_sha256 = canonical_hash(self.materials)
        self._material_pending = False
        self._material_goal_id = None
        super().__init__(suite=suite, **kwargs)

    def _reset_suite(self, seed, family):
        self._material_pending, self._material_goal_id = True, None
        super()._reset_suite(seed, family)

    def _box(self, center, half_extents, color, collision=True):
        ident = super()._box(center, half_extents, color, collision)
        if not collision:
            if self._material_goal_id is not None:
                raise ValueError('Unexpected multiple noncollision markers; adapter needs a new version')
            self._material_goal_id = ident
        return ident

    def _camera(self):
        if self._material_pending:
            if self._material_goal_id is None:
                raise ValueError('Material colors must be applied after the goal marker exists')
            p, materials = self.p, self.materials
            drone_ids = {int(value) for value in self.aviary.DRONE_IDS}
            bodies = {p.getBodyUniqueId(index, physicsClientId=self.client)
                      for index in range(p.getNumBodies(physicsClientId=self.client))}
            ground_ids = bodies - drone_ids - set(self.obstacle_ids) - {self._material_goal_id}
            if len(ground_ids) != 1:
                raise ValueError('Unexpected background bodies; do not silently recolor unknown geometry')
            def color(ident, rgba):
                p.changeVisualShape(ident, -1, rgbaColor=rgba, physicsClientId=self.client)
            color(next(iter(ground_ids)), materials['ground_rgba'])
            cursor = 0
            for index, obstacle in enumerate(self.scene.obstacles):
                if obstacle.kind == 'tree':
                    color(self.obstacle_ids[cursor], materials['crown_rgba'][index % len(materials['crown_rgba'])])
                    cursor += 1
                color(self.obstacle_ids[cursor], materials['obstacle_rgba'][index % len(materials['obstacle_rgba'])])
                cursor += 1
            if cursor != len(self.obstacle_ids):
                raise ValueError('Obstacle-body mapping differs from the frozen base renderer')
            color(self._material_goal_id, materials['goal_rgba'])
            self.appearance = deepcopy(materials)
            self._material_pending = False
        return super()._camera()

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        # Simulator provenance only: this info object is never supplied to actor.predict.
        info = {**info, 'material_profile_version': PROFILE_VERSION,
                'materials_sha256': canonical_hash(self.appearance)}
        return observation, reward, terminated, truncated, info
