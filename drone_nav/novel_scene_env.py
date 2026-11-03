"""Isolated world construction for novel48; existing simulator modules are untouched."""
from __future__ import annotations

import numpy as np

from .planner_sim import PlannerEnv
from .scene_suite import DIVERSE_SUITE
from .novel_scene_suite import (SUITE, materialize_scene, shifted_appearance,
                               validate_manifest, geometry_sha256)


class NovelSceneEnv(PlannerEnv):
    """Same observation, camera, physics, tracker and termination; new visible world.

    The descriptor and scene are simulator-only. The inherited observation has
    exactly RGB, state13 and cadence timestamps; no route, palette ID or map.
    """
    def __init__(self, *, manifest, case_index, frozen_candidate_sha256=None, **kwargs):
        self.manifest = validate_manifest(manifest)
        self.case = manifest['cases'][case_index]
        self.case_index, self.frozen_candidate_sha256 = case_index, frozen_candidate_sha256
        # Access check before allocating a physics client, including sealed-final.
        self._selected_scene = materialize_scene(manifest, case_index,
            frozen_candidate_sha256=frozen_candidate_sha256)
        expected = {'family': self.case['family'], 'suite': DIVERSE_SUITE, 'scene_perturbation': None}
        for key, value in expected.items():
            if key in kwargs and kwargs[key] != value:
                raise ValueError(f'Novel scene factory {key} mismatch')
            kwargs[key] = value
        super().__init__(**kwargs)
        self.scene_version = SUITE

    def _reset_suite(self, seed, family):
        from .scenes import plan_route
        if seed != self.case['seed'] or family != self.case['family']:
            raise ValueError('Reset must match the immutable scenario descriptor')
        self.scene = self._selected_scene
        self.family = self.scene.family
        self.geometry_sha256 = geometry_sha256(self.scene)
        self.route = np.asarray(plan_route(self.scene, clearance=.4), dtype=float)
        self.goal = np.array([*self.scene.goal, 1.])
        rng = np.random.default_rng(seed)
        offset = rng.uniform(-self.initial_position_jitter, self.initial_position_jitter, 3)
        offset[2] = np.clip(offset[2], -.1, .1)
        yaw = float(rng.uniform(-self.initial_yaw_jitter, self.initial_yaw_jitter))
        if self.case['mirror_y']:
            offset[1], yaw = -offset[1], -yaw
        self.aviary.INIT_XYZS = np.array([[*self.scene.start, 1.]]) + offset
        self.aviary.INIT_RPYS = np.array([[0., 0., yaw]])
        raw, _ = self.aviary.reset(seed=seed)
        self.raw = np.asarray(raw[0], dtype=np.float64)
        self.controller.reset()
        self.steps = self._ticks = 0
        self._yaw_target = yaw
        self._done, self._ready = False, True
        self.obstacle_ids = []
        p = self.p
        appearance = shifted_appearance(self.manifest, self.case_index,
            frozen_candidate_sha256=self.frozen_candidate_sha256)
        self.appearance = appearance
        drone_ids = {int(value) for value in self.aviary.DRONE_IDS}
        for index in range(p.getNumBodies(physicsClientId=self.client)):
            ident = p.getBodyUniqueId(index, physicsClientId=self.client)
            if ident not in drone_ids:
                p.changeVisualShape(ident, -1, rgbaColor=appearance['ground_rgba'], physicsClientId=self.client)
        for index, obj in enumerate(self.scene.obstacles):
            color = appearance['obstacle_rgba'][index % len(appearance['obstacle_rgba'])]
            if obj.kind == 'box':
                ident = self._box([obj.x, obj.y, obj.height / 2], [obj.half_x, obj.half_y, obj.height / 2], color)
            else:
                shape = p.createCollisionShape(p.GEOM_CYLINDER, radius=obj.half_x, height=obj.height,
                                               physicsClientId=self.client)
                visual = p.createVisualShape(p.GEOM_CYLINDER, radius=obj.half_x, length=obj.height,
                                             rgbaColor=color, physicsClientId=self.client)
                ident = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape, baseVisualShapeIndex=visual,
                    basePosition=[obj.x, obj.y, obj.height / 2], physicsClientId=self.client)
                if obj.kind == 'tree':
                    canopy = p.createVisualShape(p.GEOM_SPHERE, radius=.8,
                        rgbaColor=appearance['tree_rgba'], physicsClientId=self.client)
                    crown = p.createCollisionShape(p.GEOM_SPHERE, radius=.8, physicsClientId=self.client)
                    self.obstacle_ids.append(p.createMultiBody(baseMass=0, baseCollisionShapeIndex=crown,
                        baseVisualShapeIndex=canopy, basePosition=[obj.x, obj.y, obj.height + .5], physicsClientId=self.client))
            self.obstacle_ids.append(ident)
        self._box([*self.scene.goal, .025], [.25, .25, .025], appearance['goal_rgba'], collision=False)
        self._camera()
