"""Canonical, privileged recovery labels for simulator-only collection.

The cached object contains only scene geometry and goal costs. No visited pose,
old route, student output or episode history influences a subsequent label.
Never supply this object's routes, costs or status to a learned policy.
"""
from __future__ import annotations

import heapq
import math
import numpy as np

from .scenes import segment_clear

TEACHER_CONTRACT = 'canonical-visibilitygraph-currentpose-world-waypoints3-v1'
# The unchanged tracker accepts a waypoint within .08 m and travels up to .06 m
# between replans. Reserve .15 m at route corners instead of grazing clearance.
CORNER_PAD_M = .15
LOOKAHEAD_M = (.35, .7, 1.2)
WAYPOINT_LIMITS = np.array([2., 2., .5], dtype=np.float32)


def _segments_clear(starts, ends, scene, clearance):
    """Vectorized equivalent of scenes.segment_clear for arrays [N,2]."""
    starts, ends = np.asarray(starts, dtype=float), np.asarray(ends, dtype=float)
    xmin, xmax, ymin, ymax = scene.bounds
    low_bound = np.array([xmin, ymin]) + clearance
    high_bound = np.array([xmax, ymax]) - clearance
    valid = np.all((starts > low_bound) & (starts < high_bound) &
                   (ends > low_bound) & (ends < high_bound), axis=1)
    delta = ends - starts
    parallel = np.abs(delta) < 1e-12
    divisor = np.where(parallel, 1., delta)
    for obstacle in scene.obstacles:
        low = np.array([obstacle.x-obstacle.half_x, obstacle.y-obstacle.half_y]) - clearance
        high = np.array([obstacle.x+obstacle.half_x, obstacle.y+obstacle.half_y]) + clearance
        first, last = (low-starts)/divisor, (high-starts)/divisor
        enter = np.where(parallel, -np.inf, np.minimum(first, last))
        leave = np.where(parallel, np.inf, np.maximum(first, last))
        parallel_outside = np.any(parallel & ((starts < low) | (starts > high)), axis=1)
        hit = (~parallel_outside &
               (np.maximum(0., enter.max(axis=1)) <= np.minimum(1., leave.min(axis=1))))
        valid &= ~hit
    return valid


class RecoveryTeacher:
    """Collision-checked shortest graph route from each current pose to the goal.

    Rectangle corners use an additional 15 cm pad to accommodate the unchanged
    tracker's corner tolerance and motion between plans. Graph edges still use
    exact requested clearance; the pad is not a dynamic-safety guarantee.
    The visibility graph and reverse Dijkstra field are
    deterministic functions of the immutable scene, goal and clearance alone.
    Costs are graph route lengths, not a promise of physical recoverability.
    """

    def __init__(self, scene, clearance=.35):
        if not math.isfinite(clearance) or clearance < 0:
            raise ValueError('clearance must be finite and nonnegative')
        self.scene, self.clearance = scene, float(clearance)
        margin = self.clearance + CORNER_PAD_M
        xmin, xmax, ymin, ymax = scene.bounds
        candidates = [(x, y) for x in (xmin+margin, xmax-margin)
                      for y in (ymin+margin, ymax-margin)]
        for obj in scene.obstacles:
            candidates.extend((x, y) for x in (obj.x-obj.half_x-margin, obj.x+obj.half_x+margin)
                              for y in (obj.y-obj.half_y-margin, obj.y+obj.half_y+margin))
        # Stable indices provide deterministic equal-cost tie breaking.
        points = sorted(set(candidates) - {tuple(scene.goal)})
        points = [tuple(scene.goal), *points]
        points = np.asarray(points, dtype=np.float64)
        safe = _segments_clear(points, points, scene, self.clearance)
        self.goal_safe = bool(safe[0])
        self.nodes = points[np.r_[True, safe[1:]]]
        n = len(self.nodes)
        starts = np.repeat(self.nodes, n, axis=0)
        ends = np.tile(self.nodes, (n, 1))
        visible = _segments_clear(starts, ends, scene, self.clearance).reshape(n, n)
        lengths = np.linalg.norm(self.nodes[:, None]-self.nodes[None, :], axis=2)
        self.edges = np.where(visible, lengths, np.inf)
        np.fill_diagonal(self.edges, np.inf)
        self.costs = np.full(n, np.inf)
        self.next_node = np.full(n, -1, dtype=np.int64)
        if self.goal_safe:
            self.costs[0] = 0.
            queue = [(0., 0)]
            while queue:
                cost, node = heapq.heappop(queue)
                if cost != self.costs[node]:
                    continue
                for neighbor in np.flatnonzero(np.isfinite(self.edges[node])):
                    proposed = cost + self.edges[node, neighbor]
                    if proposed < self.costs[neighbor]:
                        self.costs[neighbor] = proposed
                        self.next_node[neighbor] = node
                        heapq.heappush(queue, (proposed, int(neighbor)))
        for array in (self.nodes, self.edges, self.costs, self.next_node):
            array.flags.writeable = False

    def _route(self, position):
        visible = _segments_clear(np.broadcast_to(position, self.nodes.shape), self.nodes,
                                  self.scene, self.clearance)
        costs = np.linalg.norm(self.nodes-position, axis=1) + self.costs
        costs[~visible] = np.inf
        node = int(np.argmin(costs))
        if not np.isfinite(costs[node]):
            return None
        route = [position.copy()]
        while True:
            if np.linalg.norm(self.nodes[node]-route[-1]) > 1e-9:
                route.append(self.nodes[node].copy())
            if node == 0:
                break
            node = int(self.next_node[node])
        return route

    def waypoints(self, position3):
        """Return finite FP32 [3,3] offsets and teacher-only validity diagnostics."""
        position = np.asarray(position3, dtype=np.float64)
        if position.shape != (3,):
            raise ValueError('position must have shape [3]')
        altitude = float(np.clip(1.-position[2], -.5, .5)) if np.isfinite(position[2]) else 0.
        fallback = np.tile([0., 0., altitude], (3, 1)).astype(np.float32)
        status = {'valid': False, 'reason': 'unsafe_origin',
                  'teacher_contract': TEACHER_CONTRACT, 'clearance_m': self.clearance,
                  'corner_pad_m': CORNER_PAD_M,
                  'routecost_m': None, 'route_vertices': 0}
        if not np.isfinite(position).all() or not segment_clear(position[:2], position[:2], self.scene, self.clearance):
            return fallback, status
        route = self._route(position[:2])
        if route is None:
            status['reason'] = 'no_safe_route'
            return fallback, status
        status.update(routecost_m=float(sum(np.linalg.norm(b-a) for a, b in zip(route, route[1:]))),
                      route_vertices=len(route))
        if len(route) == 1:
            status.update(valid=True, reason='at_goal')
            return fallback, status
        result, segment, distance_done = [], 1, 0.
        cursor = route[0].copy()
        # Preserve every corner in the output polyline instead of cutting across
        # it when a nominal lookahead lies beyond the next corner.
        for desired in LOOKAHEAD_M:
            delta = route[segment]-cursor
            length = float(np.linalg.norm(delta))
            advance = min(max(0., desired-distance_done), length)
            target = cursor + delta*(advance/max(length, 1e-9))
            result.append(np.clip(np.r_[target-position[:2], altitude], -WAYPOINT_LIMITS, WAYPOINT_LIMITS))
            cursor, distance_done = target, distance_done+advance
            if advance >= length-1e-8 and segment < len(route)-1:
                segment += 1
        labels = np.asarray(result, dtype=np.float32)
        previous = position[:2]
        for offset in labels:
            target = position[:2] + offset[:2]
            if not segment_clear(previous, target, self.scene, self.clearance):
                status['reason'] = 'unsafe_label_segment'
                return fallback, status
            previous = target
        status.update(valid=True, reason='canonical_route')
        return labels, status


def evaluate_teacher_takeover(env, *, teacher=None, tracker=None, max_steps=None):
    """Physical quality gate from an already restored, ready simulator state.

    Callers own resetting/restoring the pose and incoming velocity. This helper
    neither teleports nor repairs it, and never claims static routes imply safe
    dynamics. It stops immediately on an invalid expert label.
    """
    from .planner_sim import WaypointTracker
    teacher = RecoveryTeacher(env.scene) if teacher is None else teacher
    if teacher.scene != env.scene:
        raise ValueError('teacher scene differs from simulator scene')
    tracker = WaypointTracker() if tracker is None else tracker
    limit = env.max_steps-env.steps if max_steps is None else max_steps
    if not isinstance(limit, int) or limit < 1:
        raise ValueError('max_steps must be a positive integer')
    obs = env._observation()
    costs, inference_count, info = [], 0, {}
    terminated = truncated = False
    reason = 'quality_gate_step_limit'
    for _ in range(limit):
        if obs['planner_due'] or inference_count == 0:
            labels, status = teacher.waypoints(env.raw[:3])
            inference_count += 1
            if not status['valid']:
                reason = status['reason']
                break
            costs.append(status['routecost_m'])
            tracker.set_plan(labels, obs['state'])
        obs, _, terminated, truncated, info = env.step(tracker.action(obs['state']))
        if terminated or truncated:
            reason = 'terminal' if terminated else 'episode_time_limit'
            break
    return {'teacher_contract': TEACHER_CONTRACT, 'success': bool(info.get('success', False)),
            'collision': bool(info.get('collision', False)),
            'out_of_bounds': bool(info.get('out_of_bounds', False)),
            'complete': bool(terminated or truncated), 'stop_reason': reason,
            'planner_inferences': inference_count,
            'initial_routecost_m': costs[0] if costs else None,
            'last_routecost_m': costs[-1] if costs else None, 'outcome': info}
