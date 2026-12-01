"""Simulator reward for the second 50-cycle comparison."""
from dataclasses import dataclass
from math import exp, isfinite


@dataclass
class RouteReward:
    furthest_m: float

    def step(self, progress_m, path_error_m, clearance_m, dt, max_speed, outcome, aligned_speed):
        if not all(map(isfinite, (progress_m, path_error_m, clearance_m, dt, max_speed, aligned_speed))):
            raise ValueError("Non-finite simulator reward input")
        advance = min(max(0., progress_m - self.furthest_m), dt * max_speed)
        self.furthest_m = max(self.furthest_m, progress_m)
        danger = min(1., max(0., 1. - clearance_m / .25))
        excess = max(0., path_error_m - 1.5)
        quality = (.95 + .05 * exp(-path_error_m**2)) * exp(-excess**2)
        # Gate positive directional credit on fresh progress to avoid farming loops.
        alignment = max(-1., min(1., aligned_speed / max_speed))
        motion = advance * quality * (.70 + .30 * max(0., alignment))
        wrong_way = .30 * max(0., -alignment)
        stray = min(1., excess / 1.5)
        terminal = {None: 0., 'success': 10., 'collision': -10., 'exit': -5., 'timeout': 0.}
        return motion * (1. - danger) - dt * (danger + stray + wrong_way) + terminal[outcome]
