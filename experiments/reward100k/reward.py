"""Simulator-only reward. All distances use metres, clearance is from the hull."""
from dataclasses import dataclass
from math import exp, isfinite


@dataclass
class RouteReward:
    # Initialize to the ordered route coordinate at reset, including mid-route starts.
    furthest_m: float

    def step(self, progress_m, path_error_m, clearance_m, dt, max_speed, outcome=None):
        """Caller projects onto the current contiguous segment of the approved route."""
        if not all(map(isfinite, (progress_m, path_error_m, clearance_m, dt, max_speed, self.furthest_m))):
            raise ValueError("Invalid simulator measurement")
        if dt <= 0 or max_speed <= 0 or path_error_m < 0:
            raise ValueError("Invalid simulator units")
        advance = min(max(0., progress_m - self.furthest_m), dt * max_speed)
        self.furthest_m = max(self.furthest_m, progress_m)
        danger = max(0., min(1., (0.10 - clearance_m) / 0.10))
        # A clear alternative near the teacher can earn almost full credit.
        quality = 0.95 + 0.05 * exp(-path_error_m ** 2)
        quality *= exp(-max(0., path_error_m - 2.) ** 2)
        terminal = {None: 0., "success": 10., "collision": -10., "exit": -5., "timeout": 0.}
        return advance * quality * (1. - danger) - dt * danger + terminal[outcome]
