"""Training-only simulator score. Distances are in metres and time is in seconds."""
from math import isfinite


CONTRACT = "ordered-route-travel-bounded-potential-clearance-v3.1"
DEFAULT_GAMMA = .9995  # At 20 Hz, a reward about 69 seconds away retains half its value.
DEFAULT_FAILURE_COST = 10.
SUCCESS = 10.
OBSTACLE_BUFFER_M = .25
BOUNDARY_BUFFER_M = .50
TIME_COST_PER_SECOND = .02
PROXIMITY_COST_PER_SECOND = .05
# A rounded corner can cover more route arc than its displacement chord.
MAX_ARC_PER_TRAVEL = 1.25


def _unit(value):
    return min(1., max(0., value))


class RouteReward:
    """Keep one instance per episode, including across rollout boundaries.

    The caller supplies an ordered, local route projection. The potential terms
    influence stepwise credit; they telescope in the discounted episode return.
    Real safety costs and terminal outcomes determine the underlying objective.
    """
    def __init__(self, *, route_length_m, progress_m, path_error_m, clearance_m, boundary_m,
                 gamma=DEFAULT_GAMMA, exit_penalty=DEFAULT_FAILURE_COST,
                 collision_penalty=DEFAULT_FAILURE_COST):
        if not isfinite(route_length_m) or route_length_m <= 0.:
            raise ValueError("Route length must be positive and finite")
        if not 0. < gamma < 1.:
            raise ValueError("Gamma must be between zero and one")
        if not all(isfinite(cost) and cost > 0. for cost in (exit_penalty, collision_penalty)):
            raise ValueError("Terminal costs must be positive and finite")
        self.route_length_m = route_length_m
        self.gamma = gamma
        self.exit_penalty = exit_penalty
        self.collision_penalty = collision_penalty
        self.furthest_m = progress_m
        self._previous, _ = self._potential(progress_m, path_error_m, clearance_m, boundary_m)
        self.projected_m = max(0., min(route_length_m, progress_m))
        self.offset_m = path_error_m
        self._closed = False

    def _potential(self, progress_m, path_error_m, clearance_m, boundary_m):
        if not all(map(isfinite, (progress_m, path_error_m, clearance_m, boundary_m))) or path_error_m < 0.:
            raise ValueError("Invalid projected route or clearance measurement")
        obstacle_safety = _unit(clearance_m / OBSTACLE_BUFFER_M)
        edge_safety = _unit(boundary_m / BOUNDARY_BUFFER_M)
        # A 1.5 m neutral corridor allows safe offsets; re-entry from farther
        # away earns back credit instead of accumulating a fee each tick.
        near_route = 1. - _unit((path_error_m - 1.5) / 1.5)
        return (
            5. * _unit(progress_m / self.route_length_m),
            1.5 * near_route,
            .5 * obstacle_safety,
            .5 * edge_safety,
        ), 1. - min(obstacle_safety, edge_safety)

    def step(self, *, progress_m, path_error_m, clearance_m, boundary_m, dt, travel_m, outcome=None):
        """Return additive terms. Timeout bootstraps from the final observation."""
        if self._closed:
            raise RuntimeError("Construct a fresh reward after an episode ends")
        if not isfinite(dt) or dt <= 0.:
            raise ValueError("Control interval must be positive and finite")
        if not all(map(isfinite, (travel_m, progress_m, path_error_m))) or min(travel_m, path_error_m) < 0.:
            raise ValueError("Physical XY travel and path offset must be finite and nonnegative")
        if outcome not in (None, "timeout", "success", "collision", "exit"):
            raise ValueError(f"Unknown simulator outcome {outcome!r}")
        # On the bisector of two route segments, a centimetre of movement can
        # switch the projection by metres. Track a feasible route coordinate
        # in the reward state on both advancement and retreat. Rejoining can
        # catch up gradually during actual travel. Hover cannot catch up.
        arc_budget = MAX_ARC_PER_TRAVEL * travel_m
        target_m = max(0., min(self.route_length_m, progress_m))
        next_arc = min(self.projected_m + arc_budget, max(self.projected_m - arc_budget, target_m))
        next_offset = min(self.offset_m + travel_m, max(self.offset_m - travel_m, path_error_m))
        next_potential, danger = self._potential(next_arc, next_offset, clearance_m, boundary_m)
        terminal = {"success": SUCCESS, "exit": -self.exit_penalty, "collision": -self.collision_penalty}
        if outcome in terminal:
            next_potential = (0., 0., 0., 0.)
        terms = {k: self.gamma * future - past for k, future, past in zip(
            ("progress", "corridor", "clearance", "boundary"),
            next_potential, self._previous,
        )}
        terms["time"] = -dt * TIME_COST_PER_SECOND
        terms["proximity"] = -dt * PROXIMITY_COST_PER_SECOND * danger
        terms["terminal"] = terminal.get(outcome, 0.)
        self._previous = next_potential
        self.projected_m, self.offset_m = next_arc, next_offset
        self.furthest_m = max(self.furthest_m, progress_m)
        self._closed = outcome is not None
        return terms
