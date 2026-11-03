"""Versioned, seeded outdoor geometry and appearance suites.

``outdoor-v1`` continues to use the original three generators unchanged. The
new suite varies physical layout, dimensions, starts/goals, obstacle order, and
appearance; all obstacles have matching collision and visual geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
import random

from .scenes import Obstacle, Scene, generate_scene, segment_clear

LEGACY_SUITE = 'outdoor-v1'
DIVERSE_SUITE = 'diverse20-v1'
SUITES = (LEGACY_SUITE, DIVERSE_SUITE)
CORRECTIVE_PERTURBATION = 'corrective-geometry-v1'


def scene_perturbation_settings(name):
    """Training-only geometry recipe; the default suite remains byte-for-byte stable.

    This identifier belongs in collection provenance and scene identity, not in
    the unchanged image/state/waypoint tensor contract. It is never a student input.
    """
    if name is None:
        return None
    if name != CORRECTIVE_PERTURBATION:
        raise ValueError(f'Unknown scene perturbation {name!r}')
    return {'version': name, 'row_x_jitter_m': .45, 'row_center_jitter_m': .55,
            'gap_scale_range': [.82, 1.16], 'obstacle_scale_range': [.85, 1.18],
            'diagonal_slope_range': [-.24, .24], 'endpoint_y_range_m': [-2.5, 2.5],
            'endpoint_clearance_m': .75, 'endpoint_recovery_grid_m': .05}


def _clear_corrective_endpoints(scene, recipe):
    """Resolve endpoint/long-obstacle overlap without dropping a seeded scene.

    Keep the sampled x and nearest feasible y, with enough XY margin for the
    supported .3m spawn jitter and the .4m route clearance. Check the planner's
    rounded .25m grid connector too. This recipe applies only to new perturbations.
    """
    low, high = recipe['endpoint_y_range_m']
    resolution = recipe['endpoint_recovery_grid_m']
    ys = [low+i*resolution for i in range(round((high-low)/resolution)+1)]

    def resolve(endpoint):
        for y in sorted([endpoint[1], *ys], key=lambda value: (abs(value-endpoint[1]), value)):
            point = (endpoint[0], y)
            grid = (scene.bounds[0]+round((point[0]-scene.bounds[0])/.25)*.25,
                    scene.bounds[2]+round((point[1]-scene.bounds[2])/.25)*.25)
            if (segment_clear(point, point, scene, recipe['endpoint_clearance_m'])
                    and segment_clear(point, grid, scene, .4)):
                return point
        raise ValueError('No clearance-safe corrective endpoint in the configured range')

    return resolve(scene.start), resolve(scene.goal)


@dataclass(frozen=True)
class Variant:
    name: str
    layout: str
    rows: int
    gap: float
    swing: float
    size: float
    description: str


VARIANTS = (
    Variant('orchard_rows', 'trees', 4, 2.8, 1.5, .32, 'Four staggered orchard rows with tree canopies.'),
    Variant('staggered_poles', 'poles', 5, 2.7, 1.2, .24, 'Five offset rows of narrow cylindrical poles.'),
    Variant('crate_yard', 'islands', 4, 0., 1.2, .8, 'Four alternating rectangular crate islands.'),
    Variant('alternating_gates', 'gates', 4, 3.0, 1.8, .22, 'Four full-width walls with alternating side openings.'),
    Variant('wide_slalom', 'gates', 5, 3.2, 2.0, .18, 'Five thin gate rows with wider alternating openings.'),
    Variant('offset_corridor', 'corridor', 3, 4.4, 1.1, 1.5, 'Three pairs of long walls form offset corridor sections.'),
    Variant('central_islands', 'islands', 3, 0., .4, 1.1, 'Three broad central blocks with flanking pole pairs.'),
    Variant('paired_boulders', 'pairs', 4, 2.8, .9, .65, 'Four pairs of wide cylindrical obstacles with offset channels.'),
    Variant('cross_streets', 'crosses', 3, 3.4, 1.3, .25, 'Alternating transverse walls and longitudinal street dividers.'),
    Variant('warehouse_aisles', 'aisles', 3, 3.0, .65, 1.6, 'Long shelving islands separated by three offset aisle gaps.'),
    Variant('sparse_forest', 'trees', 3, 3.6, 1.8, .27, 'Three sparse forest bands with broad diagonal passages.'),
    Variant('dense_forest', 'trees', 5, 2.6, 1.4, .39, 'Five denser tree bands with narrow staggered clearings.'),
    Variant('diagonal_posts', 'diagonal', 5, 2.7, 1.7, .3, 'Slanted pole fences leave alternating gaps.'),
    Variant('double_chicane', 'chicane', 4, 3.0, 1.6, .45, 'Offset pairs of short transverse barriers form chicanes.'),
    Variant('mixed_columns', 'mixed', 4, 2.8, 1.0, .4, 'Mixed box, tree and pole rows with unequal cross sections.'),
    Variant('crate_maze', 'maze', 4, 3.4, 1.45, .65, 'Staggered crate clusters surrounding a winding central lane.'),
    Variant('funnel_gates', 'funnel', 4, 3.0, .7, .28, 'Successively narrowing asymmetric gate openings.'),
    Variant('side_switch', 'gates', 3, 2.8, 2.3, .38, 'Three thick walls require larger left-right side switches.'),
    Variant('stepped_walls', 'steps', 4, 3.3, 1.4, .35, 'Stepped wall ends alternate with cylindrical end markers.'),
    Variant('mixed_orchard', 'mixed', 5, 3.2, 1.75, .32, 'Five irregular mixed-obstacle bands with wider orchard clearings.'),
)
DIVERSE_FAMILIES = tuple(variant.name for variant in VARIANTS)
_BY_NAME = {variant.name: variant for variant in VARIANTS}


def scene_families(suite=LEGACY_SUITE):
    if suite == LEGACY_SUITE:
        return ('grove', 'yard', 'slalom')
    if suite == DIVERSE_SUITE:
        return DIVERSE_FAMILIES
    raise ValueError(f'Unknown scene suite {suite!r}; choose from {SUITES}')


def scene_family(suite, environment, seed):
    families = scene_families(suite)
    if environment == 'mixed':
        return families[int(seed) % len(families)]
    if environment not in families:
        raise ValueError(f'Unknown environment {environment!r} in suite {suite!r}')
    return environment


def generate_suite_scene(seed, family, suite=DIVERSE_SUITE, perturbation=None):
    recipe = scene_perturbation_settings(perturbation)
    if suite == LEGACY_SUITE:
        if recipe is not None:
            raise ValueError('Scene perturbation requires diverse20-v1')
        return generate_scene(seed, family)
    family = scene_family(suite, family, seed)
    variant = _BY_NAME[family]
    rng = random.Random(int(seed)*1009 + DIVERSE_FAMILIES.index(family)*9176)
    obstacles = []
    sign = rng.choice((-1., 1.))
    # All scenes keep a generous start/end region, while their seeded endpoints
    # differ from the old fixed (1,0)->(19,0) task.
    start = (rng.uniform(.9, 1.2), rng.uniform(-1.4, 1.4))
    goal = (rng.uniform(18.8, 19.1), rng.uniform(-1.4, 1.4))
    if recipe is not None:
        start = (start[0], rng.uniform(*recipe['endpoint_y_range_m']))
        goal = (goal[0], rng.uniform(*recipe['endpoint_y_range_m']))
    diagonal_slope = .12 if recipe is None else rng.uniform(*recipe['diagonal_slope_range'])

    def add(kind, x, y, half_x, half_y=None, height=None):
        obstacles.append(Obstacle(kind, float(x), float(y), float(half_x),
            float(half_x if half_y is None else half_y),
            float(rng.uniform(2.3, 3.6) if height is None else height)))

    def wall_gap(x, center, gap, half_x):
        for low, high in ((-7., center-gap/2), (center+gap/2, 7.)):
            if high-low > .05:
                add('box', x, (low+high)/2, half_x, (high-low)/2)

    row_jitter = .16 if recipe is None else recipe['row_x_jitter_m']
    center_jitter = .18 if recipe is None else recipe['row_center_jitter_m']
    xs = [3.7 + i*(12.6/max(1, variant.rows-1)) + rng.uniform(-row_jitter, row_jitter)
          for i in range(variant.rows)]
    for index, x in enumerate(xs):
        center = sign*(-1.)**index*variant.swing + rng.uniform(-center_jitter, center_jitter)
        size = variant.size*rng.uniform(*([.87, 1.13] if recipe is None else recipe['obstacle_scale_range']))
        gap_scale = 1. if recipe is None else rng.uniform(*recipe['gap_scale_range'])
        gap_width = variant.gap*gap_scale
        layout = variant.layout
        if layout in ('trees', 'poles', 'mixed', 'diagonal'):
            ys = (-5.6, -4.2, -2.8, -1.4, 0., 1.4, 2.8, 4.2, 5.6)
            for column, y in enumerate(ys):
                y += rng.uniform(-.12, .12)
                if abs(y-center) < gap_width/2+size:
                    continue
                kind = 'tree' if layout == 'trees' else 'pole'
                if layout == 'mixed':
                    kind = rng.choice(('box', 'pole', 'tree'))
                ox = x + (diagonal_slope*y if layout == 'diagonal' else rng.uniform(-.13, .13))
                add(kind, ox, y, size, size*(1.3 if kind == 'box' else 1.))
        elif layout in ('gates', 'funnel'):
            gap = gap_width + (1.2*(1-index/(variant.rows-1)) if layout == 'funnel' else 0.)
            wall_gap(x, center, gap, size)
        elif layout == 'islands':
            add('box', x, center, size, 1.25 if variant.rows == 4 else 1.75)
            if variant.rows == 3:
                for side in (-1., 1.):
                    add('pole', x+.6, side*5., .25)
        elif layout == 'pairs':
            for side in (-1., 1.):
                add('pole', x+side*.25, center+side*(gap_width/2+size), size)
        elif layout == 'corridor':
            for side in (-1., 1.):
                add('box', x, center+side*(gap_width/2+.25), size, .25)
        elif layout == 'crosses':
            add('box', x, center, .25, 1.5)
            add('box', x+1.1, -sign*(-1.)**index*4.7, 1.2, .3)
        elif layout == 'aisles':
            for side in (-1., 1.):
                add('box', x, center+side*(gap_width/2+1.), size, 1.)
        elif layout == 'chicane':
            add('box', x-.45, center+2.35, size, 1.5)
            add('box', x+.45, center-2.35, size, 1.5)
        elif layout == 'maze':
            for side in (-1., 1.):
                add('box', x+side*.5, center+side*(gap_width/2+1.), size, 1.)
                add('box', x-side*.45, center+side*4.9, size*.7, .65)
        elif layout == 'steps':
            wall_gap(x, center, gap_width, size)
            side = sign*(-1.)**index
            add('pole', x+.65, center+side*(gap_width/2+.2), .24)
        else:
            raise AssertionError(layout)
    candidate = Scene(int(seed), (0., 20., -7., 7.), start, goal, tuple(obstacles), family)
    if recipe is not None:
        start, goal = _clear_corrective_endpoints(candidate, recipe)
        candidate = Scene(int(seed), candidate.bounds, start, goal, tuple(obstacles), family)
    if segment_clear(start, goal, candidate, .4):
        # An open central channel can accidentally make a randomized layout a
        # pure go-to-goal task. Add one small entry-column detour in the generous
        # region before the first band, so every flight encounters an obstacle.
        x = (start[0]+xs[0])/2
        if recipe is not None:
            x = max(x, start[0]+.32+recipe['endpoint_clearance_m']+.02)
        fraction = (x-start[0])/(goal[0]-start[0])
        add('pole', x, start[1]+fraction*(goal[1]-start[1]), .32)
    # Insertion order varies independently from the route. No object identities
    # or layout parameters appear in the student observation.
    rng.shuffle(obstacles)
    return Scene(int(seed), (0., 20., -7., 7.), start, goal, tuple(obstacles), family)


def scene_appearance(seed, family):
    """Independent appearance randomization; never changes collision geometry."""
    rng = random.Random(int(seed)*811 + DIVERSE_FAMILIES.index(family)*2971 + 23)
    palettes = (
        ((.16, .28, .13), (.58, .31, .13)),
        ((.45, .37, .24), (.24, .47, .62)),
        ((.22, .30, .34), (.68, .35, .22)),
        ((.40, .43, .39), (.52, .38, .67)),
        ((.20, .32, .26), (.71, .62, .24)),
    )
    floor, base = rng.choice(palettes)
    def vary(color, amount=.14):
        return [max(.07, min(.9, channel+rng.uniform(-amount, amount))) for channel in color]+[1.]
    return {'ground_rgba': vary(floor, .05), 'base_rgba': vary(base),
            'tree_rgba': vary((.15, .34, .13)), 'goal_rgba': [.12, .85, .2, 1.],
            'obstacle_rgba': [vary(base, .22) for _ in range(160)]}
