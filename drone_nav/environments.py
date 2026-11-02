"""Simulator selection without adding scene metadata to student observations."""
from contextlib import ExitStack, contextmanager

from .sim import VisualDroneEnv
from .scenes import SCENE_VERSION

OUTDOOR_FAMILIES = ('grove', 'yard', 'slalom')
ENVIRONMENTS = ('wall', *OUTDOOR_FAMILIES, 'mixed')


def environment_family(environment: str, seed: int) -> str:
    if environment not in ENVIRONMENTS:
        raise ValueError(f'Unknown environment {environment!r}; choose from {ENVIRONMENTS}')
    return OUTDOOR_FAMILIES[seed % len(OUTDOOR_FAMILIES)] if environment == 'mixed' else environment


def make_environment(environment: str, seed: int, **kwargs):
    family = environment_family(environment, seed)
    if family == 'wall':
        return VisualDroneEnv(**kwargs)
    from .outdoor_env import OutdoorDroneEnv
    return OutdoorDroneEnv(family=family, **kwargs)


@contextmanager
def environment_pool(environment: str, **kwargs):
    """Reuse one physics client per selected family and close every client on exit."""
    environment_family(environment, 0)
    with ExitStack() as stack:
        environments = {}

        def for_seed(seed):
            family = environment_family(environment, seed)
            if family not in environments:
                environments[family] = stack.enter_context(make_environment(environment, seed, **kwargs))
            return environments[family]

        yield for_seed


def scene_version(environment: str) -> str:
    environment_family(environment, 0)
    return 'wall-attached-v2-stateless-teacher' if environment == 'wall' else SCENE_VERSION
