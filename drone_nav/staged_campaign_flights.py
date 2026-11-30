"""Score the scheduled checkpoints up to an explicitly shortened training stage."""
import argparse
from unittest.mock import patch

from . import real_slam_async_flights as flights


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--stop-after-epoch', type=int, required=True)
    stage, remaining = parser.parse_known_args(argv)
    registered_queue = flights.run_queue

    def score_stage(args):
        if not 5 <= stage.stop_after_epoch <= args.through_epoch:
            raise ValueError('Invalid evaluation stage endpoint')
        args.through_epoch = stage.stop_after_epoch
        return registered_queue(args)

    with patch.object(flights, 'run_queue', score_stage):
        flights.main(remaining)


if __name__ == '__main__':
    main()
