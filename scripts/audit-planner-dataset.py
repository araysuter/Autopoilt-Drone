#!/usr/bin/env python3
"""Create versioned immutable target-mask overlays on the dataset-owning host."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drone_nav.dataset_audit import audit_sources


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('original-train', 'original-validation', 'corrective-train', 'corrective-validation'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    sources = {name: getattr(args, name) for name in
               ('original_train', 'original_validation', 'corrective_train', 'corrective_validation')}
    audit_sources(sources, args.output)


if __name__ == '__main__':
    main()
