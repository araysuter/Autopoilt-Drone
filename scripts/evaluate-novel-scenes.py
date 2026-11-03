#!/usr/bin/env python3
"""Prepare/smoke a separate scene protocol, or evaluate a frozen policy on Studio."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_nav.novel_scene_evaluate import main

if __name__ == '__main__':
    main()
