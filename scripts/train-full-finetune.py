#!/usr/bin/env python3
"""Run the separate simulator-only raw-RGB full-finetuning trainer."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_nav.full_finetune_training import main

if __name__ == "__main__":
    raise SystemExit(main())
