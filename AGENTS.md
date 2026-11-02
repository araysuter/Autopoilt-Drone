# Project instructions

- Use the GitHub plugin for commits, pushes, and pull requests; do not use the GitHub CLI for those actions.
- Training targets the Mac Studio with PyTorch MPS. Do not silently move training to Ubuntu/CUDA or CPU.
- This is a simulator-only navigation project. Distinguish expert previews, learned-policy replays, and real flight.
- Preserve existing model/data contracts and old checkpoints. Use a new contract/run identifier for incompatible changes.
- Keep credentials, datasets, checkpoints, videos, runtime state, and virtual environments out of Git.
- Save active work locally and verify mounted NAS storage before checkpoint mirroring. Never create a local directory that impersonates a missing NAS mount.
- The Studio dashboard is read-only and binds only to loopback or the Studio Tailscale address. Do not expose it publicly.
