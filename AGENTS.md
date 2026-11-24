# Project instructions

- Use the GitHub plugin for commits, pushes, and pull requests; do not use the GitHub CLI for those actions.
- Training targets the Mac Studio with PyTorch MPS. Do not silently move training to Ubuntu/CUDA or CPU.
- This is a simulator-only navigation project. Distinguish expert previews, learned-policy replays, and real flight.
- Preserve existing model/data contracts and old checkpoints. Use a new contract/run identifier for incompatible changes.
- Keep credentials, datasets, checkpoints, videos, runtime state, and virtual environments out of Git.
- Save active work locally and verify mounted NAS storage before checkpoint mirroring. Never create a local directory that impersonates a missing NAS mount.
- The Studio dashboard is read-only and binds only to loopback or the Studio Tailscale address. Do not expose it publicly.
- For every Hugging Face model update, include the exact checkpoint's route plot in the model card: all twenty baseline development scenes, solid learned paths, and dashed/faded privileged teacher reference paths with truthful outcomes. Follow `docs/PRIVATE_MODEL_PUBLICATION.md` and use `scripts/publish-private-model.py` to verify matching evidence and private status before and after publication. Keep development teacher references out of training data.

## Simulator results PDFs

- Follow the November 24 four-run flight comparison report style. Generate a landscape, vector PDF with Python and ReportLab. Use a concise finding as each page title, legible type, a consistent legend, and page numbers. Render every page with Poppler and check the layout and extracted text before delivery.
- Start with checkpoint scores and physical outcomes. Give the numerator, denominator, evaluation split, launch scenario, epoch, and snapshot cutoff. Count repeated layouts explicitly. Use the completed evaluation linked to each checkpoint's selection receipt, including any successful retry. Report partial evaluations separately.
- Show matched routes side by side at the same scale in metres. Draw the recorded learned trajectory as a solid blue line, the approved path or recorded teacher as a labeled dashed line, obstacles in gray, the launch as a dot, the goal as a green ring, and the terminal position as an outcome-colored cross. Include the final sample when downsampling and print the outcome and duration in each panel.
- For failure comparisons, include all twenty full-course development layouts, a near-goal example with any zoom labeled, and exact training-route probes when available. Distinguish development, training and reserved test flights. Explain score weights and checkpoint selection when they lead to different conclusions. Put the PDF with the user's report artifacts and keep raw trajectories, checkpoints and runtime data out of Git.
