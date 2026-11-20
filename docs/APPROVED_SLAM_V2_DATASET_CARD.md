---
license: other
language:
- en
---
# Approved simulator routes with goal hold: v2

This private simulator dataset contains 203 training, 140 validation, and 20 development routes from the approved catalog. Its `catalog-stella-goalhold-velocity-v2` contract records the physically simulated goal-hold segment and its QA measurements. A completed hold requires 20 consecutive controls within 0.22 m of the goal at less than 0.08 m/s horizontal speed. At 20 Hz this is one second. The dataset has its own version and contract. Redistribution requires permission.

Policy observations include RGB images, map rasters, mission and inertial features, and velocity/yaw-rate action labels. Stella VSLAM processes the recorded camera exposures in order. Maps represent sparse visual estimates. Per-frame tracking state and privileged simulator QA are retained for analysis. The manifest records the exact goal-hold criteria, route catalog, simulator source hashes, and Stella runtime provenance. The backup manifest identifies each file by SHA-256.

The results describe simulated flights.
