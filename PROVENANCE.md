# Code provenance

In this release, experiment code and reference data are under `experiments/`, and PDE data generators are under `data_generation/`. The paths below refer to the original source archive.

The model, RK4, rollout-loss and ordered Jacobian decomposition modules are copied from the final revision's `revision/src`. The portable protocol module combines normalization, matched start sampling, clipping, calibration, target losses and rollout functions from `revision/scripts/run_burgers_boundary85.py` with the rank-independent physical loss and decoder denormalization from `revision/src/joint_objectives_2d.py` and `revision/src/joint_objectives_1d.py`. Profiles were read from the archived Burgers active protocol and the ten-seed Gray–Scott and Allen–Cahn protocols. The two 2D data generators are copied from `examples_2d`. The Allen–Cahn generator carries over the reference solver from the Allen–Cahn pilot.

The archived batches contain additional checkpoint and precision evidence. This source release uses an independent training and evaluation entry point and does not bundle those archived artifacts.
