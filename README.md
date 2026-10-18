# Go2 Kick Progress Report

The full progress report is available in [Report.md](Report.md).

## Most useful evidence

- [Physical kick-motion evidence](Report.md#83-experimental-evidence-why-the-original-motion-reward-was-misleading)
- [Actual world-frame foot-displacement comparison](assets/plots/actual_world_frame_foot_displacement.png)
- [Corrected training curves](assets/plots/corrected_world_anchored_training_curves.png)
- [Automatic Isaac Lab playback](assets/videos/world_anchored_motion_prior.mp4)
- [Reproducibility tools](tools/reporting/)

## Shared Stage C checkpoint

[Stage C iteration 300 and its frozen low policy](shared_checkpoints/stage_c_300/)
are published on this independent sharing branch under an explicit owner
exception. The pair is a single-agent no-Kick baseline, with 3244/3392 strict
goals in the documented 400-high-step evaluation; it is not Franklin's
direct-joint model or a qualified 1v1 policy. The download notes include hashes,
controller requirements and known limitations.

Other checkpoints and raw simulation outputs are not stored in this report repository.
