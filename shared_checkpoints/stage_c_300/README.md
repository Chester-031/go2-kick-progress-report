# Stage C single agent soccer checkpoint

This is Chester's tested no-Kick, single-agent scoring model at iteration 300,
shared as a baseline for Franklin. Both original checkpoint files are included
unchanged. The repository owner explicitly authorized this one-off binary
publication on a separate branch; it does not change the general policy against
committing training artifacts.

## Files and identity

| File | Purpose | Bytes | SHA256 |
| --- | --- | ---: | --- |
| [high_policy.pt](high_policy.pt) | Trained recurrent soccer policy, iteration 300 | 10,028,169 | `26c26fa53a5e4fd2f2c62316efaeac4e3bcee62fc117ee79aaccab1d87e7ac35` |
| [frozen_low_policy.pt](frozen_low_policy.pt) | Required frozen locomotion policy | 4,584,447 | `f46d3b760c43664350aac8099ae5bbd32bc1207f97c8814f5d21c9b531c3d96c` |

The high checkpoint comes from completed job 19438774, A0011 R5. Its payload
contains `model_state_dict`, `optimizer_state_dict`, `iter=300` and `infos`.
The high Adam state is at step 6000. These are not the later ADR380 weights or
the partially completed fixed-opponent run's checkpoint380.

## Controller and observation contract

- High policy: 70 observations, one GRU layer with hidden size 256, ELU MLP
  `[256, 256, 128]`, and 3 continuous latent actions at 10 Hz.
- High actions become body velocity commands `(vx, vy, wz)` through the trained
  command mapping, qualified hull projection and coupled rate limits. Raw high
  actions are not joint targets and must not be applied directly to the robot.
- Frozen low actor: 48 observations, ELU MLP `[512, 256, 128]`, and 12 outputs at
  50 Hz. One high command is held for five low-policy ticks.
- Low outputs become joint-position targets around the default pose with scale
  0.25 rad. There is no learned Kick action or Kick router.
- The high observation is the original 48-D low-policy input plus 22 task
  features. Preserve feature order, units, normalization, command feedback and
  the repaired final two ball-centred, goal-aligned robot-position features.
- Reset each role's recurrent state on episode termination; two robots sharing
  weights must still have separate recurrent states.

Franklin's [PR 1](https://github.com/Chester-031/go2-kick-progress-report/pull/1)
provides a different model: a feed-forward 70-to-12 direct-joint policy. These
weights cannot be loaded into its `position` or `velocity` actor. Its
`hierarchical` architecture accepts the high tensor shapes, but that alone
does not establish identical runtime behaviour. In particular, its new ADR,
shaping and fall rules are not the original Stage C experiment.

## Measured scoring performance

The following counts come from the same frozen iteration-300 model in a
read-only single-agent evaluation, not from the presence of a checkpoint or
from training rewards. The 400-step horizon is 40 seconds at the high policy's
10 Hz decision rate. Training used a 200-high-step horizon.

| Evaluation subset | Strict goals | Rate |
| --- | ---: | ---: |
| Entire fixed panel at 400 high steps | 3244 / 3392 | 95.64% |
| Balanced three-axis grid at 400 high steps | 2236 / 2304 | 97.05% |
| 6 m ball-to-goal boundary of that grid | 745 / 768 | 97.01% |
| Joint extreme: 180 degrees, 2.4 m robot-to-ball, 6 m ball-to-goal | 54 / 64 | 84.38% |
| Separate recovery case: facing goal with ball behind | 4 / 64 | 6.25% |

The balanced grid covers four facing errors (0, 45, 90, 180 degrees), three
robot-to-ball distances (0.8, 1.6, 2.4 m), three ball-to-goal distances (2, 4,
6 m), and both goal sides, with 32 repetitions per combination. The entire
panel additionally includes reference and named hard cases, so the two totals
are not interchangeable. Unsafe outcomes were 16/3392; own goals were 0/3392.

At 200 high steps, the entire panel scored 1230/3392 (36.26%). Do not compare
the 400-step rate with a 200-step evaluation, or with Franklin's training-time
92% under a different task distribution and fall rule. These results qualify
a single-agent offensive baseline, not robust 1v1 play or real-robot safety.

## Loading and verification

Verify both downloads before loading them:

```bash
sha256sum -c SHA256SUMS
```

Use PyTorch's `torch.load(path, map_location="cpu", weights_only=True)` and
strict state-dict loading into the architecture above. In a local CPU check,
both high weights and Adam state loaded strictly into the recurrent RSL-RL
architecture, and the frozen low actor loaded with the expected layer sizes.
Finite inference returned shapes `[4,3]` and `[4,12]`, respectively. This
check does not run Isaac or qualify new physics.

The existing public [training core](../../01_no_kick_goal_training/github_release/robot_soccer_training_core_v1/)
contains compatible architecture and loading helpers, but its default reset
mixture and 200-step evaluation are an earlier experiment. The
[Stage C strategy notes](../../01_no_kick_goal_training/github_release/robot_soccer_stage_c_training_2026-10-11/)
describe Stage C but are deliberately not a runnable production trainer.
Neither default entry point reproduces the 3392-case, 400-step panel above.
No new training or Cluster submission is part of this checkpoint publication.

Compact identities and evaluation-source hashes are in [provenance.json](provenance.json).
