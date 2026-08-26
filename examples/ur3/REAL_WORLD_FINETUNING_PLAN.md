# UR3 cup-to-bowl real-world fine-tuning plan

## Decision

Collect 100 **accepted, intentionally diverse** demonstrations as the first serious dataset. Train π0.5 from the base
checkpoint with full-parameter fine-tuning, initially for 20,000 optimizer steps. Save every 1,000 steps, retain the
5,000-step milestones, and choose a checkpoint using real-robot rollouts at steps 5k, 10k, 15k, and 20k. Extend to
30k only when measured task success is still improving.

This is a starting experiment, not a claim that 100 demonstrations guarantee success. The useful stopping criterion is
physical success on a fixed test matrix, not training loss or demonstration count alone.

## What the literature supports

- The [π0 paper](https://www.physicalintelligence.company/download/pi0.pdf) evaluates downstream fine-tuning with
  1, 5, and 10 hours of task data. Easier tasks benefit with less data, pre-training is especially helpful in the
  low-data regime, and the authors explicitly state that the required amount and composition remain open questions.
- The [π0.5 paper](https://arxiv.org/abs/2504.16054) shows that scene, embodiment, and task diversity are important to
  generalization. It reports improving generalization as the number of training locations grows.
- [Data Scaling Laws in Imitation Learning](https://arxiv.org/abs/2410.18647), based on more than 40,000
  demonstrations and 15,000 real rollouts, finds that object and environment diversity matter more than adding more
  repeats after a condition is sufficiently covered.
- [ACT](https://arxiv.org/abs/2304.13705) reports strong results for several real tasks from about 50 demonstrations
  or ten minutes of data. This supports 100 as a credible starting scale for a simple task, but ACT is a different
  model and robot, so its count is not a guarantee for UR3 π0.5.
- [OpenVLA-OFT](https://arxiv.org/abs/2502.19645) uses 30 to 300 demonstrations in its real-robot tasks and trains
  for 50k to 150k steps. It uses LoRA and eight GPUs, so those step counts should not be copied directly to this full
  π0.5 run; the result mainly supports staged data and physical evaluation.
- The official
  [OpenPI configuration](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py) uses
  30k steps for full π0.5 LIBERO fine-tuning, defaults to saving every 1k and retaining every 5k, and uses longer
  schedules for much larger DROID datasets. The
  [OpenPI README](https://github.com/Physical-Intelligence/openpi/blob/main/README.md) requires more than 70 GB for
  full fine-tuning.

## Define success before collecting

Use one fixed instruction throughout the first experiment:

> Pick up the cup and place it in the bowl.

An episode succeeds only if the robot grasps and lifts the cup, transports it without a collision or drop, places it
fully inside the bowl, releases it, and finishes in a stable state. Also label partial stages: `reached`, `grasped`,
`lifted`, `transported`, `placed`, and `released`. These labels make failure-directed collection possible later.

Lock the camera mount, D435 serial, image resolution, control frequency, action/state schema, gripper calibration,
ready pose, and task prompt for the whole dataset version. Any rig or schema change creates a new dataset version.

## The 100-demonstration design

Do not record 100 random repeats from the center of the table. Use this quota:

| Group | Episodes | Purpose |
| --- | ---: | --- |
| Core spatial grid | 60 | Balanced cup zones, bowl zones, approach directions, and two lighting/background settings |
| Workspace boundary | 20 | Near/far reach, left/right limits, awkward orientations, and longer transport paths |
| Appearance variation | 10 | Cup/bowl appearance, rotation, background, and mild clutter |
| Successful recovery | 10 | Safe correction after a slightly poor approach, regrasp, or placement adjustment |

For the 60 core episodes, create a collection plan whose condition chips explicitly balance cup zone, bowl zone,
lighting/background, and repeat. Randomize the order so operator fatigue and time-of-day are not confounded with one
condition. If deployment truly uses only one cup and one bowl, spend the appearance quota on pose, rotation, lighting,
and background—not identical repeats.

Every retained demonstration must be successful and visually inspectable. Rejected, interrupted, stale-camera,
collision, dropped-object, and incorrect-gripper episodes remain in audit storage but never enter training. Natural
variation in a successful path is useful; deliberately erratic motion is not.

Collect in three gates instead of all at once:

1. **40 episodes:** validate coverage, schema, timing, and an initial full fine-tune.
2. **70 episodes:** add conditions underrepresented in the first 40 and failures seen in pilot rollouts.
3. **100 episodes:** close the coverage matrix and add successful recoveries for remaining failure modes.

## Dataset gates before training

The dataset release must pass all of these checks:

- exactly 100 accepted episodes and no rejected episode in LeRobot counts;
- D435 RGB present and decodable for every episode, with no webcam frames and no stale or zero-frame episode;
- monotonic timestamps and stable effective FPS;
- finite joint, Cartesian, gripper, and action values with consistent dimensions;
- expected gripper transitions and no unexplained joint jumps or limit violations;
- `action[t]` aligned with the intended next observed joint/gripper state;
- condition quotas, durations, and start/end distributions summarized in a dataset card;
- visual montage reviewed for duplicates, camera movement, occlusion, and data leakage from the evaluation setup.

Freeze the accepted dataset with a version, manifest hash, collection code commit, rig configuration, and operator
notes. Never let an ongoing collection silently mutate a training dataset.

## Full fine-tuning schedule

Start every comparison from `gs://openpi-assets/checkpoints/pi05_base/params`; do not continue from the three-demo
validation run. Use the standard non-LoRA π0.5 model, action horizon 10, joint-delta transform for the first six action
dimensions, absolute RG2 command, EMA `0.999`, gradient clipping `1.0`, and W&B logging.

Recommended initial settings for one 80 GB H100:

| Setting | Initial value |
| --- | ---: |
| Global batch size | 8; reduce to 4 only if memory requires it |
| Optimizer | AdamW, clipped gradient norm 1.0 |
| Peak learning rate | `1e-5` conservative full-tune baseline |
| Warmup | 500 steps |
| Initial training budget | 20,000 steps |
| Optional extension | 30,000 steps only after improving 20k evaluation |
| Log interval | 20 steps |
| Save interval | 1,000 steps |
| Keep period | 5,000 steps |

The step count should also be reported as data passes:

```text
effective passes = optimizer_steps × global_batch_size / training_frames
```

For example, 100 demonstrations averaging 20 seconds at 15 FPS contain about 30,000 training frames. A batch of 8
for 20k steps is about 5.3 passes; a batch of 4 needs roughly twice as many steps for the same sample budget. Report
both steps and effective passes in the paper.

Run one controlled seed first. If 5k performance is poor, inspect data and inference before launching sweeps. Only
after the pipeline works should a small learning-rate comparison (`1e-5` versus `3e-5`) or additional seeds consume
full-H100 time.

## Checkpoint selection

Saving a checkpoint is not the same as selecting one:

- Save every 1k for recovery.
- Permanently retain base, 5k, 10k, 15k, 20k, and any later 25k/30k milestone.
- Use W&B loss and gradient trends only as diagnostics; lower behavior-cloning loss does not prove better closed-loop
  control.
- Screen 5k/10k/15k/20k with 12 low-speed trials each: four in-distribution, four boundary, and four visual-variation
  trials.
- Evaluate the best two checkpoints with the complete 40-trial matrix below. Select by task success, then collision,
  drop, and intervention rates—not by latest step.

## Fixed physical evaluation matrix

Keep evaluation initial states out of the training grid and reuse them for every checkpoint:

| Split | Trials | Contents |
| --- | ---: | --- |
| Interpolation | 16 | Seen cup/bowl and lighting, unseen positions between training grid points |
| Boundary | 8 | Reach limits and long transports |
| Visual variation | 8 | Held-out background, lighting, or appearance |
| Recovery stress | 8 | Mild pose perturbation or imperfect approach without deliberately unsafe setups |

Record exact success and stage-completion rates, human interventions, drops, collisions, protective stops, duration,
and failure category. Report the number of trials and a binomial confidence interval. A practical first release gate
is at least 85% interpolation success, at least 70% on each harder split, and zero collision/protective-stop events;
these are project criteria, not claims from the cited papers.

If the gate fails, add 20 to 30 **targeted successful demonstrations** from the dominant failure cells and retrain from
the base checkpoint on the combined version. Do not just add center-position repeats or select a checkpoint after
watching a few favorable rollouts.

## Real-robot rollout stages

1. Validate dataset transforms and checkpoint loading offline.
2. Run inference without motion and inspect predicted joint/gripper ranges.
3. Run empty-workspace, low-speed motion with the operator at the hardware emergency stop.
4. Add the cup and bowl in the easiest in-distribution setup.
5. Execute the fixed evaluation matrix with automatic logs and video.

Use receding-horizon control: π0.5 may predict ten actions, but initially execute only a small prefix before requesting
a new observation. Clamp joint targets, velocity, acceleration, workspace, and gripper commands in the robot runtime.
The model must never bypass the existing RTDE loss, protective-stop, heartbeat, or operator stop paths.

On the current VinUni software stack, use one non-MIG 80 GB H100 for full fine-tuning. A two-MIG FSDP validation
failed before training because NCCL 2.19 identified two MIG ranks as a duplicate physical GPU. NVIDIA documents
[multi-MIG communicator support](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html#using-mig-instances)
only from NCCL 2.31 with CUDA driver 13 or newer, so this should not be bypassed with undocumented environment flags.

## Paper and reproducibility record

For every reported model, preserve the dataset manifest, code commit, base checkpoint, exact config, W&B run, Slurm
job, random seed, normalization assets, retained checkpoint, evaluation initial-state manifest, all rollout videos,
and the full success/failure table. Report both favorable and failed trials and distinguish the three-demo engineering
validation from the future 100-demo scientific experiment.
