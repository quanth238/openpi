# UR3 + D435 π0.5 smoke test

This integration checks whether the collected UR3 demonstrations can enter the current OpenPI π0.5 fine-tuning
pipeline. The recordings are LeRobot v3.0, but this OpenPI revision pins LeRobot v2.1. The converter therefore
creates a separate v2.1 copy and never changes the source dataset.

The model inputs are the D435 front RGB image and seven state values (six joint positions plus RG2 gripper). The
seven actions are absolute next-step targets; the data transform converts only the six joints to deltas and leaves
the gripper absolute. `observation.ee_pose` remains in the converted dataset but is not an input to this policy.

## H100 layout

The tested VinUni layout is:

```text
/mnt/data/quanth/projects/openpi-ur3
/mnt/data/quanth/datasets/lerobot_v3/ur3_vanilla_demo
/mnt/data/quanth/datasets/lerobot_v21/quanth238/ur3_vanilla_demo_v21
/mnt/data/quanth/experiments/openpi/ur3_smoke
/mnt/data/quanth/slurm_logs/openpi_ur3
/mnt/data/quanth/cache
```

Clone and data transfer are lightweight login-node operations. Conversion, validation, normalization, and training
must run on a compute node. The smoke config logs to the W&B `openpi` project under the
`quanth238-vinuniversity` entity; authenticate once with `wandb login` before launching. From the login node:

```bash
srun --partition=main --account=normal --qos=normal \
  --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --mem=128G \
  bash /mnt/data/quanth/projects/openpi-ur3/examples/ur3/run_h100_smoke.sh
```

The `pi05_ur3_lora_smoke` config runs only two LoRA optimizer steps. Passing it proves format, decoding, transforms,
normalization, checkpoint loading, compilation, gradients, and checkpoint writing. Three demonstrations are not
enough to produce a useful robot policy; a real experiment needs substantially more diverse, accepted episodes and
a separately chosen training schedule.

For a bounded full-parameter systems validation on a full 80 GB H100, set
`OPENPI_UR3_CONFIG=pi05_ur3_full_validation` and use a separate run root. This cluster's current NCCL/CUDA stack
cannot shard one JAX process across its H100 MIG instances. This 250-step run still uses the three old demonstrations
and must not be treated as a deployable policy. See
[REAL_WORLD_FINETUNING_PLAN.md](REAL_WORLD_FINETUNING_PLAN.md) for the future 100-demonstration experiment.

## Known limitations

- OpenPI currently consumes the converted LeRobot v2.1 copy, not the recorder's v3.0 directory directly.
- There is one external D435 view and no wrist camera; unused wrist slots are zero-filled and masked out.
- The Cartesian pose is retained for diagnostics but unused by this first training adapter.
- This test does not claim robot inference safety or task success. Hardware inference still needs its own action-rate,
  joint-limit, gripper, and stop-path validation.
- Full-parameter training requires a non-MIG 80 GB GPU on this cluster. Its NCCL 2.19 stack rejects multiple MIG
  instances, while NVIDIA documents multi-MIG communicators only from NCCL 2.31 with CUDA 13.
