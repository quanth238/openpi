# UR3 π0.5 H100 smoke report

Run date: 2026-08-26 UTC  
OpenPI base: `215abfb`  
Tested branch: `codex/ur3-pi05-smoke`  
Successful Slurm job: `46838` on `worker-mig-3g40gb-0`  
Allocation: one H100 3g.40gb MIG device, 8 CPUs, 128 GB RAM

## W&B verification

The smoke test was repeated with online W&B logging in Slurm job `46862` on `worker-mig-3g40gb-0`. Run
`wandb_smoke_20260826T173933Z` finished both optimizer steps, synced the loss, gradient norm, parameter norm, and
camera-view panels, and finalized checkpoint step `1`.

- Entity/project: `quanth238-vinuniversity/openpi`
- W&B run: <https://wandb.ai/quanth238-vinuniversity/openpi/runs/c8029ll6>
- Checkpoint: `/mnt/data/quanth/experiments/openpi/ur3_smoke/checkpoints/pi05_ur3_lora_smoke/wandb_smoke_20260826T173933Z`
- Log: `/mnt/data/quanth/slurm_logs/openpi_ur3/wandb_smoke_20260826T173933Z.log`
- Metrics: step 0 loss `0.1604`, gradient norm `0.8176`; step 1 loss `0.1104`, gradient norm `0.4905`.

The H100 credential is stored only in the account's `~/.netrc` with mode `600`; it is not present in the repository,
Slurm command line, or report.

## Result

The recorded data is compatible with the OpenPI π0.5 fine-tuning path after conversion from LeRobot v3.0 to the
LeRobot v2.1 revision pinned by OpenPI. This is a LeRobot version issue, not a LIBERO 2.5 format requirement.

- Source: 3 episodes, 614 frames, 15 FPS, one D435 RGB video per episode.
- Converted copy: 3 episodes, 614 frames, 15 FPS, all three videos decodable by pinned LeRobot v2.1.
- State/action: seven values (six UR joints plus RG2); every source `action[t]` exactly equals
  `observation.state[t+1]` within each episode.
- Model batch: D435 image `(8, 224, 224, 3)`, padded state `(8, 32)`, and action chunk `(8, 10, 32)`.
- Normalization: finite state and action statistics written successfully.
- Training: two LoRA optimizer steps completed and checkpoint step `1` finalized.
- Metrics: step 0 loss `0.1604`, gradient norm `0.8176`; step 1 loss `0.1104`, gradient norm `0.4905`.
- Focused verification: Ruff passed and `2` UR3 policy tests passed.

Artifacts:

```text
/mnt/data/quanth/datasets/lerobot_v3/ur3_vanilla_demo
/mnt/data/quanth/datasets/lerobot_v21/quanth238/ur3_vanilla_demo_v21
/mnt/data/quanth/experiments/openpi/ur3_smoke/assets/pi05_ur3_lora_smoke/quanth238/ur3_vanilla_demo_v21
/mnt/data/quanth/experiments/openpi/ur3_smoke/checkpoints/pi05_ur3_lora_smoke/smoke_20260826T171218Z
/mnt/data/quanth/slurm_logs/openpi_ur3/smoke_20260826T171218Z.log
```

The final checkpoint is 8.7 GB. The original `vla_ur5` dataset was read and copied only; it was not modified.

## Problems and follow-up

1. Slurm job `46836` exposed a v2.1 timestamp type mismatch. The source timestamps are valid nominal 15 FPS values;
   the converter now verifies them and lets the pinned v2.1 writer generate its own timestamp arrays. The failed
   partial output is preserved as `ur3_vanilla_demo_v21.failed_46836`.
2. The full-H100 partition was occupied, so the successful smoke test used a 40 GB H100 MIG slice. Repeat a longer
   experiment on a full 80 GB H100 after the collection set and training schedule are ready.
3. XLA reported one GEMM autotuner reference mismatch during first-step compilation, then completed both steps and
   wrote a valid checkpoint. Recheck this warning on the full-H100 partition before a long run; do not hide it by
   changing precision without a controlled comparison.
4. `gsutil` was unavailable, but OpenPI's `gcsfs` fallback downloaded the π0.5 base checkpoint successfully. The
   checkpoint is now cached under `/mnt/data/quanth/cache/openpi`.
5. Three demonstrations prove pipeline compatibility only. They are not enough to evaluate policy quality or safe
   UR3 inference.
6. There is no wrist camera. Both wrist slots are zero-filled and masked; `observation.ee_pose` is retained but not
   consumed by this first adapter.
