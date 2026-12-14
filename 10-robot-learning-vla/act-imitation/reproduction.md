# Reproduction

## Environment

GMU workstation; Ubuntu 24.04.5 LTS; Python 3.12.3; RTX 3090; CUDA 12.8 PyTorch wheels. The project has its own `.venv` and project-local Hugging Face cache. No system-level package, driver, or security configuration was changed.

## Dependencies and Dataset

Install `torch==2.10.0+cu128` and `torchvision==0.25.0+cu128` from the official PyTorch CUDA 12.8 wheel index, then install `lerobot[pusht]==0.4.4` with `configs/constraints.txt` so pip retains the CUDA wheels. The upstream PushT tag `v3.0` is pinned to commit `b1c3ecbae7f244acc039a3dbc255a00dad1372b9` in the project cache. The LeRobot loader verified 206 episodes, 25,650 frames, and 10 Hz.

## Commands

- `src/train.sh`: 1,000-step baseline run in `runs/act-02`.
- `src/train_long.sh`: independent 20,000-step run with 5,000-step checkpoints in `runs/act-20k-01`.
- `src/train_50k.sh`: 50,000-step run with 10,000-step checkpoints in `runs/act-50k-01`.
- `src/resume_100k_cpu.sh`: continue the 90,000-step checkpoint to 100,000 steps on CPU. The recorded run directory is preserved and the script refuses to overwrite it; choose a new `run_dir` before starting another experiment.
- `src/evaluate.sh CHECKPOINT NEW_OUTPUT_DIR`: defaults to eight PushT episodes from seed 1000 and saves aggregate metrics and episode videos. Set `N_EPISODES` and `SEED` to choose another fixed evaluation set.
- `src/evaluate_cpu.sh CHECKPOINT NEW_OUTPUT_DIR`: same held-out evaluation on CPU, with `CUDA_VISIBLE_DEVICES` disabled to avoid GPU contention.

Every run uses seed 42, batch size 16, no W&B upload, and `policy.device=cuda` on physical GPU 1 (RTX 3090). `gpu_guard.sh` refuses or terminates the project process group when the 3090 reaches 20,000 MiB. Long training also has a watchdog that terminates only the ACT process group if total use across GPU 0 and GPU 1 reaches 30,000 MiB. Runs refuse to reuse existing output directories.

## Current Measurements

The 1,000-step run completed in about 35 seconds and scored 0/8 success with mean sum reward 13.881. The 20,000-step run completed in 12 minutes 8 seconds and scored 0/8 success with mean sum reward 30.221. The 100,000-step continuation completed with exit code 0 in 2 h 20 min 59 s for the final 10,000 CPU steps. The 100k checkpoint was evaluated for eight episodes on each seed 1000–1004: seed 1000 ran on CPU and seeds 1001–1004 ran on RTX 3090 under the combined-memory watchdog. Pooled across 40 episodes it scored 1/40 successes (2.5%), mean sum reward 41.441, mean maximum reward 0.422; seeds 1001–1004 each scored 0/8. The 90,000-step checkpoint on the same seed scored 0/8, with mean sum reward 28.824 and mean maximum reward 0.410. This result is weak performance and is not a reliability claim. The run log, checkpoint, evaluation JSON, and episode videos are retained under `runs/` and `logs/`.


## 2026-12-11 Fresh-optimizer color-augmentation run

The guarded experiment used `configs/train-5000-fresh-coloraug-100k.json`, initialized the ACT policy weights from the 100k checkpoint, reset AdamW state, and ran 5,000 steps (seed 43, batch 8, learning rate 5e-6, color-only jitter). `src/watch_3090_for_act_20261211.sh` waited until RTX 3090 memory stayed at or below 8,000 MiB and utilization at or below 10% for three 30-second samples, then launched the run. The training wrapper enforced a 20,000 MiB whole-card memory ceiling and a 2-hour timeout. It completed in 146 seconds with final logged loss 0.057.

To reproduce the fixed-seed evaluation in the same environment, run `src/eval_act_5k_fresh_coloraug_cpu_20261211.sh`. It evaluates eight episodes per seed (1000–1004) on CPU, writes separate run directories and H.264 episode videos, and refuses to overwrite existing outputs. The recorded evaluation scored 4/40 successes (10%), mean cumulative reward 35.191 and mean maximum coverage reward 0.44465. This improves success and peak coverage versus 100k but lowers cumulative reward; the bundle of optimizer reset, LR change and augmentation is not a single-variable ablation.

The unmodified workstation transfer is retained in `.local-only/workstation-raw/act-fresh-coloraug-20261211/`; 107 transferred files matched remote SHA-256 before merge. Public copies use relative paths.


### Local RTX 4060 follow-up (seed 44)

Use the project-local `.venv`, the pinned dataset snapshot, and the `robotics-ai` CUDA 12.8 base packages. `src/train_act_5k_seed44_4060_run02_guarded.sh` trains 5,000 steps with batch size 2, a 7,000 MiB whole-card guard, and a three-hour wall-clock timeout. The config selects `video_backend=pyav` to match the locally available torchvision video reader. The initial mismatched-package startup exited before step 1; its raw traceback was overwritten when the successful retry reused the log path. A transparent failure summary is retained at `logs/act-seed44-attempt01-failure-summary.md`; the successful run log is `logs/train-act-105k-fresh-coloraug-seed44-4060.log`. The successful run is `runs/act-105k-fresh-coloraug-seed44-4060-guarded-02/`. Run `src/eval_act_seed44_4060_cpu.sh` for eight CPU episodes per evaluation seed (1000–1004), then `src/build_seed44_comparison.py` to reconstruct the summary and plot from the raw outputs.

### Additional held-out seed evaluation

Run `src/eval_act_seed43_seed44_newtestseeds_cpu.sh` to evaluate the seed-43 and seed-44 checkpoints on new simulator seeds 1005–1009 (eight CPU episodes per seed, per checkpoint). It creates unique directories under `runs/eval-act-generalization-*` and refuses existing outputs. After completion, run `src/build_10seed_generalization.py` to aggregate the original five evaluation seeds with the five new seeds and regenerate the chart and screenshot. All 80 raw episode videos for this added evaluation are retained under the evaluation run directories.


### Inference-time temporal ensemble comparison

From the project root, run `bash src/eval_act_temporal_ensemble_newseeds_cpu.sh` to evaluate the seed-43 and seed-44 checkpoints on seeds 1005–1009. The run uses `--policy.temporal_ensemble_coeff=0.01`, `--policy.n_action_steps=1`, CPU inference, 8 episodes per seed, and unique output directories. Each invocation has a 20-minute timeout. Summarize the outputs with `./.venv/bin/python src/build_temporal_ensemble_report.py`. This does not train or modify either checkpoint.


### Seed-45 no-augmentation run

Run `src/train_act_5k_seed45_4060_run03_guarded.sh` with the local RTX 4060 idle. It refuses to overwrite its run directory, requires the existing 100k checkpoint and pinned dataset cache, refuses launch above 2,500 MiB initial card usage, stops if whole-card use reaches 7,000 MiB, and has a 3-hour cap. The run uses seed 45, fresh AdamW, 5,000 steps, batch 2, LR 5e-6, and `dataset.image_transforms.enable=false`. Then run `src/eval_act_noaug_seed45_cpu.sh` for eight CPU evaluation episodes on each fixed seed 1000–1009. Rebuild summaries and plots with `./.venv/bin/python src/build_noaug_seed45_report.py`; this also decodes all 80 videos and checks expected terminal lengths.


### Verified 2e-6 workstation follow-up

The 2026-12-12 run uses `configs/train-act-110k-explicit-lr2e6-coloraug-3090-02.json` and `src/train-act-110k-explicit-lr2e6-coloraug-3090-02.sh`. It disables `use_policy_training_preset`, specifies an AdamW optimizer at 2e-6 and a constant Diffusers scheduler, then verifies the saved checkpoint `train_config.json`. The whole-card RTX 3090 guard is 20,000 MiB with a 30-minute timeout. Evaluation used the CPU helper on seeds 1000-1004, 8 episodes each. Final checkpoint, training config, evaluation outputs and logs were synced to the project; see `results/act-110k-workstation-transfer-verification.json` for per-file hashes.


### CPU visual rollout analysis

Run `python src/analyze_act_110k_failure_trajectories.py`. It reads the two locally synced 5-seed × 8-episode evaluation groups, decodes 80 H.264 clips, and writes `results/act-110k-visual-failure-analysis-20261213/summary.json`, `trajectory.csv`, and a chart. The analyzer uses OpenCV color segmentation and reports image-space estimates only; it does not modify model weights or infer physics state.


### Action horizon validation (CPU)

Run `src/eval_act_action_horizon_validation_20261213.sh` on the workstation to reproduce the four paired seed groups and 100/25-step evaluation. The script writes each run to a unique directory and limits each run with a timeout. GPU is explicitly disabled. Aggregates are available at `results/act-action-horizon-validation-20261213/summary.json`; the raw per-seed outputs are on the workstation under the run names listed in `per-run.csv`.


The validation was extended with `src/eval_act_action_horizon_validation2_20261213.sh` on seed arguments 1015–1018. Both scripts run CPU-only with separate output directories; aggregate evidence includes all eight seed groups.


A 50-step follow-up on seed arguments 1019–1022 was run locally with CPU inference using `src/eval_act_action_horizon50_followup_20261213.sh` after the workstation hostname temporarily failed DNS resolution. Matched 25/100-step runs for the same seeds are in the workstation evaluation folders. The aggregate comparison is `results/act-action-horizon50-followup-20261213/summary.json`.


### Reproduce action-horizon validation4

The tested seed block, two horizons, checkpoint, evaluation count, CPU-only device, and timeouts are specified in `configs/action-horizon-validation4-20261213.json`. `src/eval_act_action_horizon_validation4_20261213.sh` launches the eight evaluations and refuses to overwrite an existing run.


### Fixed-state ACT evaluations

The fixed-reset wrapper is `src/eval_act_fixed_reset_task.py`; exact state vectors, units, and seed provenance are listed in each `configs/action-horizon-*.json`. Launchers `src/eval_act_action_horizon_fixed_states_20261213.sh`, `src/eval_act_unseen_fixed_states_20261213.sh`, `src/eval_act_fixed_unseen10_20261213.sh`, and `src/eval_act_fixed_unseen20_20261213.sh` refuse existing run directories. Episode-level outcomes and video completeness are in `metrics.json` and the results folders.


### ACT seed46 local training and evaluation

Training: `src/train_act_5k_seed46_4060_run04_guarded.sh` with config `configs/train-5000-fresh-coloraug-seed46-4060-run04.json`. Evaluation: `src/eval_act_seed46_fixed_unseen20_h25_cuda4060.sh`, fixed-state vectors in `configs/seed46-fixed-unseen20-20261213.json`. Results and run logs are under `results/act-seed46-fixed-unseen20-h25-cuda4060/`, `runs/act-105k-fresh-coloraug-seed46-4060-guarded-04/`, and `runs/eval-act-seed46-fixed-unseen20-h25-cuda4060/`. Training refuses an existing run and uses a 7,000 MiB local GPU watchdog; evaluation uses its own output and the same memory cap.


The unchanged 100k base checkpoint was evaluated on the same 20 reset states and local RTX 4060 using `src/eval_act_base100k_fixed_unseen20_h25_cuda4060.sh`; results and clips are under `results/act-base100k-fixed-unseen20-h25-cuda4060/` and `runs/eval-act-base100k-fixed-unseen20-h25-cuda4060/`.


### Seed47 80/20 episode split fine-tune

Use `configs/pusht-train80-holdout20-split-seed47.json` for the deterministic episode IDs, `configs/train-5000-train80pct-seed47-4060-run05.json` for training, and `src/train_act_train80pct_seed47_4060_run05_attempt02_guarded.sh` to run with the 7,000 MiB local GPU guard. Evaluate via `configs/seed47-train80-fixed-unseen20-20261213.json` and `src/eval_act_seed47_train80_fixed_unseen20_h25_cuda4060.sh`. Full logs, checkpoints and videos stay in `runs/` and `logs/`; summary and CSV are under `results/act-seed47-train80-fixed-unseen20-h25-cuda4060/`.


### GMU RTX 3090 seed48 run

The workstation run uses `configs/train-5000-train80pct-seed48-gmu3090-06.json`, the saved episode split `configs/pusht-train80-holdout20-split-seed47.json`, and `src/train_act_seed48_train80_gmu3090_attempt02_guarded.sh`. The primary matched evaluation is in `src/eval_act_seed48_gmu3090_attempt03_guarded.sh`, with `CUDA_VISIBLE_DEVICES=1`, 20,000 MiB RTX 3090 and 30,000 MiB combined-memory guards. The fixed reset vectors are in `configs/seed48-train80-fixed-unseen20-20261213.json` and `configs/base100k-fixed-unseen20-gmu3090-20261213.json`. Evaluation outputs and logs are preserved under the corresponding `runs/eval-act-*-attempt03/` and `logs/` paths. The 5,000-step checkpoint itself remains on the GMU workstation.

### Reproduce the 2026-12-13 chunk25 seed50 run

1. Use the existing project `.venv` and pinned local LeRobot PushT dataset described above.
2. Run `src/adapt_act_checkpoint_chunk25.py` to create a fresh, separate checkpoint copy with the two positional embedding tensors interpolated to the chunk25 architecture. The script refuses to overwrite an existing output.
3. Run `src/train_act_chunk25_seed50_adapted4060_guarded.sh`. It trains 5,000 steps on local CUDA:0 with a 7,000 MiB GPU guard and writes run08.
4. Run `src/eval_act_chunk25_seed50_run08_cuda4060.sh` for the 20 fixed unseen states at action horizon 25. Its first launch failure is retained in the matching log; the corrected script now passes `--policy.chunk_size=25`.
5. See the exact training/evaluation metadata and per-episode data in `results/act-chunk25-seed50-fixed20-20261213/`.


### Independent seed51 unseen-random action-horizon evaluation (2026-12-14)

Run `src/eval_act_seed49_seed51_unseen_random5seeds_cpu_20261214.sh` to reproduce the 25-step comparison, then `src/eval_act_seed51_unseen_random_h100_cpu_20261214.sh` for the matched 100-step condition. Both scripts use CPU inference, five new environment seed arguments (20261214–20261218), five episodes per seed and unique output directories. Run `src/build_seed51_unseen_horizon_report.py` to aggregate episode and paired-delta CSV/JSON and the chart; run `src/aggregate_act_unseen_cpu_and_audit_pusht.py` to regenerate the dataset-quality audit. The pinned source dataset is not modified.


### ACT high-return demonstration subset follow-up (seed52, 2026-12-14)

The exact selected episode indices and threshold are in `configs/pusht-top-half-near-success-episode-selection-seed55-20261214.json`. `src/train_act_tophalf_seed52_4060_guarded.sh` creates a unique 5,000-step run with a 7,500 MiB GPU limit and 10-minute log-stall guard. After training, `src/eval_act_tophalf_seed52_fixed20_cuda4060.sh` evaluates the checkpoint at horizon25 on the same 20 asserted reset states as seeds49/51. `src/build_seed52_tophalf_report.py` regenerates the episode summary/chart and decodes available clips; `src/finalize_seed52_tophalf_delivery.py` makes the web package and synchronizes metadata.


### Three-block seed53/seed57 follow-up

Run `src/eval_act_seed53_vs57_unseen_seeds24_28_cpu_20261214.sh` and `src/eval_act_seed53_vs57_unseen_seeds29_33_cpu_20261214.sh` for the newer five-seed groups. The seed19–23 raw outputs are retained in their original run folders. Rebuild the three-block aggregate with `src/summarize_act_seed53_seed57_threeblocks.py`; it verifies the 150 MP4 decodes and writes relative video paths. CPU memory/load guards in the run wrappers stop only the current project evaluation if system headroom falls.
