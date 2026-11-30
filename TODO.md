# TODO

Current state only. History: [docs/log/2026-11.md](docs/log/2026-11.md) (previous TODO archived there 11-30).
**Sprint: [SPRINT.md](SPRINT.md), "Unprivileged joint encoders", 30 Nov – 13 Dec.** One-screen summary: `~/STATUS.md`.
Results registry: `SAC-SAR-SSL-results/results/RUNS.md`; add a `results/labels.tsv` line for every new run / label.

## Sprint items
- [x] **Notion report (11-30) done:** "Work history and decision ladder: binaural SSAMBA, November 2026", SAC Loss / Reports, https://app.notion.com/p/42878b64ef4581af8964dd1a8a4583c6
- [x] Sprint end date confirmed: 13 Dec (Yotam 11-30).
- [ ] **ON HOLD (Yotam 11-30: don't work on stage 1 yet).** **Stage 1, frozen profile of `ipd16_sac` (30 ep, unpaired-4s v1):** DRR / C50 / ABS rerun with the current eval code (light per-epoch checkpoints, 7402a06). Existing frozen: TDOA 1.31, T60 0.047, DRR 1.57, C50 0.39, ABS 0.051 (11-14/17, older code). Also `ipd16_nosac` as the no-SAC row. Launcher: `SAC-SAR-SSL/scripts/ssamba_spatial_snapshot_eval.sbatch`; dry run + config diff first; evals at nice 100, 5–8 h limits.
- [ ] **RQ1 table:** stage-1 encoder vs SwapSAC (30 ep mean) vs C 30 ep vs SAR-SSL ± SAC vs GRAM-T, all five spatial tasks, frozen.
- [ ] **Stage 2 build:** spectral encoder (mid-channel log-mel, 25 ms / 10 ms hop, 128 mel, 16×16 patches) + shared decoder, spatial encoder frozen; arms ± HSIC/CKA penalty (trainer already has debiased-CKA code: `--cka-lambda`). Decide the decoder target and the data (unpaired only). Pre-register the pass rule (RQ2: leakage = spectral-on-T60/DRR vs random init 0.198 / 2.63; speech within 1.5 pts) before launch.
- [ ] **Re-stage `simu_pretrain.tar`** (unpaired-4s v1, 15.7 GB) from /moshe-data before any stage-2 training (deleted from scratch 11-23).
- [ ] **RQ3:** speech probes with the original front end vs hop-256; record the readout with every number (mean+std for SC2, row-concat for SID).
- [ ] **RQ4 (if time):** unprivileged learned teacher (EMA self-teacher) in place of the hand-crafted SAC cues.
- [ ] Commit the uncommitted code (SAC-SAR-SSL: invariance_eval/hf, Phase 0/1 scripts, pad_rirs, A′-metric, ACE prep, launch_seed2 check; sac-ssamba: spectral_diag, backup scripts).

## Parked (one line each)
- Data-scaling (+14 h LibriSpeech) and on-the-fly rendering — Bracha page 30 Nov.
- Noise-free swap target — analysis/phase0 D2.
- P4 RIR "effect" teacher — analysis/phase0 Phase 1 proposal.
- WavLM / HuBERT content teacher — analysis/spectral_diag.
- SAR-SSL (CCSR) retrained on our data — Bracha page.
- Real data: ACE downloaded (`data/RIR/real/ACE`); LOCATA on hold.
- Thesis must-haves still open: 3 seeds of the final arms; IEMOCAP 5 folds; spatial seeds 2–3 of ipd16 arms.

## Decisions in force
- Research journal (11-30): experiment card with Yotam's verbatim Q1–Q3 before every training/eval launch; his conclusion + LADDER.md line after every result (`~/.claude/skills/research-journal`, rule in both repos' CLAUDE.md). Cards/LADDER/STORY in `SAC-SAR-SSL-results/results/journal/`.
- Epoch-matched baselines (11-25); 1.5-pt speech rule (11-07, standing 11-27; SC2 seed noise ~2.6 at 10 ep).
- Spatial input = ipd16 (11-12); raw STFT dropped (11-06). Mono baseline = own `amba` seeds; SAC features = egemaps18.
- Concat probes → appendix (11-23). Main tables = each encoder alone, frozen.

## Facts
- **Cluster:** account `public-users_v2` on gpu-general-pool; exclude `compute-0-[18,53,58,300,376,419,420]`; L40S ~1.8x A6000; `sacct -D`; priority = fairshare only; replace launch scripts, never edit in place while a job runs them.
- **Storage:** daily backup + `scripts/backup/prune.py`; pin in `keep.txt`; `quota -s -f /scratch200`; launchers refuse < 60 GB free.
- **Encoders:** `SAC-SAR-SSL/exp/ssamba_pretrain/ipd16_{nosac,sac}/encoder_{final,epoch10}.pth` (on scratch). Pretraining code `code/ssamba_spatial_pretrain.py`; wrapper `code/ssamba_spatial.py`.
- **Probes:** `src/binaural_dual_stream_sac/pretrain_probe.py` (small subsets; SC2 30/keyword, SID 200 spk × 8/4, ER fold 1). fp32 only.
- **Venvs:** `/scratch200/yotams2/venvs/sac`, `/scratch200/yotams2/venvs/gramt`.
