# TODO

Current state only. History: [docs/log/2026-11.md](docs/log/2026-11.md) (previous TODO archived there 11-30).
**Sprint: [SPRINT.md](SPRINT.md), "Unprivileged joint encoders", 30 Nov – 13 Dec.** One-screen summary: `~/STATUS.md`.
Results registry: `SAC-SAR-SSL-results/results/RUNS.md`; add a `results/labels.tsv` line for every new run / label.

## Sprint items
- [x] **Notion report (11-30) done:** "Work history and decision ladder: binaural SSAMBA, November 2026", SAC Loss / Reports, https://app.notion.com/p/42878b64ef4581af8964dd1a8a4583c6
- [x] Sprint end date confirmed: 13 Dec (Yotam 11-30).
- [ ] **Stage 1 (RQ1), card EXP-20261130-stage1profile: results in, Yotam's conclusion pending.** Speech probe rerun 23853619: ipd16_sac SC2 19.4 / SID 13.0 / ER 51.3 (= 11-17); random 3.1 / 9.1 / 46.8; Pilot A spectral 14.8 / 34.0 / 54.3. Spatial (no rerun, Yotam): TDOA 1.31 / T60 0.047 / DRR 1.57 / C50 0.39 / ABS 0.051. Then LADDER.md line.
- [ ] **RQ1 table:** stage-1 encoder vs SwapSAC (30 ep mean) vs C 30 ep vs SAR-SSL ± SAC vs GRAM-T, all five spatial tasks, frozen.
- [x] **Interaural pilot CLOSED (Yotam 12-01): A1 and A2 both FAIL** (RUNS.md Decisions 12-01 late). A1 spatial 2.45/0.101/1.65/0.72/0.055, speech 7.1/0.7/40.5; A2 2.13/0.110/1.71/0.71/0.054, 5.0/0.0/38.3; random ipd3 3.1/0.6/28.9. Speech gone, reverb info gone (T60/C50 fail), SAC hurts TDOA on ipd3.
- [ ] **Stage 2 (RQ2) PARKED 11-30 (Yotam):** waits for a truly spatial encoder. Code committed (SAC-SAR-SSL f3b5be8, sac-ssamba f120964); relaunch on the winning interaural encoder (--spat-ckpt). Nothing trained. Before relaunch: revisit the dec target (now standardised ipd16, 3/4 interaural; Bracha 12-01 concern) and consider segment/token-level spectral SAC.
- [ ] Later (not now): channel-swap SAC (L/R swap = same speech, different spatial; recompute cues); second seed of the winning interaural arm.
- [x] **RQ3 closed (Yotam 12-01):** specmono10 SC2/SID/ER 18.8/29.0/54.5 vs Pilot A spec 14.8/34.0/54.3; isolating variant skipped; limit = masked reconstruction on ~14 h, not tokens (SPRINT note). Still to commit: stage2_pretrain.py --spec-only + specmono scripts.
- [x] **ipd3 probe check** 23873848: not broken (finite, no constant dims, sane input stats, A2 reproduced). Random ipd3 floor SC2/SID/ER 3.1/0.6/28.9; A2 5.0/0.0/38.3 → speech clause passes. A1's probe unchanged.
- [ ] **SAC-vs-probe mismatch** (binaural mid): SAC eg18 s1 + amba s1 done (23874670 then crashed: eg18 s2/s3 have only latest.pth, never finished); amba s2/s3 rerun 23875423. Partial: SAC s1 SC2 30.6 (mean 30.6, pre 31.8, z 24.9, attn1 34.5) vs amba s1 26.4 (attn1 28.3); cue R² 0.607 vs 0.594. 5a: ipd16 SAC = mean pool → MLP head.
- [ ] **Reverse stage 2 APPROVED (Yotam 12-01 23:15)**, plan + go/no-go rule in RUNS.md Decisions / results/analysis/reverse_stage2/README.md. (a) wavlm_pool 23875467 → room check 23875468–75 (L5/L10/L13, residuals, random L5/L13; nice 100). Rule: a layer with T60 or C50 ≥ 20 % below the random-WavLM floor → penalise its residual. (b) then VARIANT=<raw|resid> HSIC="--hsic-layers 5,13 [--hsic-resid]" sbatch scripts/rs2_dryrun.sbatch (replay + λ rule + CKA before + 40 steps + config diff) → bash scripts/launch_rs2.sh → scripts/evals/rs2.sh. (c) 30-ep only if (b) GO. Old note: SAC-SAR-SSL-results/results/analysis/reverse_stage2/README.md (ipd16 + SAC + debiased CKA to precomputed WavLM L5/L13; check WavLM room content first; 10 ep ~7–9 GPU-h). Awaiting go.
- [ ] **RQ3 objective arms (win rule in RUNS.md Decisions):** C1 specobj_c1 WINS (single seed): 22.1/44.0/53.8 vs specmono10 18.8/29.0/54.5; attn1 28.3/23.1/53.1; leakage 2.92/0.139/2.34. **C1 seed 2** specobj_c1_s2: dry run 23875458 → train 23875459 → gate 23875460 (readout = 2-seed mean vs specmono10). **C2** specobj_c2 23874770 (gate 23874771): report with the same rule; launch C2 seed 2 (ARM=C2 SEED=2 bash scripts/launch_specobj_seed.sh) if it beats C1's 2-seed mean or clears the rule clearly. C3 parked until C1 and C2 have 2 seeds. Code uncommitted (SAC-SAR-SSL code/spec_objective_pretrain.py, hubert_kmeans_labels.py, _specobj_*.py, _args_diff.py, scripts/{launch_specobj*.sh, specobj_*}; sac-ssamba scripts/diag/spec_attn_probe.*).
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
- Research journal DROPPED (Yotam 11-30 evening): skill deleted, CLAUDE.md rule removed; results/journal/ kept as a record; no new cards, no Q1–Q3 / conclusion prompts.
- No cap on concurrent GPU training jobs (Yotam 12-01; old max-2 rule dropped).
- Epoch-matched baselines (11-25); 1.5-pt speech rule (11-07, standing 11-27; SC2 seed noise ~2.6 at 10 ep).
- Spatial input = ipd16 (11-12); raw STFT dropped (11-06). Mono baseline = own `amba` seeds; SAC features = egemaps18.
- Concat probes → appendix (11-23). Main tables = each encoder alone, frozen.

## Facts
- **Cluster:** account `public-users_v2` on gpu-general-pool; exclude `compute-0-[18,53,58,300,376,419,420]`; L40S ~1.8x A6000; `sacct -D`; priority = fairshare only; replace launch scripts, never edit in place while a job runs them.
- **Storage:** daily backup + `scripts/backup/prune.py`; pin in `keep.txt`; `quota -s -f /scratch200`; launchers refuse < 60 GB free.
- **Encoders:** `SAC-SAR-SSL/exp/ssamba_pretrain/ipd16_{nosac,sac}/encoder_{final,epoch10}.pth` (on scratch). Pretraining code `code/ssamba_spatial_pretrain.py`; wrapper `code/ssamba_spatial.py`.
- **Probes:** `src/binaural_dual_stream_sac/pretrain_probe.py` (small subsets; SC2 30/keyword, SID 200 spk × 8/4, ER fold 1). fp32 only.
- **Venvs:** `/scratch200/yotams2/venvs/sac`, `/scratch200/yotams2/venvs/gramt`.
