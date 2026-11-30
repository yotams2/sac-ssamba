# Sprint: "Unprivileged joint encoders", 30 Nov – 13 Dec 2026

Set 2026-11-30 after the Bracha meeting. The previous sprint (16–30 Nov, joint
binaural SSAMBA / SwapSAC) is archived verbatim in [docs/log/2026-11.md](docs/log/2026-11.md); its distilled history is
the Notion page "Work history and decision ladder: binaural SSAMBA, November 2026" (SAC Loss / Reports).

## Scope and motivation

Return to the "from the wild" setting. Pretraining may use only noisy, reverberant binaural recordings: **no paired
simulation, no RIRs, no dry speech.** Simulated data is fine as a stand-in for wild recordings, as long as the method
never reads the simulator's privileged outputs.

SAC (soft-weighted contrastive alignment) stays the core novelty: its soft weights replace binary same-room /
different-room labels with graded similarity.

The privileged SwapSAC results (V1b-A′-noanc: paired views + dry-speech and RIR teachers) are kept as a comparison row,
not developed further this sprint.

## Plan

- **Stage 1: the existing unprivileged spatial encoder.** ipd16 input, SSAMBA, MPG + MPC + SAC with signal-derived cues
  (`ipd16_sac`, unpaired-4s v1, 30 ep). Complete its frozen profile: DRR, C50, ABS with the current eval code
  (TDOA 1.31 / T60 0.047 frozen already exist).
- **Stage 2: a spectral encoder next to the FROZEN stage-1 spatial encoder, through a shared decoder.** Mid-channel
  log-mel with the original SSAMBA front end (25 ms window, 10 ms hop, 16×16 patches). Two arms: with and without an
  HSIC/CKA penalty between the two embeddings.

## Research questions

- **RQ1.** How close does the unprivileged spatial encoder come to the privileged SwapSAC on the five spatial tasks
  (TDOA, T60, DRR, C50, ABS)?
- **RQ2.** With the spatial encoder frozen, does an HSIC penalty reduce room leakage into the spectral encoder without
  hurting speech probes (SC2 / SID / ER)?
- **RQ3.** Does the original SSAMBA front end (10 ms hop, ~160 ms patches) improve frozen speech probes over our
  hop-256 / 256-ms patches?
- **RQ4 (if time).** Can the hand-crafted spatial cues in SAC be replaced by an unprivileged learned teacher (e.g. an
  EMA self-teacher), to answer the Interspeech reviewers?

## Standing rules (carried over)

- 30-ep comparisons vs a 30-ep baseline, 10-ep vs a 10-ep baseline.
- 1.5-pt noise threshold for speech probes. Note: seed noise on SC2 may be ~2 pts (10-ep SwapSAC seeds: 24.7 vs 22.1);
  the reference seed-2 run measures it.
- Never shorten eval time limits.
- Max 2 GPU training jobs; evals at nice 100.
- Dry run + config diff before every launch.
- Pre-register pass rules before results land.

## Parked (one line each)

- Data-scaling ablation (+14 h LibriSpeech) and on-the-fly rendering: Notion Bracha page 30 Nov, "Speech content".
- Noise-free swap target: Phase 0 D2 (results/analysis/phase0) — per-frame ILD is 30% noise.
- P4, RIR "effect" teacher: results/analysis/phase0/README.md, Phase 1 proposal.
- WavLM / HuBERT content teacher: results/analysis/spectral_diag/README.md ("Where is the limit?").
- SAR-SSL (CCSR) retrained on our data: Bracha page, "Baselines".
- Real data: ACE downloaded (data/RIR/real/ACE); LOCATA on hold (Yotam checks RunAI).

## Decision log (this sprint)

- 11-30: sprint set (Yotam). End date 13 Dec confirmed. Stage 1 on hold until Yotam says go.
