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
- ~~Max 2 GPU training jobs~~ (dropped 12-01, Yotam): no job cap, but stay mindful of fairshare and priority (prefer short, decisive jobs); evals at nice 100.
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
- Update 2026-11-30: Yotam's two-stage brief (15:34) lifts the stage-1 hold; stage 2 = S2a / S2b (± HSIC), 10 ep, unpaired-4s v1, frozen ipd16_sac. Cards EXP-20261130-stage1profile / -stage2 drafted.
- Update 2026-11-30 evening (Yotam): stage 2 waits for a truly spatial encoder (ipd16_sac carries speech via log|L|; S2a/S2b parked, code committed). RQ1 now includes "spatial-only": interaural-only encoder (ILD + cos/sin IPD), A1 + SAC / A2 no SAC, 30 ep (card EXP-20261130-interaural, pass rule in RUNS.md Decisions). Later: channel-swap SAC; second seed of the winning arm.
- Update 2026-12-01: "Max 2 GPU training jobs" rule dropped (Yotam); evals stay at nice 100.
- Update 2026-12-01 evening (Yotam): RQ3 answered without the isolating variant (skipped). The mono-matching front end (specmono10) gave SC2 14.8 → 18.8 but stays below the log-mel floor (29.3), and SID again falls below random init (29.0 vs 35.1). The limit is the masked-reconstruction objective on ~14 h of data, not the tokens. Next spatial idea, proposal only: "reverse stage 2" (ipd16 + SAC + HSIC to frozen WavLM), results/analysis/reverse_stage2/README.md.
- Update 2026-12-01 late (Yotam): **RQ3 now tests the spectral OBJECTIVE, not the tokens.** Same backbone / front end / data / 10 ep / schedule as specmono10; only the objective changes: C1 MAE-style (mask 0.8, visible-only encoder, 8 x 512 decoder), C2 HuBERT iteration 1 (k-means 100 on MFCC frames). Win rule pre-registered (RUNS.md Decisions 12-01): SC2 >= specmono10 + 3 with SID / ER within 1.5. C3 (frame-level SAC, soft C2) only after C2 sets the bar. Reverse stage 2 stays a proposal.
- Update 2026-12-01 23:15 (Yotam): standing rule changed (no GPU-job cap; mind fairshare; dry run + config diff before every training launch still applies). C1 seed 2 launched; C2 seed 2 if C2 beats C1 or clears the rule clearly; C3 parked until C1 and C2 both have 2 seeds. Reverse stage 2 approved: (a) WavLM room check now, (b) 10-ep fine-tune of ipd16_sac with CKA to WavLM L5 / L13 as the go/no-go, (c) 30-ep from scratch only if (b) works. Interaural pilot closed.
