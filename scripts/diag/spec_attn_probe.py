"""One-query attention probe on frozen binaural spectral encoders (RQ3 objective arms, Yotam 2026-12-01).
Models: --models <kind>:<path> ... with kind = stage2 (stage2_pretrain.py / spec_objective_pretrain.py spec_encoder_*.pth,
mono-matching front end; path may be 'random:<ckpt>') or joint (joint_pretrain.py spec_encoder_*.pth, Pilot A front end).
Clips, windows and input exactly as pretrain_probe.py (_stage2_spec_batch / _joint_spec_batch: 4.112-s windows, only
columns over real frames kept). The tokens of all windows of a clip are concatenated along time, then read out two ways:
  asis   the probe's readout recomputed from these tokens (SC2: mean over rows and columns; SID / ER: 8 row means
         concatenated) = a check against the *_spec_probe rows
  attn1  one learned query (softmax over the clip's real tokens) + linear head, trained on the reference clips
         (sac_probe_mismatch.attn1_probe: per-dim standardised tokens, AdamW 1e-3, 300 full-batch steps, wd 1e-4)
Metrics through the probe's own code (SC2 / SID linear accuracy, ER linear UA). One JSON line per model in --out."""
import argparse, json, math, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', 'src')
sys.path.insert(0, os.path.join(SRC, 'binaural_dual_stream_sac')); sys.path.insert(0, SRC); sys.path.insert(0, HERE)
import pretrain_probe as pp  # noqa: E402
from sac_probe_mismatch import attn1_probe  # noqa: E402


@torch.no_grad()
def clip_tokens(probe, kind, js, w):
	""" one [2, N] clip -> (8, cols, D) tokens over real frames, all windows concatenated. """
	w = w.to(probe.device).float()
	n = w.shape[-1]
	starts = list(range(0, n, pp.IPD16_WIN))
	if len(starts) > 1 and n - starts[-1] < pp.IPD16_MIN_TAIL:
		starts = starts[:-1]
	parts = []
	for st in starts:
		if kind == 'stage2':
			s2 = js['s2']
			raw, n_real = s2.spec_input_raw(w[:, st:st + pp.IPD16_WIN].T.unsqueeze(0))
			X = (raw - js['mean']) / (2.0 * js['std'])
			nfp, ntp = s2.SPEC_ROWS, s2.SPEC_COLS
		else:
			from joint_pretrain import shared_stft
			stft_n = shared_stft(probe._ipd16_stft, w[:, st:st + pp.IPD16_WIN].T.unsqueeze(0))
			n_real = min(stft_n.shape[-1], js['nt'])
			X = (js['inputs'].spec(stft_n) - js['mean']) / js['std']
			X[..., n_real:] = 0.0
			nfp, ntp = 8, 16
		h = js['enc']._encode_with_mamba(X)[:, 1:].float()
		ntr = min(ntp, math.ceil(n_real / 16))
		parts.append(h.reshape(nfp, ntp, -1)[:, :ntr])
	return torch.cat(parts, 1)


def batch_tokens(probe, kind, js, wavs):
	toks = [clip_tokens(probe, kind, js, w) for w in wavs]
	T = max(t.shape[1] for t in toks)
	R, D = toks[0].shape[0], toks[0].shape[-1]
	h = torch.zeros(len(toks), R, T, D, device=probe.device, dtype=torch.float16)
	m = torch.zeros(len(toks), T, device=probe.device)
	for i, t in enumerate(toks):
		h[i, :, :t.shape[1]] = t.half(); m[i, :t.shape[1]] = 1.0
	return h, m


def asis(task, h, m):
	hm = (h.float() * m[:, None, :, None]).sum(2) / m.sum(-1)[:, None, None]  # (B, R, D) row means
	return hm.mean(1) if task == 'sc2' else hm.reshape(hm.shape[0], -1)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--out', required=True)
	ap.add_argument('--models', nargs='+', required=True)
	args = ap.parse_args()
	dev = 'cuda'
	probe = pp.PretrainProbe(tasks=('sc2', 'sid', 'iemocap'), device=dev, input_repr='stft', audio='binaural')
	for spec in args.models:
		kind, path = spec.split(':', 1)
		js = pp.load_stage2_spec_model(path, dev) if kind == 'stage2' else pp.load_joint_spec_model(path, dev)
		if not hasattr(probe, '_ipd16_stft'):
			import common.utils_module as at_module
			probe._ipd16_stft = at_module.STFT(win_len=512, win_shift_ratio=0.5, nfft=512).to(dev)
		js['enc'].eval()
		row = {'model': spec}
		for task, s in probe.sets.items():
			tname = {'sc2': 'sc2', 'sid': 'sid', 'iemocap': 'emo'}[task]
			key = 'linear_ua' if task == 'iemocap' else 'linear_acc'
			hr, mr = batch_tokens(probe, kind, js, s['ref'][0]); hq, mq = batch_tokens(probe, kind, js, s['query'][0])
			row[f'{tname}/asis'] = probe._metrics(task, asis(task, hr, mr), asis(task, hq, mq))[f'{tname}/{key}']
			pred = attn1_probe(hr, mr, s['ref'][1], hq, mq, s['n_class'])
			y = s['query'][1]
			row[f'{tname}/attn1'] = pp.accuracy(pred, y) if task != 'iemocap' else pp.unweighted_accuracy(pred, y, s['n_class'])
			print(f'[{spec}] {task}: asis {row[f"{tname}/asis"] * 100:.1f} | attn1 {row[f"{tname}/attn1"] * 100:.1f}', flush=True)
			del hr, hq; torch.cuda.empty_cache()
		with open(args.out, 'a') as f:
			f.write(json.dumps(row) + '\n')
		del js; torch.cuda.empty_cache()
	print('[done]', flush=True)


if __name__ == '__main__':
	main()
