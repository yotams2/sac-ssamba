"""SAC-vs-probe mismatch (Yotam 2026-12-01, item 5b). Mono SSAMBA checkpoints, SAC eGeMAPS-18 (seeds 1-3) vs amba
(seeds 1-3), on the probe subsets (pretrain_probe.py; --audio binaural_mid by default = the binaural sets collapsed to
the mid channel, as the mono_on_binaural rows; --audio mono needs the mono corpora, deleted from scratch 11-25).

Per model, the encoder tokens of every clip are computed once (fp32, as the probe), then read out five ways:
  asis   the probe's own readout (SC2: masked mean over all patches; SID / ER: 8 frequency rows concatenated, mean over
         the real time columns) = the numbers in RUNS.md
  mean   masked mean over all real patches, for every task (what SAC-SAR-SSL's ipd16 SAC pools)
  pre    SAC's own pooling: its learned group queries cross-attend to the tokens (padded columns masked out), mean over
         queries per group, then mean over groups [D]          (SAC models only)
  z      SAC's projection head on the per-group pooled vectors, mean over groups [128] (= its z)  (SAC models only)
  attn1  a fresh attention-pooling probe for every model: one learned query (softmax over the real tokens) + linear
         head, trained on the reference clips like the linear probe (AdamW 1e-3, 300 full-batch steps, wd 1e-4)
All readouts go through the probe's own metrics (standardised; linear probe; SC2 / SID accuracy, ER UA).
Ridge R^2 of the run's 18 eGeMAPS cues (extract_acoustic_features, the SAC run's feature list, unnormalised) from the
`mean` embedding: fit on the reference clips of all three tasks, test on the query clips; alpha by 5-fold CV on ref.
Output: one JSON line per model in --out.
"""
import argparse, json, math, os, pickle, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', 'src')
sys.path.insert(0, os.path.join(SRC, 'binaural_dual_stream_sac')); sys.path.insert(0, SRC)
import pretrain_probe as pp  # noqa: E402
from sac.acoustic_features import extract_acoustic_features  # noqa: E402

E = '/scratch200/yotams2/sac-ssamba/exp/sac_pretrain/sac-base-f16-t16-b64-lr4e-4-'
RUNS = {
	'sac_eg18_s1': E + 'lam0.02-sig1.0-feat_egemaps18-mode_offline_global_median-librispeech-baseline_objective_egemaps18',
	'sac_eg18_s2': E + 'lam0.02-sig1.0-feat_egemaps18-mode_offline_global_median-librispeech-sac_eg18_seed2',
	'sac_eg18_s3': E + 'lam0.02-sig1.0-feat_egemaps18-mode_offline_global_median-librispeech-sac_eg18_seed3',
	'amba_s1': E + 'lam0-sig1.0-feat_none-mode_offline_global_median-librispeech-amba_seed1',
	'amba_s2': E + 'lam0-sig1.0-feat_none-mode_offline_global_median-librispeech-amba_seed2',
	'amba_s3': E + 'lam0-sig1.0-feat_none-mode_offline_global_median-librispeech-amba_seed3',
}


@torch.no_grad()
def tokens(probe, model, wavs):
	""" -> h (B, 8, 64, D) fp16 on GPU, real-column mask (B, 64) for SC2-style (frames) and SID-style (n_t) readouts. """
	hs, m_fr, m_nt = [], [], []
	for i in range(0, len(wavs), probe.batch_size):
		ws = wavs[i:i + probe.batch_size]
		lengths = [w.shape[-1] for w in ws]
		x = torch.stack([pp.wav2fbank(w.float().cpu(), probe.fbank_mean, probe.fbank_std).to(probe.device) for w in ws])
		with torch.cuda.amp.autocast(enabled=False):
			h = model._encode_with_mamba(x)[:, 1:, :].float()
		B = h.shape[0]
		hs.append(h.reshape(B, -1, pp.T_PATCHES, h.shape[-1]).half())
		n_frames = torch.tensor([(n - 400) // pp.HOP + 1 for n in lengths], device=probe.device)
		a = (torch.arange(pp.T_PATCHES, device=probe.device)[None] * pp.PATCH_T < n_frames[:, None]).float()
		a[a.sum(-1) == 0] = 1.0
		n_t = torch.tensor([min(pp.T_PATCHES, max(1, round(n / pp.SID_DOWNSAMPLE))) for n in lengths], device=probe.device)
		b = (torch.arange(pp.T_PATCHES, device=probe.device)[None] < n_t[:, None]).float()
		m_fr.append(a); m_nt.append(b)
	return torch.cat(hs), torch.cat(m_fr), torch.cat(m_nt)


def masked_mean(h, m):  # h (B, R, T, D), m (B, T)
	return (h.float() * m[:, None, :, None]).sum((1, 2)) / (h.shape[1] * m.sum(-1, keepdim=True))


def asis(task, h, m_fr, m_nt):
	if task == 'sc2':
		return masked_mean(h, m_fr)
	B, R, T, D = h.shape
	hh = h.float().permute(0, 2, 1, 3).reshape(B, T, R * D)
	return (hh * m_nt[..., None]).sum(1) / m_nt.sum(-1, keepdim=True)


@torch.no_grad()
def sac_pool(model, h, m):
	""" SAC's group-query cross-attention (padded columns masked) -> (pre [B, D], z [B, 128]). """
	B, R, T, D = h.shape
	pre, zs = [], []
	for i in range(0, B, 64):
		hb = h[i:i + 64].float().reshape(-1, R * T, D)
		kpm = (m[i:i + 64] == 0)[:, None, :].expand(-1, R, -1).reshape(hb.shape[0], R * T)
		Q = model.group_queries.unsqueeze(0).expand(hb.shape[0], -1, -1)
		a, _ = model.cross_attention(query=Q, key=hb, value=hb, key_padding_mask=kpm)
		a = a.view(hb.shape[0], model.num_active_groups, model.num_queries_per_group, -1).mean(2)  # (b, G, D)
		pre.append(a.mean(1)); zs.append(model.projection_head(a).mean(1))
	return torch.cat(pre), torch.cat(zs)


def attn1_probe(h_ref, m_ref, y_ref, h_q, m_q, C, steps=300, lr=1e-3, wd=1e-4):
	""" one learned query + linear head on frozen tokens; tokens standardised per dim with ref statistics. """
	D = h_ref.shape[-1]
	flat_r = h_ref.reshape(h_ref.shape[0], -1, D)
	mu = flat_r.float().mean((0, 1)); sd = flat_r.float().std((0, 1)) + 1e-6
	def prep(h, m):
		B, R, T, _ = h.shape
		return ((h.reshape(B, R * T, D).float() - mu) / sd).half(), (m[:, None, :].expand(-1, R, -1).reshape(B, R * T) > 0)
	hr, kr = prep(h_ref, m_ref); hq, kq = prep(h_q, m_q)
	with torch.random.fork_rng(devices=[]):
		torch.manual_seed(0)
		q = nn.Parameter(torch.randn(D, device=hr.device) * 0.02)
		head = nn.Linear(D, C).to(hr.device)
	opt = torch.optim.AdamW([q, *head.parameters()], lr=lr, weight_decay=wd)
	def fwd(hh, kk):
		s = (hh.float() @ q) / math.sqrt(D)
		s = s.masked_fill(~kk, float('-inf'))
		return head((s.softmax(-1)[..., None] * hh.float()).sum(1))
	with torch.enable_grad():
		for _ in range(steps):
			idx = torch.arange(hr.shape[0], device=hr.device)
			loss = sum(F.cross_entropy(fwd(hr[j], kr[j]), y_ref[j], reduction='sum') for j in idx.split(512)) / hr.shape[0]
			opt.zero_grad(); loss.backward(); opt.step()
	with torch.no_grad():
		return torch.cat([fwd(hq[j], kq[j]).argmax(1) for j in torch.arange(hq.shape[0], device=hq.device).split(512)])


def ridge_r2(Xr, Yr, Xq, Yq, alphas=(1e-2, 1e-1, 1, 10, 100, 1e3, 1e4)):
	""" standardise X and Y on ref; alpha by 5-fold CV on ref; R^2 per target on query. """
	mx, sx = Xr.mean(0), Xr.std(0) + 1e-6; my, sy = Yr.mean(0), Yr.std(0) + 1e-6
	Xr, Xq = (Xr - mx) / sx, (Xq - mx) / sx; Yr_s = (Yr - my) / sy
	def fit(X, Y, a):
		return torch.linalg.solve(X.T @ X + a * torch.eye(X.shape[1], device=X.device, dtype=X.dtype), X.T @ Y)
	g = torch.Generator().manual_seed(0); perm = torch.randperm(Xr.shape[0], generator=g).to(Xr.device)
	folds = perm.chunk(5); cv = {}
	for a in alphas:
		err = 0.0
		for k in range(5):
			te = folds[k]; tr = torch.cat([folds[j] for j in range(5) if j != k])
			W = fit(Xr[tr], Yr_s[tr], a); err += ((Xr[te] @ W - Yr_s[te]) ** 2).sum().item()
		cv[a] = err
	a = min(cv, key=cv.get)
	pred = (Xq @ fit(Xr, Yr_s, a)) * sy + my
	r2 = 1 - ((pred - Yq) ** 2).sum(0) / ((Yq - Yq.mean(0)) ** 2).sum(0)
	return r2, a


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--out', required=True)
	ap.add_argument('--runs', default=','.join(RUNS))
	ap.add_argument('--audio', default='binaural_mid', choices=['binaural_mid', 'mono'])
	ap.add_argument('--extra', nargs='*', default=[], help='name=<run dir> (args.pkl + models/audio_model.final.pth), e.g. '
					'official_ssamba_prep.py outputs; added to RUNS (12-02)')
	args = ap.parse_args()
	for e in args.extra:
		k, v = e.split('=', 1); RUNS[k] = v
	dev = 'cuda'
	first = RUNS['sac_eg18_s1'] + '/models/audio_model.final.pth'
	with open(os.path.join(RUNS['sac_eg18_s1'], 'args.pkl'), 'rb') as f:
		ra = pickle.load(f)
	feats_list = ra.sac_features
	probe = pp.PretrainProbe(tasks=('sc2', 'sid', 'iemocap'), device=dev, input_repr='logmel',
							 fbank_mean=ra.dataset_mean, fbank_std=ra.dataset_std, audio=args.audio)
	print(f'[setup] fbank stats {ra.dataset_mean} / {ra.dataset_std}; SAC features {feats_list}', flush=True)
	# eGeMAPS cues of every clip (once): unnormalised, the SAC run's list
	t0 = time.time(); cues = {}
	for task, s in probe.sets.items():
		for split in ('ref', 'query'):
			cues[(task, split)] = torch.cat([extract_acoustic_features(w.float().to(dev).reshape(1, -1), 16000, None, feats_list,
																		  normalize=False) for w in s[split][0]]).float()
	print(f'[cues] {next(iter(cues.values())).shape[1]} dims, {time.time() - t0:.0f} s', flush=True)
	for name in args.runs.split(','):
		ck = RUNS[name] + '/models/audio_model.final.pth'
		model, _ = pp.load_mono_model(ck, dev, ck)
		model.eval()
		sac = getattr(model, 'use_cross_attention', False) and getattr(model, 'sac_lambda', 0) > 0 and hasattr(model, 'group_queries')
		row = {'model': name, 'ckpt': ck, 'audio': args.audio}
		mean_emb = {}
		for task, s in probe.sets.items():
			C, y_r, y_q = s['n_class'], s['ref'][1], s['query'][1]
			hr, fr, nr = tokens(probe, model, s['ref'][0]); hq, fq, nq = tokens(probe, model, s['query'][0])
			mr, mq = (fr, fq) if task == 'sc2' else (nr, nq)
			reads = {'asis': (asis(task, hr, fr, nr), asis(task, hq, fq, nq)),
					 'mean': (masked_mean(hr, mr), masked_mean(hq, mq))}
			mean_emb[task] = reads['mean']
			if sac:
				pr, zr = sac_pool(model, hr, mr); pq, zq = sac_pool(model, hq, mq)
				reads['pre'], reads['z'] = (pr, pq), (zr, zq)
			key = 'linear_acc' if task != 'iemocap' else 'linear_ua'
			tname = {'sc2': 'sc2', 'sid': 'sid', 'iemocap': 'emo'}[task]
			for rname, (er, eq) in reads.items():
				res = probe._metrics(task, er, eq)
				row[f'{tname}/{rname}'] = res[f'{tname}/{key}']
			pred = attn1_probe(hr, mr, y_r, hq, mq, C)
			row[f'{tname}/attn1'] = pp.accuracy(pred, y_q) if task != 'iemocap' else pp.unweighted_accuracy(pred, y_q, C)
			del hr, hq; torch.cuda.empty_cache()
			print(f'[{name}] {task}: ' + ' | '.join(f'{k.split("/")[1]} {v * 100:.1f}' for k, v in row.items() if k.startswith(tname + '/')), flush=True)
		Xr = torch.cat([mean_emb[t][0] for t in probe.sets]).double(); Xq = torch.cat([mean_emb[t][1] for t in probe.sets]).double()
		Yr = torch.cat([cues[(t, 'ref')] for t in probe.sets]).double(); Yq = torch.cat([cues[(t, 'query')] for t in probe.sets]).double()
		ok = torch.isfinite(Yr).all(1); okq = torch.isfinite(Yq).all(1)
		r2, alpha = ridge_r2(Xr[ok], Yr[ok], Xq[okq], Yq[okq])
		row['cue_r2_mean'], row['cue_r2'], row['ridge_alpha'] = r2.mean().item(), [round(v, 4) for v in r2.tolist()], alpha
		print(f'[{name}] eGeMAPS ridge R2 from mean pool: mean {r2.mean():.3f} (alpha {alpha}); per dim {[round(v, 2) for v in r2.tolist()]}', flush=True)
		with open(args.out, 'a') as f:
			f.write(json.dumps(row) + '\n')
		del model; torch.cuda.empty_cache()
	print('[done]', flush=True)


if __name__ == '__main__':
	main()
