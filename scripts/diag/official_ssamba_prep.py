"""Official pretrained SSAMBA weights (Yotam 2026-12-02 15:00) as pseudo-runs for pretrain_probe.py / sac_probe_mismatch.py.

For each official checkpoint (Drive folder of the SSAMBA README; ssamba_base_{250,300,400}.pth = base, d768, 24 layers,
AudioSet + LibriSpeech pretraining, 128 mel x 1024 frames, 16x16 patches): build the mono SSAMBASACModel from the
architecture of our mono amba s1 run (args.pkl: base, bimamba v2, bidirectional, cls token, abs pos, fbank stats
-4.2677393 / 4.5689974 = the official run_mask_patch_amba.sh normalisation, target_length 1024), map the official keys
onto its encoder, require EVERY encoder weight to be covered with the same shape (nothing left at random init), and
write <out>/<name>/models/audio_model.final.pth (state_dict) + <out>/<name>/args.pkl (the template's, mask_patch set
from the file name). Prints the key mapping, coverage and unused official keys.
"""
import argparse, copy, os, pickle, re, sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', 'src')
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, 'binaural_dual_stream_sac'))

TEMPLATE = '/scratch200/yotams2/sac-ssamba/exp/sac_pretrain/sac-base-f16-t16-b64-lr4e-4-lam0-sig1.0-feat_none-mode_offline_global_median-librispeech-amba_seed1'


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--ckpts', nargs='+', required=True)
	ap.add_argument('--out', required=True)
	args = ap.parse_args()
	from sac.run_pretrain_sac import build_model, fill_missing_args
	with open(os.path.join(TEMPLATE, 'args.pkl'), 'rb') as f:
		tmpl = pickle.load(f)
	assert (tmpl.model_size, tmpl.embed_dim, tmpl.depth, tmpl.dataset_mean, tmpl.dataset_std, tmpl.target_length) == \
		('base', 768, 24, -4.2677393, 4.5689974, 1024), vars(tmpl)
	for path in args.ckpts:
		name = os.path.basename(path)[:-4]
		m = re.fullmatch(r'ssamba_(base|small|tiny)_(\d+)', name)
		assert m and m.group(1) == 'base', name
		ra = copy.deepcopy(tmpl); ra.mask_patch = int(m.group(2))
		model = build_model(fill_missing_args(copy.deepcopy(ra)))
		msd = model.state_dict()
		enc = {k: v for k, v in msd.items() if k.startswith('encoder.')}
		ck = torch.load(path, map_location='cpu')
		sd = ck.get('state_dict', ck) if isinstance(ck, dict) else ck
		print(f'[{name}] official: {len(sd)} tensors, e.g. {list(sd)[:4]}; model encoder: {len(enc)}, e.g. {list(enc)[:4]}', flush=True)
		out, used = {}, set()
		for k, v in sd.items():
			kk = k[len('module.'):] if k.startswith('module.') else k
			for cand in (kk, 'encoder.' + kk):
				if cand in msd:
					assert msd[cand].shape == v.shape, (k, cand, tuple(v.shape), tuple(msd[cand].shape))
					out[cand] = v; used.add(k)
					break
		missing = [k for k in enc if k not in out]
		unused = [k for k in sd if k not in used]
		print(f'[{name}] mapped {len(out)}; encoder weights missing {len(missing)} {missing[:5]}; official unused {len(unused)} {unused[:8]}', flush=True)
		assert not missing, f'{name}: {len(missing)} encoder weights not in the official checkpoint'
		model.load_state_dict(out, strict=False)
		d = os.path.join(args.out, name, 'models'); os.makedirs(d, exist_ok=True)
		torch.save(out, os.path.join(d, 'audio_model.final.pth'))
		with open(os.path.join(args.out, name, 'args.pkl'), 'wb') as f:
			pickle.dump(ra, f)
		print(f'[{name}] wrote {d}/audio_model.final.pth (mask_patch {ra.mask_patch})', flush=True)


if __name__ == '__main__':
	main()
