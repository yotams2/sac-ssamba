"""Clean-mono probe subsets (Yotam 2026-12-02 15:15, option 1): the exact wav paths pretrain_probe.PretrainProbe(audio='mono')
reads (same seed, manifests and draw order; _load_wav stubbed so no audio is needed), mapped to members of the moshe
archives the mono corpora came from (scripts/extract_mono_downstream.sbatch layout), checked against the kept .list_*
archive listings. Writes <out>/members_{speechcommands,iemocap,voxceleb1}.txt and prints counts."""
import os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, '..', '..', 'src')
sys.path.insert(0, os.path.join(SRC, 'binaural_dual_stream_sac')); sys.path.insert(0, SRC)
import pretrain_probe as pp  # noqa: E402
from data_paths import remap_wav_path  # noqa: E402
out = sys.argv[1]
M = os.path.join(os.environ['SAC_DATA_ROOT'], 'mono')
seen = []
pp._load_wav = lambda path, max_samples, channels=2: (seen.append(remap_wav_path(path)), torch.zeros(channels, 16000, dtype=torch.float16))[1]
pp.PretrainProbe(tasks=('sc2', 'sid', 'iemocap'), device='cpu', input_repr='logmel', fbank_mean=-4.2677393, fbank_std=4.5689974, audio='mono')
paths = sorted(set(seen))
print(f'{len(seen)} loads, {len(paths)} distinct files')
rules = (('speechcommands', os.path.join(M, 'speech_commands_v0.02') + '/', './'), ('iemocap', M + '/data/IEMOCAP_audio_only/', 'data/IEMOCAP_audio_only/'),
		 ('voxceleb1', M + '/voxceleb1/', 'voxceleb1/'))
members = {k: [] for k, _, _ in rules}
for p in paths:
	for k, pre, mem in rules:
		if p.startswith(pre):
			members[k].append(mem + p[len(pre):]); break
	else:
		raise SystemExit(f'path outside the mono corpora: {p}')
os.makedirs(out, exist_ok=True)
for k, ms in members.items():
	listed = set(l.rstrip('\n') for l in open(os.path.join(M, f'.list_{k}')))
	miss = [m for m in ms if m not in listed]
	assert not miss, f'{k}: {len(miss)} members not in the archive listing, e.g. {miss[:3]}'
	open(os.path.join(out, f'members_{k}.txt'), 'w').write('\n'.join(ms) + '\n')
	print(f'{k}: {len(ms)} members, all in .list_{k}')
