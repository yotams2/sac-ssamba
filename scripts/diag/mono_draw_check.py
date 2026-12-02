"""Check of the 2026-12-02 18:45 mono-probe fix (CPU only, no audio read). Compares the NEW draw_subsets with the
OLD (pre-fix) PretrainProbe draw, given as a path to the old pretrain_probe.py (git show HEAD:...):
  1. binaural / binaural_mid subsets identical old vs new (all registry numbers stay valid);
  2. mono SC2 identical old vs new (clean-mono SC2 numbers stay valid);
  3. mono SID / IEMOCAP utterance ids == binaural ones (the built-in assertion, plus an explicit comparison);
  4. how far the old mono SID / ER draw was from the binaural one (context)."""
import csv, importlib.util, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, '..', '..', 'src')
sys.path.insert(0, os.path.join(SRC, 'binaural_dual_stream_sac')); sys.path.insert(0, SRC)
import pretrain_probe as new  # noqa: E402
spec = importlib.util.spec_from_file_location('pp_old', sys.argv[1]); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
R = os.environ['SAC_DATA_ROOT']; T = ('sc2', 'sid', 'iemocap')
A = dict(label_csv=new.DEFAULT_LABEL_CSV, tasks=T, seed=0, sc2_per_class=30, sid_speakers=200, sid_ref=8, sid_query=4,
		 iemocap_manifest_dir=None, iemocap_meta_dir=new.DEFAULT_IEMOCAP_META, iemocap_fold=1, emo_ref_per_class=250)

def old_draw(audio):  # verbatim logic of the pre-fix PretrainProbe.__init__ set construction
	rng = random.Random(0); mono = os.path.join(R, 'mono'); jobs = {}
	with open(A['label_csv']) as f:
		mid = {row['mid']: int(row['index']) for row in csv.DictReader(f)}
	if audio == 'mono':
		a = os.path.join(mono, 'speechcommands_datafiles', 'speechcommand_train_data.json'); b = os.path.join(mono, 'speechcommands_datafiles', 'speechcommand_eval_data.json')
	else:
		a = os.path.join(R, 'speechcommands_spatial_pretrain.json'); b = os.path.join(R, 'speechcommands_spatial_pretest.json')
	jobs['sc2'] = (old._sc2_subset(a, mid, 30, rng), old._sc2_subset(b, mid, 30, rng), len(mid))
	wav_of = (lambda d: os.path.join(mono, 'voxceleb1', 'wav', d['orig_rel_path'])) if audio == 'mono' else None
	jobs['sid'] = old._sid_subsets(os.path.join(R, 'voxceleb1_spatial_pretrain.json'), os.path.join(R, 'voxceleb1_spatial_pretest.json'), 200, 8, 4, rng, wav_of=wav_of)
	v2 = os.path.join(R, 'IEMOCAP', 'simu_v2', 'manifests'); md = v2 if os.path.isdir(v2) else R
	mr = os.path.join(mono, 'data', 'IEMOCAP_audio_only', 'IEMOCAP_full_release') if audio == 'mono' else None
	jobs['iemocap'] = old._iemocap_subsets(md, A['iemocap_meta_dir'], 1, 250, rng, mono_root=mr)
	return jobs

ok = True
def check(name, cond):
	global ok; ok &= bool(cond); print(f'  [{"PASS" if cond else "FAIL"}] {name}')
print('1. binaural draws unchanged (old vs new)')
for audio in ('binaural', 'binaural_mid'):
	n, o = new.draw_subsets(R, audio=audio, **A), old_draw(audio)
	for t in T:
		check(f'{audio} {t}: reference and query identical ({len(n[t][0])} / {len(n[t][1])})', n[t][:2] == o[t][:2] and n[t][2] == o[t][2])
print('2. mono SC2 unchanged (old vs new)')
nm, om = new.draw_subsets(R, audio='mono', **A), old_draw('mono')   # draw_subsets raises if 3. fails
check(f'mono sc2: reference and query identical ({len(nm["sc2"][0])} / {len(nm["sc2"][1])})', nm['sc2'] == om['sc2'])
print('3. mono SID / ER ids == binaural ids (built-in assertion passed; explicit comparison)')
nb = new.draw_subsets(R, audio='binaural', **A)
idm, idb, ido = new.subset_ids(nm, R), new.subset_ids(nb, R), new.subset_ids(om, R)
for t in ('sid', 'iemocap'):
	for k, part in enumerate(('reference', 'query')):
		check(f'{t} {part}: {len(idm[t][k])} ids, identical incl. labels and order', idm[t][k] == idb[t][k])
spk = lambda ids: {u.split('/')[0] for u, _ in ids[0] + ids[1]}
print('4. context: old mono draw vs binaural')
print(f'  sid speakers shared old-mono / binaural: {len(spk(ido["sid"]) & spk(idb["sid"]))} of {len(spk(idb["sid"]))}; new-mono: {len(spk(idm["sid"]) & spk(idb["sid"]))}')
print(f'  sid query repeats (distinct / total): binaural {len({u for u, _ in idb["sid"][1]})}/{len(idb["sid"][1])}, new mono {len({u for u, _ in idm["sid"][1]})}/{len(idm["sid"][1])}')
print(f'  iemocap reference shared old-mono / binaural: {len(set(ido["iemocap"][0]) & set(idb["iemocap"][0]))} of {len(idb["iemocap"][0])}; query identical old: {ido["iemocap"][1] == idb["iemocap"][1]}')
need = {p for t in ('sid', 'iemocap') for p, _ in nm[t][0] + nm[t][1]}
print(f'  clean files needed for new mono SID / ER: {len(need)}; already on disk: {sum(os.path.exists(p) for p in need)}')
print('ALL CHECKS PASS' if ok else 'SOME CHECKS FAILED'); sys.exit(0 if ok else 1)
