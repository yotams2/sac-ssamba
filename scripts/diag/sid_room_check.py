"""SID check (Yotam 2026-12-02 17:45; CPU only, diagnostic, nothing fixed or rerun).
Rebuilds the EXACT SID probe subsets of sac_probe_mismatch.py / PretrainProbe for --audio mono and binaural_mid
(same functions, seed 0, same task order sc2 -> sid), then:
 (b) compares the two protocols: speakers, source utterances, duplicates within / across ref and query;
 (a) joins the binaural clips to their simulated room configs (VoxCeleb1/simu/<stage>/all_info.npz, clip idx = wav
     stem) and measures how much speaker and room parameters predict each other (eta², 1-NN speaker-from-room)."""
import csv, json, os, random, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'binaural_dual_stream_sac'))
import pretrain_probe as pp

R = os.environ.get('SAC_DATA_ROOT', '/scratch200/yotams2/sac-ssamba/data'); mono = os.path.join(R, 'mono')
with open(pp.DEFAULT_LABEL_CSV) as f:
    mid = {row['mid']: int(row['index']) for row in csv.DictReader(f)}
tr_json, te_json = os.path.join(R, 'voxceleb1_spatial_pretrain.json'), os.path.join(R, 'voxceleb1_spatial_pretest.json')
meta = {}  # binaural wav path -> entry
for j in (tr_json, te_json):
    for d in pp._read_json(j):
        meta[d['wav']] = d

def build(audio):
    rng = random.Random(0)
    if audio == 'mono':
        a, b = (os.path.join(mono, 'speechcommands_datafiles', f'speechcommand_{s}_data.json') for s in ('train', 'eval'))
    else:
        a, b = os.path.join(R, 'speechcommands_spatial_pretrain.json'), os.path.join(R, 'speechcommands_spatial_pretest.json')
    pp._sc2_subset(a, mid, 30, rng); pp._sc2_subset(b, mid, 30, rng)  # consumes rng exactly as the probe does
    # keep the binaural entry for every pick (wav_of=None) and remember which file the mono probe would load
    ref, q, n = pp._sid_subsets(tr_json, te_json, 200, 8, 4, rng, wav_of=None)
    if audio == 'mono':  # the mono probe groups the SAME entries but maps them to orig files: identical rng path,
        # except that sorted() inside _sid_subsets sorts mono paths, not binaural ones -> rebuild with wav_of
        rng2 = random.Random(0); pp._sc2_subset(a, mid, 30, rng2); pp._sc2_subset(b, mid, 30, rng2)
        rm, qm, _ = pp._sid_subsets(tr_json, te_json, 200, 8, 4, rng2,
                                    wav_of=lambda d: 'ORIG:' + d['orig_rel_path'] + '|' + d['wav'])
        ref = [(p.split('|')[1], y) for p, y in rm]; q = [(p.split('|')[1], y) for p, y in qm]
    return ref, q

def describe(name, ref, q):
    spk = lambda L: {meta[p]['speaker'] for p, _ in L}
    src = lambda L: [meta[p]['orig_rel_path'] for p, _ in L]
    sr, sq = src(ref), src(q)
    print(f'[{name}] ref {len(ref)} / query {len(q)} clips, speakers {len(spk(ref))} / {len(spk(q))}, shared {len(spk(ref) & spk(q))}')
    print(f'  distinct source utterances: ref {len(set(sr))}/{len(sr)}, query {len(set(sq))}/{len(sq)}, '
          f'ref∩query {len(set(sr) & set(sq))}; distinct videos ref∩query {len({s.rsplit("/",1)[0] for s in sr} & {s.rsplit("/",1)[0] for s in sq})}')
    dup = Counter(sq); print(f'  query utterances used >1: {sum(1 for v in dup.values() if v > 1)} (max {max(dup.values())})')
    return spk(ref) | spk(q), set(sr) | set(sq)

out = {}
for audio in ('binaural_mid', 'mono'):
    out[audio] = build(audio)
S = {a: describe(a, *out[a]) for a in out}
print(f'[compare] speakers in both protocols: {len(S["mono"][0] & S["binaural_mid"][0])} of 200; '
      f'source utterances in both: {len(S["mono"][1] & S["binaural_mid"][1])}')

# (a) room configs for the binaural clips
def load_cfgs(stage):
    z = np.load(os.path.join(R, 'VoxCeleb1', 'simu', stage, 'all_info.npz'), allow_pickle=True)
    c = z['cfgs']; print(f'[rooms] {stage}: {len(c)} cfgs; type {type(c[0]).__name__}; keys {list(c[0].keys())[:20] if hasattr(c[0], "keys") else "?"}')
    return c
cfg = {'pretrain': load_cfgs('pretrain'), 'pretest': load_cfgs('pretest')}
def feats(p):
    stage = 'pretrain' if '/pretrain/' in p else 'pretest'; c = cfg[stage][int(os.path.basename(p)[:-4])]
    g = lambda k: np.atleast_1d(np.asarray(c[k], dtype=float)).ravel()
    room = g('room_sz')[:3]; t60 = g('T60_specify')[:1] if c.get('T60_specify') is not None else g('T60_sabine')[:1]
    arr = g('array_pos')[:3]; src = np.asarray(c['src_traj_pts'], dtype=float).reshape(-1, 3)[0]
    dist = np.array([np.linalg.norm(src - arr)])
    return np.concatenate([room, t60, dist])
ref, q = out['binaural_mid']
Xr = np.stack([feats(p) for p, _ in ref]); Xq = np.stack([feats(p) for p, _ in q])
yr = np.array([y for _, y in ref]); yq = np.array([y for _, y in q])
print(f'[rooms] features per clip (room L/W/H, T60, src-array dist): dim {Xr.shape[1]}; ref T60 range {Xr[:,3].min():.2f}-{Xr[:,3].max():.2f}')
print(f'  distinct rooms (rounded room size+T60): ref {len({tuple(np.round(x[:4],3)) for x in Xr})}/{len(Xr)}, query {len({tuple(np.round(x[:4],3)) for x in Xq})}/{len(Xq)}, '
      f'shared ref/query {len({tuple(np.round(x[:4],3)) for x in Xr} & {tuple(np.round(x[:4],3)) for x in Xq})}')
X = np.concatenate([Xr, Xq]); y = np.concatenate([yr, yq]); rs = np.random.RandomState(0)
def eta2(v, lab):
    m = v.mean(); return sum(((v[lab == k].mean() - m) ** 2) * (lab == k).sum() for k in np.unique(lab)) / ((v - m) ** 2).sum()
names = ['room L', 'room W', 'room H', 'T60', 'dist']
for i, n in enumerate(names[:X.shape[1]]):
    e = eta2(X[:, i], y); perm = [eta2(X[:, i], rs.permutation(y)) for _ in range(200)]
    print(f'  eta² speaker -> {n}: {e:.3f} (permutation null mean {np.mean(perm):.3f}, 99th pct {np.percentile(perm, 99):.3f})')
Z = (X - X.mean(0)) / X.std(0); Zr, Zq = Z[:len(Xr)], Z[len(Xr):]
d = ((Zq[:, None, :] - Zr[None, :, :]) ** 2).sum(-1); nn1 = yr[d.argmin(1)]
print(f'[rooms] speaker ID of a query clip from its room alone (1-NN to ref rooms): {100*(nn1 == yq).mean():.2f} % (chance {100/len(np.unique(yr)):.2f} %)')
