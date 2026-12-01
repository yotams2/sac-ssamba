"""ipd3 probe check (Yotam 12-01): are A2's probe embeddings sane? NaN/inf, constant, per-dim std, effective rank,
norm; input statistics of the checkpoint; and the SID / ER / SC2 metrics of A2 vs random-init ipd3 vs ipd16_nosac,
plus a within-ref split (ref clips only, 4+4 per speaker) to see whether the readout itself works."""
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'binaural_dual_stream_sac'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
import pretrain_probe as pp
X = '/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain'
A2, I16 = f'{X}/ipd3_nosac/encoder_final.pth', f'{X}/ipd16_nosac/encoder_final.pth'
dev = 'cuda'
probe = pp.PretrainProbe(tasks=('sc2', 'sid', 'iemocap'), device=dev, input_repr='ipd16', audio='binaural')
def stats(name, e):
    e = e.float()
    fin = torch.isfinite(e).all().item()
    sd = e.std(0)
    s = torch.linalg.svdvals(e - e.mean(0))
    p = s ** 2 / (s ** 2).sum()
    erank = torch.exp(-(p * torch.log(p + 1e-12)).sum()).item()
    print(f'  {name}: shape {tuple(e.shape)} finite {fin} | norm mean {e.norm(dim=1).mean():.3g} | per-dim std '
          f'median {sd.median():.3g} min {sd.min():.3g} max {sd.max():.3g} | dims with std<1e-6: {(sd < 1e-6).sum().item()} | '
          f'eff. rank {erank:.1f} | top-1 var share {p[0]:.3f}', flush=True)
for spec, tmpl in ((A2, A2), ('random', A2), (I16, I16)):
    ds = pp.load_ipd16_model(spec, dev, tmpl)
    print(f'== {spec} (input {ds.input_mode}, n_chans {ds.n_chans}); in_mean {ds.in_mean.flatten().tolist()} '
          f'in_std {ds.in_std.flatten().tolist()}', flush=True)
    import common.utils_module as at_module
    probe._ipd16_stft = at_module.STFT(win_len=512, win_shift_ratio=0.5, nfft=512).to(dev)
    ds.eval()
    res = {}
    for task, s in probe.sets.items():
        fn = lambda w, t=task: probe._ipd16_batch(ds, w, t)
        ref, q = probe._embed(fn, s['ref'][0]), probe._embed(fn, s['query'][0])
        stats(f'{task} ref', ref); stats(f'{task} query', q)
        res.update(probe._metrics(task, ref, q))
        if task == 'sid':  # within-ref split: 8 ref clips per speaker -> 4 / 4 (no query clips involved)
            y = s['ref'][1]
            idx_a, idx_b = [], []
            for c in y.unique():
                ii = (y == c).nonzero().flatten().tolist()
                idx_a += ii[:4]; idx_b += ii[4:8]
            ra, rb = pp._standardize(ref[idx_a], ref[idx_b])
            ya, yb = y[idx_a], y[idx_b]
            print(f'  sid within-ref: ncm {pp.accuracy(pp.ncm_predict(ra, ya, rb, s["n_class"]), yb):.4f} '
                  f'linear {pp.accuracy(pp.linear_probe_predict(ra, ya, rb, s["n_class"]), yb):.4f}', flush=True)
    print('  metrics', pp.format_metrics(res), flush=True)
    del ds; torch.cuda.empty_cache()
