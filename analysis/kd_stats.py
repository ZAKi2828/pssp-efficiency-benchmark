"""Paired comparison of distilled (KD) vs. baseline students, and summary of the int8 quantization runs.
Inputs : results_real/kd/kd_predictions.npz, results_real/chain_eval_counts.json, results_real/kd/quant_*.csv
Outputs: results_real/kd/kd_stats.csv, results_real/kd/quant_summary.csv
Run from the repository root:  python analysis/kd_stats.py"""
import json, numpy as np, pandas as pd
from scipy import stats
R = 'results_real'; C = json.load(open(f'{R}/chain_eval_counts.json')); P = np.load(f'{R}/kd/kd_predictions.npz')
SEEDS, SETS, B = [42, 123, 2026], ['CB513', 'TS115', 'CASP12', 'CASP13', 'CASP14'], 10000
def chains(m, s, t):
    T = P[f'{m}|{s}|{t}|true']; Pr = P[f'{m}|{s}|{t}|pred']; n = np.array(C[t]); assert n.sum() == len(T)
    idx = np.cumsum(np.r_[0, n]); keep = n > 0
    c = np.array([np.sum(T[a:b] == Pr[a:b]) for a, b in zip(idx[:-1], idx[1:])]); return T, Pr, c[keep], n[keep]
def boot(ca, cb, n):
    rng = np.random.RandomState(42); idx = rng.randint(0, len(n), (B, len(n)))
    d = 100 * (ca[idx].sum(1) - cb[idx].sum(1)) / n[idx].sum(1)
    return 100 * (ca.sum() - cb.sum()) / n.sum(), np.percentile(d, 2.5), np.percentile(d, 97.5), max(2 * min(np.mean(d <= 0), np.mean(d >= 0)), 1 / B)
rows = []
for st in ['Hybrid 1D-CNN-BiLSTM', 'WindowMLP']:
    a, b = f'{st} (KD)', f'{st} (baseline)'
    for t in SETS:
        for s in SEEDS:
            T, pa, ca, n = chains(a, s, t); _, pb, cb, _ = chains(b, s, t)
            A, Bc = pa == T, pb == T; x, y = int(np.sum(A & ~Bc)), int(np.sum(~A & Bc))
            chi = (abs(x - y) - 1) ** 2 / (x + y) if x + y else 0.0
            d, lo, hi, pb_ = boot(ca, cb, n)
            rows.append(dict(student=st, test_set=t, seed=s, dQ3=d, CI_low=lo, CI_high=hi, Boot_p=pb_, McNemar_chi2=chi,
                             McNemar_p=stats.chi2.sf(chi, 1), Wilcoxon_p=stats.wilcoxon(100 * ca / n, 100 * cb / n).pvalue))
        ca = np.mean([chains(a, s, t)[2] for s in SEEDS], 0); cb = np.mean([chains(b, s, t)[2] for s in SEEDS], 0); n = chains(a, 42, t)[3]
        d, lo, hi, pb_ = boot(ca, cb, n)
        rows.append(dict(student=st, test_set=t, seed='mean of seeds', dQ3=d, CI_low=lo, CI_high=hi, Boot_p=pb_))
pd.DataFrame(rows).to_csv(f'{R}/kd/kd_stats.csv', index=False)
q = pd.read_csv(f'{R}/kd/quant_accuracy.csv'); L = pd.read_csv(f'{R}/kd/quant_latency_rounds.csv'); sp = pd.read_csv(f'{R}/kd/quant_speedup.csv')
lat = L.groupby('variant')['ms_per_chain'].agg(['mean', 'std']).rename(columns={'mean': 'CPU_ms_mean', 'std': 'CPU_ms_sd'})
q = q.merge(lat, left_on='variant', right_index=True); q.to_csv(f'{R}/kd/quant_summary.csv', index=False)
print(pd.DataFrame(rows)[lambda d: d.seed == 'mean of seeds'].round(3).to_string()); print(q.round(2).to_string()); print(sp.round(2).to_string())
