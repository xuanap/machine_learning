from pathlib import Path
import sys, json, hashlib, time, itertools, platform
import numpy as np
import pandas as pd
import sklearn, scipy
from sklearn.metrics import adjusted_rand_score

out = Path(__file__).resolve().parent
root = out.parents[2]
sys.path.insert(0, str(root))
from algorithms.registry import cluster
from experiments.group_metrics import evaluate_full

cfg = json.loads((out.parent/'shared_three_algorithms/manifest.json').read_text())
df = pd.read_csv(root/'results/formal/a_shared_baseline_v1/model_input.csv',
                 index_col='CustomerID', float_precision='round_trip')
X = np.ascontiguousarray(df.to_numpy(dtype='float64'))
digest = hashlib.sha256(X.tobytes()).hexdigest()
assert X.shape == (4338,6) and df.index.is_unique and digest == cfg['model_input']['matrix_sha256']
params = cfg['params']
params['kmeans']['n_clusters'] = params['gmm']['n_components'] = params['spectral']['n_clusters'] = 2
params.update(hierarchical=dict(linkage='ward', n_clusters=2),
              dbscan=dict(eps=1.25,min_samples=5), dbscan_alt=dict(eps=0.65,min_samples=20))
seeds = [0,42,2026]
names = list(params)
manifest = dict(params=params, seeds=seeds, threads=1, warmups=1, matrix_sha256=digest,
                features=list(df.columns), preprocessing=cfg['current_input']['preprocessing'],
                python=sys.version, machine=platform.platform(),
                versions={m.__name__:m.__version__ for m in [np,pd,sklearn,scipy]})
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))

def fit(name,seed):
    return np.asarray(cluster(X,name.removesuffix('_alt'),params[name],random_state=seed,threads=1))

labels, timing = {}, []
for name in names:
    fit(name,42)
for i,seed in enumerate(seeds):
    for name in names[i:]+names[:i]:
        start = time.perf_counter()
        y = fit(name,seed)
        elapsed = time.perf_counter()-start
        assert len(y)==len(df) and len(set(y)-{-1})==2
        if i and name in names[3:]:
            assert np.array_equal(y,labels[name,0])
        labels[name,seed] = y
        timing.append(dict(algorithm=name,seed=seed,seconds=elapsed))
        print(name,seed,round(elapsed,4),flush=True)
pd.DataFrame(timing).to_csv(out/'timing.csv',index=False)
pd.DataFrame({f'{n}_{s}':v for (n,s),v in labels.items()},index=df.index).to_csv(out/'labels.csv')
rows, pairs = [], []
for cohort,methods in [('native',names),('main',names[:5]),('alternative',names[:4]+names[5:])]:
    for n in methods:
        runs = seeds if n in names[:3] else [42]
        mask = labels[n if cohort=='native' else methods[-1],42]!=-1
        for s in runs:
            y = labels[n,s]
            assert (y[mask]>=0).all()
            counts = sorted(np.unique(y[mask],return_counts=True)[1])
            rows.append(dict(cohort=cohort,algorithm=n,seed=s,noise=(y==-1).sum(),
                             coverage=(y!=-1).mean(),small=counts[0],large=counts[1],
                             **evaluate_full(X[mask],y[mask])))
        for a,b in itertools.combinations(runs,2):
            pairs.append(dict(cohort=cohort,algorithm=n,a=a,b=b,
                              ari=adjusted_rand_score(labels[n,a][mask],labels[n,b][mask])))
keys = ['cohort','algorithm']
scores = pd.DataFrame(rows)
scores.to_csv(out/'scores.csv',index=False)
pd.DataFrame(pairs).to_csv(out/'ari.csv',index=False)
metrics = ['silhouette','davies_bouldin','calinski_harabasz']
g = scores.groupby(keys,sort=False)
summary = g[['silhouette_samples','coverage','small','large','noise']].mean()
summary['runs'] = g.size()
for m in metrics:
    summary[m],summary[m+'_sd'] = g[m].mean(),g[m].std()
summary['ari'] = pd.DataFrame(pairs).groupby(keys).ari.mean()
summary.join(pd.DataFrame(timing).groupby('algorithm').seconds.agg(['mean','std']).add_prefix('seconds_'),
             on='algorithm').to_csv(out/'summary.csv')

alt = labels['dbscan_alt',42]
keep = alt != -1
agreement = adjusted_rand_score(alt[keep],labels['gmm',42][keep])
report = ['# K=2 客户聚类对比', '每行采用同一批客户评分。表内人数为各次运行的平均值，时间为全量拟合调用的三轮均值。']
table = pd.read_csv(out/'summary.csv')
for key,title in [('main','主实验 · 4306 名共同客户'),('alternative','备选实验 · 3420 名共同客户'),('native','各自有效客户 · 样本量不同')]:
    report.extend(['## '+title,'|算法|评分人数|小簇|大簇|轮廓系数 ↑|DBI ↓|CH ↑|秒|跨种子 ARI|','|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for r in table[table.cohort==key].itertuples():
        ari = '—' if pd.isna(r.ari) else f'{r.ari:.5f}'
        report.append(f'|{r.algorithm}|{r.silhouette_samples:.0f}|{r.small:.1f}|{r.large:.1f}|{r.silhouette:.6f}|{r.davies_bouldin:.4f}|{r.calinski_harabasz:.2f}|{r.seconds_mean:.4f}|{ari}|')
    report.append('')
report.append(f'备选共同客户上，seed=42 的 GMM 与备选 DBSCAN 分组之间的 ARI 为 {agreement:.6f}。')
(out/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
