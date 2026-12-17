from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from itertools import combinations

out = Path(__file__).resolve().parent
base = out.parent
root = base.parents[2]
sys.path.insert(0,str(root))
from experiments.group_metrics import evaluate_full

x = pd.read_csv(root/'results/formal/a_shared_baseline_v1/model_input.csv',
                index_col='CustomerID', float_precision='round_trip')
labels = pd.read_csv(base/'labels.csv',index_col='CustomerID')
assert x.index.is_unique and x.index.equals(labels.index) and x.shape==(4338,6)
manifest = json.loads((base/'manifest.json').read_text())
assert hashlib.sha256(x.to_numpy(dtype='float64').tobytes()).hexdigest()==manifest['matrix_sha256']
old = pd.read_csv(base/'summary.csv').set_index(['cohort','algorithm'])
keep = labels.dbscan_42.ne(-1)
assert keep.sum()==4306
keep.rename('included_in_experiment_2').to_csv(out/'cohort.csv')
metrics = ['silhouette','davies_bouldin','calinski_harabasz']
methods = ['kmeans','gmm','spectral','hierarchical','dbscan']
titles = ['K-means','GMM','谱聚类','Ward','DBSCAN']
for i,(cohort,mask) in enumerate([('native',keep|~keep),('main',keep)],1):
    rows,summary = [],[]
    for name in methods[:3+i]:
        ys = [labels.loc[mask,f'{name}_{s}'] for s in manifest['seeds']]
        if name in methods[3:]:
            assert all(y.equals(ys[0]) for y in ys)
            ys = [labels.loc[mask,name+'_42']]
        for seed,y in zip([42] if len(ys)==1 else manifest['seeds'],ys):
            assert set(y)=={0,1}
            small,large = sorted(y.value_counts())
            rows.append(dict(algorithm=name,seed=seed,small=small,large=large,
                             **evaluate_full(x.loc[mask].values,y.values)))
        scores = pd.DataFrame(rows[-len(ys):])[metrics]
        ref = old.loc[cohort,name]
        np.testing.assert_allclose(scores.mean(),ref[metrics].astype(float),rtol=0,atol=1e-8)
        ari = np.mean([adjusted_rand_score(a,b) for a,b in combinations(ys,2)]) if len(ys)>1 else None
        if ari is not None:
            assert abs(ari-ref.ari)<1e-10
        summary.append(dict(algorithm=name,n=mask.sum(),runs=len(ys),**scores.mean(),
                            **scores.std().add_suffix('_sd'),ari=ari,fit_call_seconds=ref.seconds_mean))
    pd.DataFrame(rows).to_csv(out/f'experiment_{i}_runs.csv',index=False)
    pd.DataFrame(summary).to_csv(out/f'experiment_{i}.csv',index=False)
    print(i,len(rows),'verified')
