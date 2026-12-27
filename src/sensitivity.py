"""Replay the vote counts in Fig. 3 and the sensitivity analyses in Figs. 4, S1 and S2.

Use after src/run_extra.py --rescore-local. All votes in a region use its saved
C calibration. Only the P10, P20 and P30 rows replace the K=8 cutoffs.
"""
import os
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from extra_metrics import QUANTILES, action, decide, pool, summarize


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_row(rows, region, series, label, percentile, per_seed):
    row = dict(region=region, series=series, label=label, calibration_percentile=percentile)
    for stat in ['mean','sd']:
        row['rmse_'+stat], row['mae_'+stat] = per_seed[stat]
        for key, name in [('adopt','adoption'),('harmful','harm_vs_0'),('harmful_fixed','harm_vs_F')]:
            value = per_seed[key][stat]
            row[name+'_pct_'+stat] = '' if value is None else 100*value
    rows.append(row)


def region_points(region, repo, rows, votes):
    path = repo/'extra_results'/region
    dest = path/'local_replay'/'sensitivity'
    raw = path/'sensitivity'
    inputs = dict(np.load(raw/'inputs.npz'))
    ref = read(dest/'results.json')
    plan = read(dest/'plan.json')
    k8 = ref['k8']['summary']
    q = plan['k8']['quantile']
    for k in (4,8,16):
        name = 'k'+str(k)
        append_row(rows,region,'K',k,plan[name]['quantile'],ref[name]['summary']['selected'])
    append_row(rows,region,'threshold','forced','',k8['forced'])
    cd = inputs['part']>=4
    d = inputs['part'][cd]==5
    test = inputs['part']==5
    trials = {p:{} for p in QUANTILES}
    bins, differences = [], []
    for seed in read(path/'spec.json')['seeds']:
        s = str(seed)
        z = np.load(raw/s/'predictions.npz')
        x,p = pool(inputs,z['paired'],8)
        y = z['y']
        scores = np.load(dest/s/'scores.npz')
        dec = np.load(dest/s/'decisions.npz')
        top = scores['k8_top']
        values = scores['k8_scores']
        for pct in QUANTILES:
            tau = np.minimum(np.percentile(values[~d],pct,axis=0),0.)
            archive, rep = decide(x,p,y,top,values,tau,8,{})
            trials[pct][s] = rep
            if pct == q:
                np.testing.assert_allclose(tau,plan['k8']['tau'][s])
                np.testing.assert_array_equal(archive['forecast'],dec['k8_forecast'])
                np.testing.assert_array_equal(action(top,values,tau,8),dec['k8_action'])
                count = (values[d]>=tau).sum(1)
                np.testing.assert_array_equal(np.where(count>=2,top[d],9),dec['k8_action'][d])
                e = p[test].astype(float)-y[test,None].astype(float)
                mse = np.square(e).mean(2)
                bins.extend(count)
                differences.extend(mse[np.arange(len(mse)),top[d]]-mse[:,9])
    for pct in QUANTILES:
        result = summarize(trials[pct])['summary']['selected']
        if pct == q:
            np.testing.assert_allclose(result['mean'],k8['selected']['mean'])
        append_row(rows,region,'threshold','P'+str(pct),pct,result)
    append_row(rows,region,'threshold','fixed','',k8['fixed'])
    counts, delta = np.array(bins), np.array(differences)
    for label, keep in [('fallback',counts<2),('adoption',counts>=2)]+[(str(i),counts==i) for i in range(6)]:
        votes.append(dict(region=region,votes=label,n=int(keep.sum()),
                          top_minus_F_MSE_1e5=1e5*delta[keep].mean() if keep.any() else '',
                          top_wins_pct=100*(delta[keep]<0).mean() if keep.any() else ''))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    cli.add_argument('--out',type=Path,default=Path('analysis/sensitivity.csv'))
    cli.add_argument('--regions',nargs='+',choices=['AU','CN','RO'],default=['AU','CN','RO'])
    args = cli.parse_args()
    curves, vote_bins = [], []
    for region in args.regions:
        region_points(region,args.root,curves,vote_bins)
    write(curves,args.out)
    write(vote_bins,args.out.with_name('figure3_votes.csv'))
