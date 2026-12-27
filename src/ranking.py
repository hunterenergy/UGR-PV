"""Offline UGR-PV Table S4. Python src/ranking.py --root <UGR-PV> --out <results>.
Only reads cached windows and compact rank heads. NumPy + PyTorch CPU.
"""
from pathlib import Path
import argparse, json, csv, os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1')
import numpy as np
import torch
from ab_policy import _compact
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def read(path):
    return json.loads(path.read_text('utf-8-sig'))


def macro(loss, sites):
    means = np.stack([loss[sites == s].mean(0) for s in np.unique(sites)])
    means[:, 0] = np.sqrt(means[:, 0])
    return means.mean(0)


def interval_w(d, s):
    d = d.astype(int)-d.min()
    n = int(d.max())+1
    rng = np.random.default_rng(20261226)
    b = ((rng.integers(0, n, (2000, (n+6)//7))[:, :, None]+np.arange(7))%n).reshape(2000, -1)[:, :n]
    f = np.stack([np.bincount(row, minlength=n) for row in b])[:, d]
    w = np.zeros(f.shape)
    for site in np.unique(s):
        ix = s == site
        w[:, ix] = f[:, ix]/f[:, ix].sum(1, keepdims=True)
    return w/len(np.unique(s))


def mean_site(v, s):
    return np.mean([v[s==j].mean(0) for j in np.unique(s)], axis=0)


def stats(u, scores):
    n = len(u)
    top = scores.argmax(1)
    best = u[np.arange(n), top]
    i, j = np.triu_indices(8, k=1)
    ds = np.sign(scores[:, i]-scores[:, j])
    du = np.sign(u[:, i]-u[:, j])
    rank = 1+(u > best[:, None]).sum(1)+.5*((u == best[:, None]).sum(1)-1)
    return dict(concordance_pct=50*(1+(ds*du)[du != 0].mean()),
                top_hit_pct=100*(best==u.max(1)).mean(),
                rank=rank.mean(), pearson=np.corrcoef(u.ravel(), scores.ravel())[0, 1],
                sign_pct=100*((u>0)==(scores>0)).mean(),
                top_positive_pct=100*(best>0).mean())


@torch.no_grad()
def cached_rank(f, key, pol, cd):
    z = f.copy()
    if key == 'no_state':
        for a in ('weather', 'reference', 'state'):
            z[a] = np.broadcast_to(pol['constant_'+a].numpy(), f[a].shape)
        z['profiles'] = pol['constant_routes'].numpy()[f['routes']]
    feat = _compact(z)
    rank = pol['pair']
    mu, sd = [a.numpy() for a in rank['norm']]
    X = np.clip((feat-mu)/sd, -6, 6).astype('f')
    tensor = torch.from_numpy(X[cd])
    nn = torch.nn
    model = nn.Sequential(nn.Linear(X.shape[-1],32),nn.GELU(),nn.Dropout(0.),nn.Linear(32,1)).eval()
    vals = []
    for weights in rank['members']:
        model.load_state_dict(weights)
        arr = model(tensor).squeeze(-1).numpy()
        vals.append(arr-arr.mean(1, keepdims=True))
    return X.astype(float), np.stack(vals).mean(0)


def run(root, out):
    lib = read(root/'knowledge'/'knowledge.json')
    tables = {k: [] for k in ['diagnostics', 'labels_B', 'matched_text', 'figure2', 'ridge_C', 'summary']}
    for r in ['AU', 'CN', 'RO']:
        p = root/'extra_results'/r
        seeds = read(p/'spec.json')['seeds']
        for key in ['k8', 'no_state', 'no_moe', 'no_ia3']:
            group = 'sensitivity' if key in ('k8', 'no_state') else key
            raw, local = p/group, p/'local_replay'/group
            plan = read(local/'plan.json')[key]
            x = dict(np.load(raw/'inputs.npz'))
            t = x['part']
            B, cd = t<4, t>=4
            c, d, D = t[cd]==4, t[cd]==5, t==5
            sites, dates = x['site'][D], x['day'][D]
            f = {a:x[a] for a in ('state','reference','weather')}
            f.update({a:x['standard_'+a][:,:8] for a in ('profiles','routes','cues')})
            ok = f['routes'][D]==0
            cover = ok.any(1)
            sc = sites[cover]
            diffs, control = [], []
            rows = []
            for seed in seeds:
                z = np.load(raw/str(seed)/'predictions.npz')
                y = z['y'].astype(float)
                p10 = np.concatenate((z['paired'][:,:9], z['paired'][:,-1:]), 1).astype(float)
                e = p10-y[:,None]
                cost = np.square(e).mean(-1)
                losses = np.stack([cost,np.abs(e).mean(-1)], -1)
                v = np.load(local/str(seed)/'scores.npz')
                q = np.load(local/str(seed)/'decisions.npz')
                pol = torch.load(local/str(seed)/'policies.pt',weights_only=True,map_location='cpu')[key]
                X, scores = cached_rank(f, key, pol, cd)
                top = v[key+'_top'].astype(int)
                np.testing.assert_array_equal(scores.argmax(1)+1,top)
                vs = v[key+'_scores']
                tau = np.minimum(np.percentile(vs[c],plan['quantile'],axis=0),0.)
                np.testing.assert_allclose(tau,plan['tau'][str(seed)], atol=1e-9)
                votes = (vs>=tau).sum(1)
                actual = np.where(votes>=2,top,9)
                np.testing.assert_array_equal(q[key+'_action'],actual)
                np.testing.assert_array_equal(q[key+'_forecast'],p10[cd][np.arange(cd.sum()),actual])
                gain = cost[:,1:9].mean(1, keepdims=True)-cost[:,1:9]
                scale = max(np.sqrt(np.mean(gain[B]**2)), 1e-9)
                u = gain/scale
                L = losses[D]
                ix = np.arange(len(L))
                selected, forced = L[ix,actual[d]], L[ix,top[d]]
                oracle = L[ix, L[:,:,0].argmin(1)]
                delta = L[:,9,0]-forced[:,0]
                take = votes[d]>=2
                edge = np.isin(votes[d], [1,2])
                flipped = L[ix, np.where(take^edge, top[d],9)]
                rec = dict(region=r, policy=key, seed=seed, windows=len(L), **stats(u[D],scores[d]),
                           positive_F_pct=100*(delta>0).mean(),
                           vote_agreement_pct=100*(take==(delta>0)).mean(),
                           false_take_pct=100*(take&(delta<0)).mean(),
                           false_return_pct=100*(~take&(delta>0)).mean(),
                           marginal_votes_pct=100*edge.mean(),
                           flipped_delta_mse_1e5=1e5*mean_site(flipped[:,0]-selected[:,0],sites))
                for name, ll in zip(['selected','forced','oracle','flipped','fixed','base'],[selected,forced,oracle,flipped,L[:,9],L[:,0]]):
                    rec[name+'_rmse'],rec[name+'_mae'] = macro(ll,sites)
                if key == 'k8':
                    for what, g in [('relative_MSE',gain), ('standardized',u), ('gain_F', cost[:,9,None]-cost[:,1:9]), ('gain_0',cost[:,0,None]-cost[:,1:9])]:
                        vals = g[B]
                        a,b,h = np.percentile(vals, [5,50,95])
                        tables['labels_B'].append(dict(region=r,seed=seed,label=what,items=vals.size,mean=vals.mean(),
                              sd=vals.std(),p05=a,p50=b,p95=h,positive_pct=100*(vals>0).mean(),scale=scale))
                    # Same compact features and label as the learned ranker, within-window demeaning.
                    H = X-X.mean(1,keepdims=True)
                    A = H[B].reshape(-1,H.shape[-1])
                    beta = np.linalg.solve(A.T@A+np.eye(A.shape[1]), A.T@u[B].ravel())
                    lin = H[D]@beta
                    rec.update({'linear_'+k:v for k,v in stats(u[D],lin).items()})
                    rec['linear_rmse'],rec['linear_mae'] = macro(L[ix,1+lin.argmax(1)],sites)
                    # Independent score perturbations with scale fixed on C. Average losses before RMSE.
                    rng = np.random.default_rng(60130+seed)
                    noise = rng.normal(0,.5*scores[c].std(),(100,D.sum(),8))
                    noisy = 1+(scores[d]+noise).argmax(-1)
                    rec['noisy_rmse'],rec['noisy_mae'] = macro(L[ix,noisy].mean(0),sites)
                    rec['noisy_changed_pct'] = 100*(noisy!=top[d]).mean()
                    # The third gain vote is the archived daily ridge prediction.
                    first = losses[cd][np.arange(cd.sum()), top]
                    fixed = losses[cd,9]
                    for pct in (10,20,30):
                        th = min(0., np.percentile(vs[c,2],pct))
                        choice = vs[:,2]>=th
                        alt = np.where(choice[:,None],first,fixed)
                        cm = macro(alt[c],x['site'][cd][c])
                        cf = macro(first[c],x['site'][cd][c])
                        dm = macro(alt[d],sites)
                        control.append(dict(region=r,seed=seed,percentile=pct,threshold=th,C_rmse=cm[0],C_mae=cm[1],
                                   C_forced_rmse=cf[0],C_forced_mae=cf[1],D_rmse=dm[0],D_mae=dm[1],D_take_pct=100*choice[d].mean()))
                    # Compare one item at a time against F on identical numerical profiles.
                    np.testing.assert_array_equal(f['profiles'][D][ok], np.broadcast_to(f['reference'][D,None], f['profiles'][D].shape)[ok])
                    text = ((L[:,1:9]*ok[...,None]).sum(1)/ok.sum(1).clip(min=1)[:,None])[cover]
                    diffs.append(text-L[cover,9])
                    rec['matched_fixed_mse'] = mean_site(L[cover,9,0],sc)
                    if r == 'AU':
                        for dt in ['2014-03-12','2014-05-08']:
                            j, = np.where((sites==2)&(dates==np.datetime64(dt).astype(int)))[0]
                            k = int(x['standard_ids'][D][j,top[d][j]-1])
                            tables['figure2'].append(dict(region=r,site=2,date=dt,seed=seed,**lib[k],route=f['routes'][D][j,top[d][j]-1],
                                 predicted_u=scores[d][j,top[d][j]-1],u=u[D][j,top[d][j]-1],votes=votes[d][j],choice='item' if take[j] else 'F',F_minus_top_mse_1e5=1e5*delta[j],
                                 selected_gain_over_F_1e5=1e5*(L[j,9,0]-selected[j,0]),peak_ghi=x['weather'][D][j,:,8].max()))
                rows.append(rec)
            if key == 'k8':
                w = interval_w(dates[cover],sc)
                m = np.mean(diffs,0)
                mu = mean_site(m,sc)
                lo,hi = np.percentile(w@m,[2.5,97.5],axis=0)
                match = dict(region=r,covered=cover.sum(),windows=len(L),pairs_per_seed=ok.sum(),
                         pct_mse_change=100*mu[0]/np.mean([a['matched_fixed_mse'] for a in rows]))
                for j,(metric,fac) in enumerate([('MSE',1e5),('MAE',1e3)]):
                    match[metric+'_delta'] = mu[j]*fac
                    match[metric+'_lo'] = lo[j]*fac
                    match[metric+'_hi'] = hi[j]*fac
                tables['matched_text'].append(match)
                print(match,flush=True)
                for pp in (10,20,30):
                    g = [a for a in control if a['percentile']==pp]
                    objective = np.mean([1-np.mean([a['C_'+metric] for a in g])/np.mean([a['C_forced_'+metric] for a in g]) for metric in ('rmse','mae')])
                    for a in g:
                        a['C_objective'] = objective
                best = max(control,key=lambda a:a['C_objective'])['percentile']
                for row in rows:
                    a, = [h for h in control if h['seed']==row['seed'] and h['percentile']==best]
                    row.update(single_percentile=best,single_rmse=a['D_rmse'],single_mae=a['D_mae'],single_take_pct=a['D_take_pct'])
                for a in control:
                    a['chosen'] = int(a['percentile']==best)
                tables['ridge_C'].extend(control)
            tables['diagnostics'].extend(rows)
            summary = dict(region=r,policy=key,n_seeds=len(rows))
            summary.update({k:np.mean([a[k] for a in rows]) for k in rows[0] if k not in ('region','policy','seed')})
            print(r,key,summary['concordance_pct'],flush=True)
            tables['summary'].append(summary)
    out.mkdir(exist_ok=True, parents=True)
    for name,rows in tables.items():
        with (out/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as file:
            w = csv.DictWriter(file,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=Path('analysis/ranking'))
    args = ap.parse_args()
    run(args.root,args.out)
