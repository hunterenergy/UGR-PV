"""Offline supplementary experiments for UGR-PV.

python -B src/run_extra.py --plan          # no model calls or output files
python -B src/run_extra.py --smoke         # tiny CPU models, disposable directory
python -B -u src/run_extra.py --run        # explicit GPU run, resumes completed work
python -B src/run_extra.py --verify        # offline replay of choices and D metrics
python -B src/run_extra.py --rescore-local # write local_replay for downstream analysis

Default output extra_results/<region>/<group>. inputs.npz stores issue features
in B,Bv,C,D order, dates as days since 1970. Each seed stores best adapters
and fusion weights, fitted policies, paired predictions (0 plain, 1..K items,
last fixed), C+D choices and 24h selected forecasts. In the
sensitivity group keep the first K items of 16 and the final fixed slot.
The 8-item predictor is shared by K=4/8/16 and by the scorer-only ablation.
A vote fallback still uses fixed numeric fusion. Adoption means use of a
specialist item, harm compares its daily MSE to plain or to fixed.
"""
import argparse
import gc
import os
from pathlib import Path
import sys
import tempfile
if '--run' not in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import torch
import run_ab as orig
from run_ab import (ROOT, SEEDS, arrays, tensors, write, read, guard, sha, check_files, collect)
from extra_data import REGIONS, prepare, expand, held_view
from extra_metrics import action, calibrate, decide, pool, region_summary, summarize
from extra_policy import fit_scores, VOTERS

HERE = Path(__file__).resolve().parent
FILES = ('run_extra.py','extra_model.py','extra_metrics.py','extra_data.py',
         'extra_policy.py')


def cases(group):
    if group == 'sensitivity':
        return dict(k4=4,k8=8,k16=16,no_state=8)
    if group.startswith('held_'):
        return dict(loso=8)
    return {group:8}


def groups(region):
    return ['sensitivity','no_moe','no_ia3']+['held_'+str(i+1) for i in range(len(REGIONS[region]))]


def fit_all(x, y, paired, seed, group, smoke):
    nb = int((x['part'] < 4).sum())
    pred, weights = {}, {}
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('highest')
        for key, k in cases(group).items():
            z, p = pool(x, paired, k)
            top, scores, weights[key] = fit_scores(z,p[:nb],y[:nb],seed,
                                                   no_state=key=='no_state',smoke=smoke)
            pred[key+'_top'], pred[key+'_scores'] = top, scores
    finally:
        torch.set_float32_matmul_precision(precision)
    return pred, weights


def plan_case(x, records, key, k):
    c = x['part']==4
    trials = {}
    for seed, r in records.items():
        _, p = pool(x, r['paired'], k)
        trials[seed] = (p[c], r['y'][c], r[key+'_top'][:c.sum()], r[key+'_scores'][:c.sum()])
    return calibrate(x['site'][c], trials, k)


def checkpoint(path, region, group, data, ii, seed, spec, smoke):
    import extra_model as m
    from ab_pool import online_ab
    variant = group if group in ('no_moe','no_ia3') else 'full'
    path.mkdir(exist_ok=True)
    file = path/'model.pt'
    slots = np.array([0,1,9])
    if not file.exists():
        model,training,state = m.train(data,seed,1 if smoke else 6,4 if smoke else 8,smoke,variant)
        anchor = online_ab(model,data,ii[:3],slots).cpu()
        del model
        write(file,dict(spec=spec, seed=seed, base='tiny' if smoke else orig.BASE,
                        variant=variant, training=training, anchor=anchor, weights=state))
        del state
    saved = tensors(file)
    if saved['spec']!=spec or saved['variant']!=variant or saved['seed']!=seed:
        raise ValueError('Incompatible forecaster')
    model = m.restore(saved['weights'],seed,smoke,variant)
    restored = online_ab(model,data,ii[:3],slots).cpu()
    torch.testing.assert_close(restored,saved['anchor'],atol=2e-6,rtol=1e-5)
    return model, saved['training']


def produce(folder, region, group, data, view, x, seed, smoke, spec):
    import extra_model as m
    ii = x['index']
    y = data.y[ii]
    model, training = checkpoint(folder,region,group,data,ii,seed,spec,smoke)
    if group=='sensitivity':
        first = m.forecast(model,data,ii,4 if smoke else 8)
        last = m.tail(model,view,ii,4 if smoke else 8)
        paired = np.concatenate((first[:,:9],last,first[:,9:]),1)
        if smoke:
            np.testing.assert_allclose(m.forecast(model,view,ii,4),paired,atol=2e-6,rtol=1e-5)
        np.testing.assert_array_equal(pool(x,paired,8)[1],first)
    else:
        paired = m.forecast(model,view,ii,4 if smoke else 8)
    del model
    gc.collect()
    if not smoke:
        torch.cuda.empty_cache()
    preds, policies = fit_all(x,y,paired,seed,group,smoke)
    write(folder/'policies.pt',dict(spec=spec,policies=policies))
    write(folder/'predictions.npz',dict(y=y,paired=paired,**preds))
    files = {k:sha(folder/k) for k in ('model.pt','policies.pt','predictions.npz')}
    write(folder/'cache.json',dict(spec=spec,training=training,files=files))


def matches(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a)==len(b) and all(matches(i,j) for i,j in zip(a,b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a-b)<1e-12
    return a==b


def same(path, value, verify):
    if verify:
        if path.suffix == '.npz':
            old = arrays(path)
            if set(old)!=set(value):
                raise ValueError('Missing decisions')
            for k,v in value.items():
                np.testing.assert_array_equal(old[k],v,err_msg=k)
        elif not matches(read(path),value):
            raise ValueError('Replay mismatch: '+str(path))
    else:
        write(path,value)


def evaluate(folder, group, x, records, verify):
    # Lock all C-only choices before scoring D. On replay require identical choices.
    plan = {key:plan_case(x,records,key,k) for key,k in cases(group).items()}
    same(folder/'plan.json',plan,verify)
    result = {key:{} for key in plan}
    cd = x['part']>=4
    for seed,r in records.items():
        archive = {name:x[name][cd] for name in ('site','day','part','index')}
        controls = {key[8:]:v for key,v in r.items() if key.startswith('control_')}
        for key,opts in plan.items():
            k = opts['k']
            z,p = pool(x,r['paired'],k)
            chosen,rep = decide(z,p,r['y'],r[key+'_top'],r[key+'_scores'],
                                opts['tau'][seed],k,controls)
            archive.update({key+'_'+name:v for name,v in chosen.items()})
            result[key][seed] = rep
        same(folder/seed/'decisions.npz',archive,verify)
    stats = {key:dict(quantile=plan[key]['quantile'], **summarize(trials))
             for key,trials in result.items()}
    same(folder/'results.json',stats,verify)
    return stats


def run_group(root, region, group, seeds, data, expanded, smoke, verify):
    folder = root/group
    if not verify:
        folder.mkdir(exist_ok=True)
        if group.startswith('held_'):
            data = held_view(data,region,int(group.split('_')[1]))
        view = expanded if group=='sensitivity' else data
        fields = collect({'standard':view},np.concatenate(view.parts[2:]))
        if not (folder/'inputs.npz').exists():
            write(folder/'inputs.npz',fields)
        else:
            same(folder/'inputs.npz',fields,True)
        metadata = dict(group=group,input_hash=sha(folder/'inputs.npz'),spec=sha(root/'spec.json'),
                        sizes=list(map(len,view.parts)),audit=getattr(view,'history_audit',
                        getattr(view,'retrieval_audit',{})))
        guard(folder/'data.json',metadata)
    metadata = read(folder/'data.json')
    if metadata['group']!=group or metadata['spec']!=sha(root/'spec.json'):
        raise ValueError('Group metadata mismatch')
    check_files(folder,{'inputs.npz':metadata['input_hash']})
    x = arrays(folder/'inputs.npz')
    records = {}
    for seed in seeds:
        path = folder/str(seed)
        spec = dict(seed=seed,region=region,group=group,inputs=sha(folder/'data.json'))
        if not verify and not (path/'cache.json').exists():
            print(region,group,'seed',seed,flush=True)
            produce(path,region,group,data,view,x,seed,smoke,spec)
        record = read(path/'cache.json')
        if record['spec']!=spec:
            raise ValueError('Wrong group or seed')
        check_files(path,record['files'])
        ck = tensors(path/'model.pt')
        fitted = tensors(path/'policies.pt')
        if (ck['spec']!=spec or fitted['spec']!=spec or ck['training']!=record['training']
                or set(fitted['policies'])!=set(cases(group))):
            raise ValueError('Invalid saved model')
        r = arrays(path/'predictions.npz')
        if r['y'].shape != (len(x['site']),24) or not np.isfinite(r['paired']).all():
            raise ValueError('Invalid paired data')
        if not verify:
            np.testing.assert_array_equal(r['y'],data.y[x['index']])
        if records:
            np.testing.assert_array_equal(r['y'],next(iter(records.values()))['y'])
        records[str(seed)] = r
    return evaluate(folder,group,x,records,verify)


def run_region(output, region, smoke=False, verify=False):
    root = output/region
    seeds = SEEDS[region][:1] if smoke else SEEDS[region]
    data = expanded = None
    if not verify:
        import sklearn, transformers
        from run_fusion import source_hashes
        versions = {lib.__name__:str(lib.__version__) for lib in (torch,np,sklearn,transformers)}
        core = orig.CORE+orig.POLICY+('risk_hour.py','risk_prior.py')
        code = {**orig.hashes(core),**{f:sha(HERE/f) for f in FILES}}
        guard(root/'spec.json',dict(region=region,seeds=seeds,smoke=smoke,
              versions=versions,code=code,sources=source_hashes(region),llama=orig.BASE,e5=orig.E5,
              voters=list(VOTERS),fallback='fixed',stations=list(REGIONS[region]),
              order=['RMSE','MAE'],rates='fractions'))
        data = prepare(region,smoke)
        expanded = expand(data,region)
    spec = read(root/'spec.json')
    if spec['seeds']!=seeds or spec['smoke']!=smoke or spec['region']!=region:
        raise ValueError('Unexpected experiment spec')
    table = {}
    for g in groups(region):
        table[g] = run_group(root,region,g,seeds,data,expanded,smoke,verify)
    summary = region_summary(REGIONS[region],table)
    same(root/'summary.json',summary,verify)
    print(region,'verified' if verify else 'completed',len(REGIONS[region]),'folds',flush=True)
    return summary


def rescore_local(root, r, smoke=False):
    """Refit every scoring head on CPU without overwriting trained forecasts."""
    import sklearn
    base = root/r
    spec = read(base/'spec.json')
    sets, changes = {}, []
    for g in groups(r):
        folder = base/g
        x = arrays(folder/'inputs.npz')
        records, weights, changed = {}, {}, False
        for seed in spec['seeds']:
            s = str(seed)
            record = arrays(folder/s/'predictions.npz')
            sc, policies = fit_all(x,record['y'],record['paired'],seed,g,smoke)
            if any(not np.array_equal(record[key],v) for key,v in sc.items()):
                changed = True
            records[s] = {**record,**sc}
            weights[s] = policies
        if changed:
            changes.append(g)
        dest = base/'local_replay'/g
        guard(dest/'spec.json',dict(original=sha(folder/'data.json'),torch=str(torch.__version__),
                                    sklearn=sklearn.__version__,numpy=np.__version__,
                                    source={s:sha(folder/s/'cache.json') for s in records},
                                    code={f:sha(HERE/f) for f in FILES}))
        for s,v in records.items():
            (dest/s).mkdir(exist_ok=True)
            write(dest/s/'policies.pt',weights[s])
            write(dest/s/'scores.npz',{k:a for k,a in v.items() if k.endswith(('_scores','_top'))})
            tensors(dest/s/'policies.pt')
            for k,a in arrays(dest/s/'scores.npz').items():
                np.testing.assert_array_equal(a,v[k])
        sets[g] = evaluate(dest,g,x,records,False)
        evaluate(dest,g,x,records,True)
    write(base/'local_replay'/'summary.json',dict(refit=list(sets), changed=changes,
                                                   **region_summary(REGIONS[r],sets)))
    print(r,'CPU parity checked, changed groups:',changes,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group()
    for key in ('plan','smoke','run','verify','rescore-local'):
        modes.add_argument('--'+key,action='store_true')
    parser.add_argument('--regions',nargs='+',choices=list(REGIONS),default=list(REGIONS))
    parser.add_argument('--output',type=Path,default=ROOT/'extra_results')
    a = parser.parse_args()
    if len(set(a.regions))!=len(a.regions):
        parser.error('Duplicate region')
    a.verify = a.verify or a.rescore_local
    if not (a.run or a.smoke or a.verify):
        for r in a.regions:
            print(r,REGIONS[r],SEEDS[r],groups(r),cases('sensitivity'))
        return
    if a.run and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error('--run requires a BF16 CUDA device')
    if not a.verify:
        import run_fusion
    torch.set_num_threads(1)
    if a.smoke:
        with tempfile.TemporaryDirectory(dir=a.output.parent,prefix='ugrpv_check_') as tmp:
            for r in a.regions:
                run_region(Path(tmp), r, smoke=True)
                run_region(Path(tmp), r, smoke=True, verify=True)
                rescore_local(Path(tmp),r,smoke=True)
        print('CPU test passed. No experimental results saved.')
        return
    if not a.verify:
        orig.validate_base()
        check_files(ROOT/'models',{'e5/model.safetensors':orig.E5})
    for r in a.regions:
        if not a.verify:
            run_region(a.output,r)
            gc.collect()
            torch.cuda.empty_cache()
        run_region(a.output,r,verify=True)
        if a.rescore_local:
            rescore_local(a.output,r)


if __name__=='__main__':
    main()
