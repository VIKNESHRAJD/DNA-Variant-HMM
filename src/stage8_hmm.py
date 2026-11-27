"""Stage 8: fit two HMMs, extract SNV likelihood features, compare classifiers.
Run from project root: python src/stage8_hmm.py {fit,features,classify}.
No test data are read in Stage 8.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import shutil
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, confusion_matrix, roc_curve)
from threadpoolctl import threadpool_limits

from hmm_core import initialize, fit, load_hmm, save_hmm, paired_loglik

ROOT = Path(__file__).resolve().parents[1]
ENC = ROOT / 'data/processed/encoded'
SPLIT = ROOT / 'data/processed/splits'
MODEL = ROOT / 'artifacts/hmm'
FEAT = ROOT / 'data/processed/hmm_features'
REPORT = ROOT / 'reports/stage8'
STAGE7 = ROOT / 'reports/stage7/evaluation'
SEED = 42
K = 4
SAMPLE = 12000
ITERATIONS = 12
RESTARTS = 2
EM_BATCH = 1024
SCORE_BATCH = 4096
POOL_TARGET = .25
SMOOTHING = 1.0
TOTAL = 1535029
WINDOW = 201
CENTRE = 100
NAMES = ['benign_ref_logp_per_base','benign_alt_logp_per_base','benign_delta_logp',
         'pathogenic_ref_logp_per_base','pathogenic_alt_logp_per_base','pathogenic_delta_logp']
USED = [0,2,3,5]
CLASSES = ['benign','pathogenic']
HEADS = ['statistical_matched','hmm_only','statistical_plus_hmm']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def checked(path, expected):
    if digest(path) != expected:
        raise RuntimeError(f'Checksum mismatch: {path}')
    return path


def require_pass(path):
    if 'FINAL STATUS: PASS' not in Path(path).read_text().splitlines():
        raise RuntimeError(f'Prior verification must pass: {path}')


def setup():
    require_pass(ENC / 'verification_report.txt')
    p = ENC / 'encoding_manifest.json'
    m = read_json(p)
    if (m['total_records'] != TOTAL or m['window_size'] != WINDOW or
            m['centre_index'] != CENTRE or m['nucleotide_mapping'] != dict(zip('ACGT',range(4))) or
            len(m['feature_names']) != 27):
        raise RuntimeError('Unexpected Stage 6 manifest')
    REPORT.mkdir(parents=True, exist_ok=True)
    return m, digest(p)


def array(m, split, key):
    if split not in ('train','validation'):
        raise ValueError('Stage 8 must not read test arrays')
    spec = m['splits'][split]['files'][key]
    p = checked(ENC / split / f'{key}.npy', spec['sha256'])
    a = np.load(p,mmap_mode='r',allow_pickle=False)
    if list(a.shape)!=spec['shape'] or str(a.dtype)!=spec['dtype']:
        raise RuntimeError(f'Array shape or dtype mismatch: {p}')
    if len(a)!=m['splits'][split]['records']:
        raise RuntimeError(f'Wrong row count: {p}')
    return a


def binary(y):
    if not np.array_equal(np.unique(y),[0,1]):
        raise RuntimeError('Expected both binary classes')
    return np.asarray(y)


def training_groups(m, y):
    p = checked(SPLIT/'train.csv',m['splits']['train']['input_sha256'])
    d = pd.read_csv(p,usecols=['leakage_group_id','source_row_index','label'],
                    dtype={'leakage_group_id':'int64','source_row_index':'int64','label':'int64'})
    source = array(m,'train','source_rows')
    if (len(d)!=len(y) or not np.array_equal(d['source_row_index'].to_numpy(),source) or
            not np.array_equal(d['label'].to_numpy(),y)):
        raise RuntimeError('CSV groups are not aligned to encoded train arrays')
    groups = d['leakage_group_id'].to_numpy()
    if np.any(groups<0): raise RuntimeError('Negative group ID')
    return groups


def choose_pools(groups,y):
    unique, inverse = np.unique(groups,return_inverse=True)
    inverse=inverse.ravel()
    if len(unique)<2: raise RuntimeError('Not enough independent training groups')
    counts=np.bincount(inverse)
    pos=np.bincount(inverse,weights=y)
    neg=counts-pos
    rng=np.random.default_rng(SEED)
    best=None; best_score=np.inf
    # Require enough class samples for HMM and classifier fitting.
    min_class = min(1000, SAMPLE)
    for _ in range(512):
        selected=rng.random(len(unique))<POOL_TARGET
        p,n=pos[selected].sum(),neg[selected].sum()
        if min(p,n,pos.sum()-p,neg.sum()-n)<min_class:
            continue
        score=(p/pos.sum()-POOL_TARGET)**2+(n/neg.sum()-POOL_TARGET)**2
        if score<best_score:
            best_score=score; best=selected.copy()
    if best is None:
        raise RuntimeError('No suitable group partition found; review training group sizes')
    mask=best[inverse]
    pool=np.flatnonzero(mask); head=np.flatnonzero(~mask)
    if np.intersect1d(groups[pool],groups[head]).size:
        raise RuntimeError('Internal group leakage')
    return pool,head


def refuse_existing(path):
    if path.exists():
        raise RuntimeError(f'Output already exists: {path}. Back it up before rerunning.')
    path.parent.mkdir(parents=True,exist_ok=True)


def fit_models(m,mhash):
    refuse_existing(MODEL)
    y=binary(array(m,'train','labels'))
    ref=array(m,'train','reference')
    groups=training_groups(m,y)
    pool,head=choose_pools(groups,y)
    rng=np.random.default_rng(SEED)
    candidates=[pool[y[pool]==c] for c in range(2)]
    # Equal number per class for comparable model capacity and fitting effort.
    sample_n=min(SAMPLE,*(len(x) for x in candidates))
    info={'encoding_manifest_sha256':mhash,'seed':SEED,'states':K,'window':WINDOW,
          'sample_per_class':sample_n,'max_iterations':ITERATIONS,'restarts':RESTARTS,
          'smoothing':SMOOTHING,'em_batch_size':EM_BATCH,'pool_target':POOL_TARGET,
          'hmm_pool_rows':len(pool),'classifier_pool_rows':len(head),
          'hmm_pool_class_counts':np.bincount(y[pool],minlength=2).tolist(),
          'classifier_pool_class_counts':np.bincount(y[head],minlength=2).tolist(),
          'shared_training_groups':0,'models':{},'files':{},
          'python':platform.python_version(),'numpy':np.__version__}
    print(f'HMM fitting pool: {len(pool):,}; classifier fitting pool: {len(head):,}')
    print(f'Balanced HMM sample per class: {sample_n:,}; shared groups: 0')
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as temp:
        out=Path(temp)/'hmm'; out.mkdir()
        np.save(out/'hmm_pool_indices.npy',pool,allow_pickle=False)
        np.save(out/'classifier_indices.npy',head,allow_pickle=False)
        for c,name in enumerate(CLASSES):
            idx=np.sort(rng.choice(candidates[c],size=sample_n,replace=False))
            np.save(out/f'{name}_fit_indices.npy',idx,allow_pickle=False)
            x=ref[idx]
            print(f'\nFITTING {name.upper()} HMM',flush=True)
            start=time.perf_counter(); best=None; best_obj=-np.inf; histories=[]
            for restart in range(RESTARTS):
                seed=SEED+100*c+restart
                print(f'Initialization {restart+1}/{RESTARTS} (seed {seed})',flush=True)
                h,history=fit(initialize(K,seed),x,iterations=ITERATIONS,
                              batch_size=EM_BATCH,smoothing=SMOOTHING)
                score=history[-1]['objective']
                histories.append({'seed':seed,'history':history})
                if score>best_obj:
                    best_obj=score; best=h; best_restart=restart
            save_hmm(out/f'{name}_hmm.npz',best)
            info['models'][name]={'best_restart':best_restart,'final_objective':best_obj,
                                  'seconds':time.perf_counter()-start,'restarts':histories,
                                  'pi':best.pi.tolist(),'A':best.A.tolist(),'B':best.B.tolist()}
            print(f'{name}: FIT PASS',flush=True)
        for p in sorted(out.iterdir()): info['files'][p.name]=digest(p)
        write_json(out/'fit_manifest.json',info)
        if MODEL.exists(): raise RuntimeError('Model output appeared during run')
        out.rename(MODEL)
    shutil.copy2(MODEL/'fit_manifest.json',REPORT/'fit_manifest.json')
    print('FINAL FIT STATUS: PASS')


def fit_info(mhash):
    p=MODEL/'fit_manifest.json'; info=read_json(p)
    if info['encoding_manifest_sha256']!=mhash or info['window']!=WINDOW:
        raise RuntimeError('HMM fit used a different source dataset')
    for name,sha in info['files'].items(): checked(MODEL/name,sha)
    return info,digest(p)


def extract_features(m,mhash):
    refuse_existing(FEAT)
    info,fit_hash=fit_info(mhash)
    models=[load_hmm(MODEL/f'{name}_hmm.npz') for name in CLASSES]
    manifest={'encoding_manifest_sha256':mhash,'fit_manifest_sha256':fit_hash,
              'feature_names':NAMES,'classifier_columns':USED,'splits':{},'test_processed':False}
    with tempfile.TemporaryDirectory(dir=FEAT.parent) as temp:
        out=Path(temp)/'hmm_features'; out.mkdir()
        for split in ('train','validation'):
            ref=array(m,split,'reference'); alt=array(m,split,'alternate')
            if ref.shape!=alt.shape or ref.shape!=(len(ref),WINDOW):
                raise RuntimeError('Invalid encoded DNA shapes')
            n=len(ref); target=out/f'{split}.npy'
            dest=np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,shape=(n,len(NAMES)))
            print(f'\nSCORING {split.upper()}: {n:,}',flush=True)
            for start in range(0,n,SCORE_BATCH):
                end=min(start+SCORE_BATCH,n)
                for j,h in enumerate(models):
                    r,a,d=paired_loglik(h,ref[start:end],alt[start:end],CENTRE)
                    if not np.allclose(a-r,d,atol=1e-10,rtol=0):
                        raise RuntimeError('Paired likelihood identity failed')
                    dest[start:end,3*j:3*j+3]=np.column_stack((r/WINDOW,a/WINDOW,d))
                if not np.isfinite(dest[start:end]).all(): raise RuntimeError('Nonfinite HMM features')
                if start==0 or end==n or (start//SCORE_BATCH)%16==0:
                    print(f'{split}: {end:,}/{n:,}',flush=True)
            dest.flush(); del dest
            # Preserve row alignment by recording the already-verified Stage 6 source index hash.
            array(m,split,'source_rows')
            manifest['splits'][split]={'rows':n,'shape':[n,len(NAMES)],'dtype':'float32',
                'sha256':digest(target),'source_rows_sha256':m['splits'][split]['files']['source_rows']['sha256']}
        write_json(out/'feature_manifest.json',manifest)
        if FEAT.exists(): raise RuntimeError('Feature output appeared during run')
        out.rename(FEAT)
    shutil.copy2(FEAT/'feature_manifest.json',REPORT/'feature_manifest.json')
    print('FINAL FEATURE STATUS: PASS')


def hmm_array(m,meta,split):
    s=meta['splits'][split]
    if s['source_rows_sha256']!=m['splits'][split]['files']['source_rows']['sha256']:
        raise RuntimeError('HMM feature row provenance mismatch')
    a=np.load(checked(FEAT/f'{split}.npy',s['sha256']),mmap_mode='r',allow_pickle=False)
    if a.shape!=(m['splits'][split]['records'],6) or a.dtype!=np.float32 or not np.isfinite(a).all():
        raise RuntimeError('Invalid HMM features')
    for j in (0,3):
        # Check identity after float32 storage (allow rounding error).
        if not np.allclose((a[:,j+1].astype(float)-a[:,j])*WINDOW,a[:,j+2],atol=6e-5,rtol=0):
            raise RuntimeError('Stored HMM likelihood identity failed')
    return a


def design(name,stat,hmm,idx=None):
    if idx is not None:
        stat=stat[idx] if name!='hmm_only' else None
        hmm=hmm[idx] if name!='statistical_matched' else None
    if name=='statistical_matched': return stat
    if name=='hmm_only': return hmm[:,USED]
    if name=='statistical_plus_hmm': return np.concatenate((stat,hmm[:,USED]),axis=1)
    raise ValueError(name)


def threshold(y,p):
    precision,recall,cut=precision_recall_curve(y,p)
    den=precision[:-1]+recall[:-1]
    f=np.divide(2*precision[:-1]*recall[:-1],den,out=np.zeros_like(den),where=den>0)
    candidates=np.flatnonzero(np.isclose(f,f.max(),rtol=0,atol=1e-12))
    return float(cut[candidates[np.argmin(np.abs(cut[candidates]-.5))]])


def metrics(y,p,t):
    pred=(p>=t).astype(np.uint8)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'threshold':float(t),'average_precision':float(average_precision_score(y,p)),
            'roc_auc':float(roc_auc_score(y,p)),'accuracy':float(accuracy_score(y,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'precision':float(precision_score(y,pred,zero_division=0)),
            'recall':float(recall_score(y,pred,zero_division=0)),
            'specificity':float(tn/(tn+fp)), 'f1':float(f1_score(y,pred,zero_division=0)),
            'mcc':float(matthews_corrcoef(y,pred)),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}


def plots(out,y,scores):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for kind in ('roc','pr'):
        fig,ax=plt.subplots(figsize=(8,6))
        for name,p in scores.items():
            if kind=='roc':
                x,v,_=roc_curve(y,p); ax.plot(x,v,label=f'{name} (AUC={roc_auc_score(y,p):.4f})')
            else:
                v,x,_=precision_recall_curve(y,p); ax.step(x,v,where='post',label=f'{name} (AP={average_precision_score(y,p):.4f})')
        if kind=='roc':
            ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False positive rate',ylabel='True positive rate')
        else:
            ax.axhline(y.mean(),linestyle='--',color='gray',label='Prevalence'); ax.set(xlabel='Recall',ylabel='Precision')
        ax.set_title('Stage 8 — validation only'); ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(out/f'{kind}_curves.png',dpi=180); plt.close(fig)


def classify(m,mhash):
    out_final=MODEL/'classifiers'; refuse_existing(out_final)
    report_final=REPORT/'evaluation'; refuse_existing(report_final)
    info,fit_hash=fit_info(mhash)
    meta_path=FEAT/'feature_manifest.json'; meta=read_json(meta_path)
    if (meta['encoding_manifest_sha256']!=mhash or meta['fit_manifest_sha256']!=fit_hash or
        meta['feature_names']!=NAMES or meta['classifier_columns']!=USED):
        raise RuntimeError('HMM feature manifest mismatch')
    y=binary(array(m,'train','labels')); v=binary(array(m,'validation','labels'))
    stat=array(m,'train','features'); vs=array(m,'validation','features')
    h=hmm_array(m,meta,'train'); vh=hmm_array(m,meta,'validation')
    if not np.isfinite(stat).all() or not np.isfinite(vs).all(): raise RuntimeError('Invalid statistical features')
    idx=np.load(MODEL/'classifier_indices.npy',allow_pickle=False)
    pool=np.load(MODEL/'hmm_pool_indices.npy',allow_pickle=False)
    for a in (idx,pool):
        if a.ndim!=1 or a.dtype.kind not in 'iu' or len(a)==0 or np.any(a<0) or np.any(a>=len(y)):
            raise RuntimeError('Invalid fitting indices')
    if not np.array_equal(np.sort(np.concatenate((idx,pool))),np.arange(len(y))):
        raise RuntimeError('Internal fitting pools must partition training rows exactly')
    groups=training_groups(m,y)
    if np.intersect1d(groups[idx],groups[pool]).size: raise RuntimeError('Internal fitting groups overlap')
    for c,name in enumerate(CLASSES):
        sample=np.load(MODEL/f'{name}_fit_indices.npy',allow_pickle=False)
        if (sample.ndim!=1 or len(sample)!=info['sample_per_class'] or len(np.unique(sample))!=len(sample)
            or not np.isin(sample,pool).all() or not np.all(y[sample]==c)):
            raise RuntimeError('HMM sample provenance mismatch')
    train_y=binary(y[idx]); results=[]; scores={}; saved={}
    with tempfile.TemporaryDirectory(dir=MODEL) as temp_model, tempfile.TemporaryDirectory(dir=REPORT) as temp_report:
        model_dir=Path(temp_model)/'classifiers'; model_dir.mkdir()
        rep=Path(temp_report)/'evaluation'; rep.mkdir()
        for name in HEADS:
            print(f'FITTING {name}: {len(idx):,} rows',flush=True)
            x=design(name,stat,h,idx); xv=design(name,vs,vh)
            clf=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,solver='lbfgs',
                max_iter=1000,class_weight='balanced',random_state=SEED))
            start=time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning)
                clf.fit(x,train_y)
            seconds=time.perf_counter()-start
            if not np.array_equal(clf.classes_,[0,1]): raise RuntimeError('Unexpected classifier class order')
            p=clf.predict_proba(xv)[:,1]
            if not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise RuntimeError('Invalid classifier predictions')
            cut=threshold(v,p); scores[name]=p
            for op,t in [('default',.5),('selected',cut)]:
                results.append({'model':name,'operating_point':op,'training_rows':len(idx),
                                'training_seconds':seconds,**metrics(v,p,t)})
            file=model_dir/f'{name}.joblib'; joblib.dump(clf,file,compress=3)
            names=(m['feature_names'] if name=='statistical_matched' else [NAMES[i] for i in USED] if name=='hmm_only'
                   else m['feature_names']+[NAMES[i] for i in USED])
            saved[name]={'sha256':digest(file),'threshold':cut,'feature_names':names}
            print(f'{name}: validation AP={average_precision_score(v,p):.6f}',flush=True)
            del x,xv,clf
        df=pd.DataFrame(results); df.to_csv(rep/'all_validation_metrics.csv',index=False)
        selected=df[df.operating_point=='selected'].sort_values(['average_precision','roc_auc','model'],ascending=[False,False,True])
        selected.to_csv(rep/'model_comparison.csv',index=False)
        ap=selected.set_index('model')['average_precision']
        diff=float(ap['statistical_plus_hmm']-ap['statistical_matched'])
        # Optional contextual comparison to full-training Stage 7 results, not a matched ablation.
        context='Stage 7 comparison not available or provenance not verified.'
        s7sel=STAGE7/'baseline_selection.json'; s7table=STAGE7/'model_comparison.csv'
        if s7sel.exists() and s7table.exists():
            s7=read_json(s7sel)
            if s7.get('encoding_manifest_sha256')==mhash and s7.get('evaluation_split')=='validation' and s7.get('test_evaluated') is False:
                prior=pd.read_csv(s7table)
                prior.to_csv(rep/'stage7_context.csv',index=False)
                context='Stage 7 full-training baselines copied for context only (different fitting sizes).'
        columns=['model','average_precision','roc_auc','accuracy','balanced_accuracy','precision','recall','f1','mcc','threshold']
        report='\n'.join(['DNA VARIANT HMM — STAGE 8 EVALUATION','='*60,
            f'HMM fitting pool: {len(pool):,}',f'Classifier fitting pool: {len(idx):,}',
            f'HMM samples per class: {info["sample_per_class"]:,}', 'Shared internal fitting groups: 0',
            f'Validation records: {len(v):,}',f'Validation prevalence: {v.mean():.6f}',
            'Primary metric: Average Precision','',selected[columns].to_string(index=False,float_format=lambda x:f'{x:.6f}'),'',
            f'AP difference (statistical + HMM minus matched statistical): {diff:+.6f}',
            f'Best matched model: {selected.iloc[0]["model"]}',context,
            'Thresholds selected on validation; scores are not clinically calibrated.',
            'Test dataset evaluated: NO','FINAL STATUS: PASS',''])
        (rep/'hmm_evaluation_report.txt').write_text(report)
        plots(rep,v,scores)
        model_meta={'encoding_manifest_sha256':mhash,'fit_manifest_sha256':fit_hash,
                    'feature_manifest_sha256':digest(meta_path),'classifier_training_rows':len(idx),
                    'sklearn_version':sklearn.__version__,'models':saved,'evaluation_split':'validation',
                    'primary_metric':'average_precision','test_evaluated':False,'matched_ap_difference':diff}
        write_json(model_dir/'classifier_manifest.json',model_meta)
        shutil.copy2(model_dir/'classifier_manifest.json',rep/'classifier_manifest.json')
        if out_final.exists() or report_final.exists(): raise RuntimeError('Output appeared during run')
        model_dir.rename(out_final); rep.rename(report_final)
    print('\n'+report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=['fit','features','classify'])
    args=p.parse_args()
    m,mhash=setup()
    print(f'STAGE 8 — {args.step.upper()} | Test data used: NO',flush=True)
    with threadpool_limits(limits=2):
        {'fit':fit_models,'features':extract_features,'classify':classify}[args.step](m,mhash)


if __name__=='__main__': main()
