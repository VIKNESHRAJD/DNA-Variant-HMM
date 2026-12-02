"""Real local development-set prediction parity and performance; never reads test arrays."""
import argparse
import csv
import hashlib
import json
import math
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def need(ok,msg):
    if not ok: raise RuntimeError(msg)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''): h.update(part)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def checked(path,expected):
    need(sha(path)==expected,f'Checksum mismatch: {path}')
    return path


def digest_obj(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def calibrate(p,c): return float(expit(c['slope']*logit(np.clip(p,1e-7,1-1e-7))+c['intercept']))


def decode(x):
    need(x.shape==(201,) and np.all((x>=0)&(x<=3)),'Invalid encoded sequence')
    return ''.join('ACGT'[int(v)] for v in x)


def select_examples(root,engine,n):
    folder=root/'data/processed/encoded'; mp=checked(folder/'encoding_manifest.json',engine.identity['encoding_manifest_sha256']); manifest=read(mp)
    arrays={}
    for name in ('reference','alternate','source_rows'):
        meta=manifest['splits']['validation']['files'][name]
        arrays[name]=np.load(checked(folder/'validation'/f'{name}.npy',meta['sha256']),mmap_mode='r',allow_pickle=False)
    source=arrays['source_rows']; count=len(source)
    need(count>=n and arrays['reference'].shape==arrays['alternate'].shape==(count,201),'Unexpected validation array shape')
    cache=root/'artifacts/stage11/validation_scores/joint_hybrid.npz'; meta=read(cache.with_suffix('.json'))
    expected_identity=digest_obj({'identity':engine.identity,'split':'validation','protocol':None})
    need(meta['identity']==expected_identity,'Stage 11 validation cache identity mismatch')
    with np.load(checked(cache,meta['sha256']),allow_pickle=False) as f:
        need(np.array_equal(f['source_rows'],source),'Cache row alignment mismatch'); scores=f['scores'].copy()
    need(scores.shape==(count,) and np.isfinite(scores).all() and np.all((scores>=0)&(scores<=1)),'Invalid cached probabilities')
    # Alignment is verified independently by comparing source IDs and DNA windows.
    selected=np.sort(np.random.default_rng(42).choice(count,n,replace=False)); wanted=set(map(int,source[selected])); rows={}
    with (root/'data/processed/splits/validation.csv').open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            sid=int(row['source_row_index'])
            if sid in wanted:
                need(sid not in rows,'Duplicate selected source ID'); rows[sid]=row
                if len(rows)==n: break
    need(len(rows)==n,'Selected source IDs not found in validation CSV')
    cases=[]
    for ix in selected:
        row=rows[int(source[ix])]; ref=decode(arrays['reference'][ix]); alt=decode(arrays['alternate'][ix]); need(ref==row['reference_sequence'].upper() and alt==row['alternate_sequence'].upper(),'Encoded/CSV sequence mismatch')
        cases.append((row,ref,alt,float(scores[ix])))
    return cases


def timing(samples):
    return {'n':len(samples),'median_seconds':statistics.median(samples),'p95_seconds':float(np.percentile(samples,95)),'min_seconds':min(samples),'max_seconds':max(samples)}


def run(args):
    import torch
    from application.inference import GeneInsightEngine
    from application.genome_service import GenomeService
    from application.batch_service import predict_batch,make_record,summarize_results
    start=time.perf_counter(); engine=GeneInsightEngine(root=ROOT,device='cpu'); genome=GenomeService(); startup=time.perf_counter()-start
    try:
        cases=select_examples(ROOT,engine,args.samples); errors=[]; cal_errors=[]; mismatches=[]; records=[]; expected=[]
        times=[]; batch_times=[]; op='max_f1'; calibrator=engine.protocol['calibrators']['joint_hybrid']; thresholds=engine.protocol['thresholds']['joint_hybrid']
        def extract(case):
            row,ref,alt,_=case
            seq=genome.extract_sequences(row['vcf_chromosome'],row['vcf_position'],row['REF'],row['ALT'])
            need(seq['reference_sequence']==ref and seq['alternate_sequence']==alt,'GRCh38 window mismatch')
            return seq
        seq=extract(cases[0]); engine.predict(seq['reference_sequence'],seq['alternate_sequence']) # warm-up
        for case in cases:
            row,ref,alt,p=case; seq=extract(case); q=calibrate(p,calibrator)
            for operating in ('max_f1','recall_target'):
                result=engine.predict(ref,alt,operating_point=operating); err=abs(result['raw_score']-p); cerr=abs(result['calibrated_score']-q)
                errors.append(err); cal_errors.append(cerr)
                need(result['threshold']==thresholds[operating],'Frozen threshold mismatch')
                if result['predicted_label']!=int(q>=thresholds[operating]): mismatches.append({'source_row':int(row['source_row_index']),'operating_point':operating,'distance_to_threshold':abs(q-thresholds[operating])})
                if operating==op: expected.append(result)
            records.append(make_record(len(records)+2,[row['vcf_chromosome'],row['vcf_position'],row['REF'],row['ALT']]))
        # Time extraction + prediction separately from startup, verification, and UI/network overhead.
        for _ in range(args.repeats):
            for case in cases:
                t=time.perf_counter(); seq=extract(case); engine.predict(seq['reference_sequence'],seq['alternate_sequence']); times.append(time.perf_counter()-t)
            t=time.perf_counter(); batch=predict_batch(records,engine,genome,operating_point=op); batch_times.append(time.perf_counter()-t)
            need(summarize_results(batch)['successful']==len(records),'Unexpected rejected benchmark row')
            for a,b in zip(batch,expected):
                need(abs(a['raw_score']-b['raw_score'])<=1e-6 and abs(a['calibrated_score']-b['calibrated_score'])<=1e-6 and a['predicted_label']==b['predicted_label'],'Single/batch prediction mismatch')
        xai=None
        if args.xai:
            from application.explainability import explain_variant
            t=time.perf_counter(); _,ref,alt,_=cases[0]; e=explain_variant(engine,ref,alt,expected_prediction=expected[0]); xai={'seconds':time.perf_counter()-t,'completeness_ok':e['completeness_ok'],'diagnostics':e['diagnostics']}
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform=='darwin' else 1024)
        passed=max(errors)<=args.tolerance and max(cal_errors)<=args.cal_tolerance and not mismatches
        return {'status':'PASS' if passed else 'FAIL','split':'validation only','sample_count':len(cases),'seed':42,'repeats':args.repeats,'model':'joint_hybrid','model_sha256':engine.model_hash,'protocol_sha256':engine.protocol_hash,'raw_tolerance':args.tolerance,'calibrated_tolerance':args.cal_tolerance,'max_raw_absolute_error':max(errors),'max_calibrated_absolute_error':max(cal_errors),'classification_mismatches':mismatches,'startup_seconds':startup,'single':timing(times),'batch':{**timing(batch_times),'variants_per_batch':len(cases),'variants_per_second':len(cases)/statistics.median(batch_times)},'peak_process_rss_mib':peak,'xai':xai,'environment':{'python':platform.python_version(),'platform':platform.platform(),'machine':platform.machine(),'torch':str(torch.__version__),'device':'cpu'},'note':'Peak RSS includes all process activity, not just model memory. Synthetic unit and UI tests are separate. No test labels read; no fitting.'}
    finally: genome.close()


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--samples',type=int,default=30,choices=range(1,101),metavar='1–100'); p.add_argument('--repeats',type=int,default=3,choices=range(1,11)); p.add_argument('--tolerance',type=float,default=2e-4); p.add_argument('--cal-tolerance',type=float,default=2e-4); p.add_argument('--xai',action='store_true'); args=p.parse_args()
    need(math.isfinite(args.tolerance) and 0<args.tolerance<=.001 and math.isfinite(args.cal_tolerance) and 0<args.cal_tolerance<=.001,'Invalid numerical tolerance')
    path=ROOT/'artifacts/stage13/qa'; path.mkdir(parents=True,exist_ok=True); out=path/'verification.json'
    try: result=run(args)
    except Exception as e: result={'status':'ERROR','error':str(e),'split':'validation only'}
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); print(json.dumps(result,indent=2)); print(f'Report: {out}')
    return 0 if result['status']=='PASS' else 1

if __name__=='__main__': raise SystemExit(main())
