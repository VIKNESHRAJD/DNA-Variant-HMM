"""Read-only preflight, private artifact inventory and staged-file safety check.
No training, network, or access to held-out test arrays. Run from an existing project.
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import subprocess
import sys
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
PRIVATE='artifacts/stage13/release'
R='reports/stage11/'
CORE=(
    'artifacts/cnn/mutation/best.pt','artifacts/hybrid/joint_hybrid/best.pt',
    'artifacts/hmm/fit_manifest.json','artifacts/hmm/benign_hmm.npz','artifacts/hmm/pathogenic_hmm.npz',
    'data/raw/reference/hg38.fa','data/raw/reference/hg38.fa.fai',
    'data/processed/splits/validation.csv',
    *(R+n for n in ('frozen_protocol.json','final_evaluation_report.txt','all_test_metrics.csv','final_model_comparison.csv','group_bootstrap_intervals.csv')),
    *('src/'+n for n in ('cnn_model.py','hybrid_model.py','hmm_core.py','stage9_cnn.py','stage10_hybrid.py')),
)
QA=('data/processed/encoded/encoding_manifest.json',
    *('data/processed/encoded/validation/'+n+'.npy' for n in ('reference','alternate','source_rows')),
    'artifacts/stage11/validation_scores/joint_hybrid.npz','artifacts/stage11/validation_scores/joint_hybrid.json')
UI=('app.py','.streamlit/config.toml','application/assets/molecular_atlas.svg',
    *('application/'+n+'.py' for n in ('inference','genome_service','batch_service','explainability','history','report_generator','shared_ui','workspace','research_dashboard','uat_service','uat_page')),
    'scripts/stage139_verify.py')
PACKAGES=('numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl','torch','pyfaidx','matplotlib','plotly','reportlab','streamlit','jupyterlab','ipykernel','pytest','requests','tqdm')


def need(condition,message):
    if not condition: raise RuntimeError(message)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def read(path): return json.loads(path.read_text(encoding='utf-8'))


def verify_hash(root, rel, expected):
    need(isinstance(expected,str) and len(expected)==64,f'Invalid expected hash: {rel}')
    need(sha(root/rel)==expected,f'Checksum mismatch: {rel}')


def verify_protocol(root):
    p=root/(R+'frozen_protocol.json'); protocol=read(p); identity=protocol['identity']
    lines=(root/(R+'final_evaluation_report.txt')).read_text().splitlines()
    digest=sha(p)
    need('FINAL STATUS: PASS' in lines and f'Protocol SHA256: {digest}' in lines,'Frozen protocol/final report mismatch')
    verify_hash(root,CORE[0],identity['model_hashes']['mutation'])
    verify_hash(root,CORE[1],identity['model_hashes']['joint_hybrid'])
    verify_hash(root,CORE[2],identity['fit_manifest_sha256'])
    manifest=read(root/CORE[2])
    for rel in CORE[3:5]: verify_hash(root,rel,manifest['files'][Path(rel).name])
    for name in ('cnn_model.py','hybrid_model.py','hmm_core.py','stage9_cnn.py','stage10_hybrid.py'):
        verify_hash(root,'src/'+name,identity['source_hashes'][name])
    return digest


def inventory(root, paths):
    rows=[]
    for rel in paths:
        path=root/rel
        need(path.is_file(),f'Missing artifact: {rel}')
        rows.append({'path':rel,'bytes':path.stat().st_size,'sha256':sha(path)})
    return rows


def verify_inventory(root, manifest):
    paths=[r['path'] for r in manifest['files']]
    allowed=set(CORE+QA+UI)
    need(len(paths)==len(set(paths)) and set(CORE+UI).issubset(paths) and set(paths).issubset(allowed),'Inventory paths invalid or incomplete')
    for r in manifest['files']:
        p=root/r['path']; need(p.is_file(),f'Missing: {r["path"]}')
        need(p.stat().st_size==r['bytes'],f'Size mismatch: {r["path"]}')
        verify_hash(root,r['path'],r['sha256'])


def blocked(rel):
    p=PurePosixPath(rel); low=rel.lower(); name=p.name.lower()
    return (p.parts[0] in ('data','artifacts','.venv') or low.startswith(('reports/stage13/','deployment/local/','.stage138-backup/','.stage139-backup/','.stage140-backup','.biotheme-backup'))
            or name.startswith('.env') or name in ('secrets.toml','kaggle.json','.ds_store')
            or '__pycache__' in p.parts or '.ipynb_checkpoints' in p.parts
            or '.sqlite' in name or name.endswith(('.db','.pt','.pth','.joblib','.npy','.npz','.fa','.fai','.fasta','.vcf','.vcf.gz','.pem','.key','.pyc')))


def git_names(root,*args):
    return [x.decode('utf-8','surrogateescape') for x in subprocess.check_output(['git',*args],cwd=root).split(b'\0') if x]


def git_check(root):
    # Includes already-tracked files, not just new files. Deleted staged paths are excluded.
    names=git_names(root,'ls-files','-z'); bad=[]
    for name in names:
        p=root/name
        if blocked(name): bad.append(name)
        elif p.is_file() and p.stat().st_size>=100*1024*1024: bad.append(name+' (>=100 MiB)')
    need(not bad,'Review tracked sensitive/large files before push:\n'+'\n'.join(bad))
    print('Tracked-file path/size screening: PASS (not a complete secret or history scanner).')


def check(root, live=False, qa=False):
    required=CORE+UI+(QA if qa else ())
    missing=[p for p in required if not (root/p).is_file()]
    need(not missing,'Missing required files:\n'+'\n'.join(missing))
    digest=verify_protocol(root)
    print('Frozen model/source checksums: PASS',digest)
    if live:
        sys.path.insert(0,str(root))
        from application.inference import GeneInsightEngine
        from application.genome_service import GenomeService
        from application.research_dashboard import load_research
        from application.shared_ui import sample_variants
        engine=GeneInsightEngine(root=root,device='cpu'); genome=GenomeService()
        try:
            seq=genome.extract_sequences(*sample_variants(1)[0]); pred=engine.predict(seq['reference_sequence'],seq['alternate_sequence'])
            need(0<=pred['calibrated_score']<=1,'Invalid live score'); load_research(root)
            print('Live development example + frozen dashboard: PASS')
        finally: genome.close()
    else: print('Live inference not run (use --live).')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    c=sub.add_parser('check'); c.add_argument('--live',action='store_true'); c.add_argument('--qa',action='store_true')
    i=sub.add_parser('inventory'); i.add_argument('--qa',action='store_true')
    v=sub.add_parser('verify-inventory'); v.add_argument('manifest',type=Path); v.add_argument('--root',type=Path,default=ROOT,help='Optional backup/restore root')
    sub.add_parser('snapshot'); sub.add_parser('git-check')
    a=parser.parse_args(); root=ROOT
    try:
        if a.command=='check': check(root,a.live,a.qa)
        elif a.command=='inventory':
            check(root,qa=a.qa)
            folder=root/PRIVATE; folder.mkdir(parents=True,exist_ok=True)
            target=folder/'artifact_manifest.json'
            data={'version':1,'created_utc':datetime.now(timezone.utc).isoformat(),'note':'Inventory of current files, not proof of original genome identity; excludes databases and held-out arrays.', 'files':inventory(root,CORE+UI+(QA if a.qa else ()))}
            with target.open('x',encoding='utf-8') as f: json.dump(data,f,indent=2)
            print('Inventory:',target)
        elif a.command=='verify-inventory': verify_inventory(a.root.resolve(),read(a.manifest)); print('Inventory verification: PASS')
        elif a.command=='snapshot':
            folder=root/PRIVATE; folder.mkdir(parents=True,exist_ok=True)
            target=folder/'environment.json'; freeze=folder/'requirements.lock.txt'
            versions={}
            for name in PACKAGES:
                try: versions[name]=md.version(name)
                except md.PackageNotFoundError: versions[name]=None
            need(not target.exists() and not freeze.exists(),'Snapshot already exists; archive it before creating a new one.')
            content=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
            with freeze.open('x') as f: f.write(content)
            with target.open('x') as f: json.dump({'python':platform.python_version(),'platform':platform.platform(),'machine':platform.machine(),'direct_packages':versions},f,indent=2)
            print('Private environment snapshot:',folder,'Review direct URLs/paths/credentials before sharing.')
        elif a.command=='git-check': git_check(root)
        return 0
    except Exception as exc:
        print('FAILED:',exc,file=sys.stderr); return 1

if __name__=='__main__': raise SystemExit(main())
