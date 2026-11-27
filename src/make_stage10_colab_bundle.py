"""Export required Stage 10 sources, train/validation arrays and provenance only."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
ROOT=Path(__file__).resolve().parents[1]
FILES=[
    'src/cnn_model.py','src/stage9_cnn.py','src/test_stage9_cnn.py',
    'src/hybrid_model.py','src/stage10_hybrid.py','src/test_stage10_hybrid.py','src/make_stage10_colab_bundle.py',
    'notebooks/stage10_jupyter.ipynb','notebooks/stage10_colab.ipynb','README_STAGE10.md',
    'data/processed/encoded/encoding_manifest.json','data/processed/encoded/verification_report.txt',
    'artifacts/hmm/fit_manifest.json','artifacts/hmm/classifier_indices.npy','artifacts/hmm/hmm_pool_indices.npy',
    'data/processed/hmm_features/feature_manifest.json','data/processed/hmm_features/train.npy','data/processed/hmm_features/validation.npy',
    'reports/stage8/evaluation/classifier_manifest.json','reports/stage8/evaluation/hmm_evaluation_report.txt',
    'reports/stage9/evaluation/cnn_selection.json','reports/stage9/evaluation/cnn_evaluation_report.txt',
    'artifacts/cnn/mutation/best.pt','artifacts/cnn/mutation/training_summary.json',
]+[f'data/processed/encoded/{split}/{key}.npy' for split in ('train','validation') for key in ('reference','alternate','labels','source_rows')]

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    out=a.output.expanduser().resolve(); tmp=out.with_suffix('.partial.zip')
    if out.exists() or tmp.exists(): raise FileExistsError('Back up previous bundle or partial bundle first')
    for name in FILES:
        if not (ROOT/name).is_file(): raise FileNotFoundError(ROOT/name)
    try:
        with ZipFile(tmp,'x',compression=ZIP_DEFLATED,compresslevel=1) as z:
            for name in FILES: print('Adding:',name,flush=True); z.write(ROOT/name,name)
        tmp.replace(out)
    finally: tmp.unlink(missing_ok=True)
    print(f'Bundle: {out} ({out.stat().st_size/1e6:.1f} MB)')
    print('Test arrays included: NO | FINAL EXPORT STATUS: PASS')
if __name__=='__main__': main()
