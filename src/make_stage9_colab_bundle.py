"""Export only Stage 9 dependencies and train/validation data; never include test."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    'src/cnn_model.py', 'src/stage9_cnn.py', 'src/test_stage9_cnn.py',
    'src/make_stage9_colab_bundle.py', 'notebooks/stage9_cnn.ipynb', 'README_STAGE9.md',
    'data/processed/encoded/encoding_manifest.json', 'data/processed/encoded/verification_report.txt',
    'artifacts/hmm/fit_manifest.json', 'artifacts/hmm/classifier_indices.npy', 'artifacts/hmm/hmm_pool_indices.npy',
    'reports/stage8/evaluation/classifier_manifest.json', 'reports/stage8/evaluation/hmm_evaluation_report.txt',
] + [f'data/processed/encoded/{split}/{key}.npy' for split in ('train','validation')
     for key in ('reference','alternate','labels','source_rows')]


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    out=a.output.expanduser().resolve()
    if out.exists(): raise FileExistsError(out)
    for name in FILES:
        if not (ROOT/name).is_file(): raise FileNotFoundError(ROOT/name)
    tmp=out.with_suffix('.partial.zip')
    if tmp.exists(): raise FileExistsError(tmp)
    try:
        with ZipFile(tmp,'x',compression=ZIP_DEFLATED,compresslevel=1) as z:
            for name in FILES:
                print('Adding:',name,flush=True); z.write(ROOT/name,name)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    print(f'Bundle: {out} ({out.stat().st_size/1e6:.1f} MB)')
    print('Test arrays included: NO | FINAL EXPORT STATUS: PASS')

if __name__=='__main__': main()
