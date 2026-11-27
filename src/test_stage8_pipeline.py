"""End-to-end smoke test on a temporary synthetic dataset; never touches real files."""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import stage8_hmm as s
from threadpoolctl import threadpool_limits


def main():
    rng=np.random.default_rng(77)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        s.ENC=root/'encoded'; s.SPLIT=root/'splits'; s.MODEL=root/'artifacts/hmm'
        s.FEAT=root/'features'; s.REPORT=root/'reports/stage8'; s.STAGE7=root/'reports/stage7/evaluation'
        s.TOTAL=600; s.SAMPLE=12; s.ITERATIONS=2; s.RESTARTS=2; s.EM_BATCH=8; s.SCORE_BATCH=64
        s.SPLIT.mkdir(); s.ENC.mkdir(); s.REPORT.mkdir(parents=True)
        m={'total_records':600,'window_size':201,'centre_index':100,'nucleotide_mapping':dict(zip('ACGT',range(4))),
           'feature_names':[f'f{i}' for i in range(27)],'splits':{}}
        offset=0
        for split,n in [('train',400),('validation',100)]:
            folder=s.ENC/split; folder.mkdir()
            y=np.tile([0,1],n//2).astype(np.uint8)
            ref=rng.integers(0,4,(n,201),dtype=np.uint8)
            alt=ref.copy(); alt[:,100]=(alt[:,100]+1)%4
            source=np.arange(offset,offset+n,dtype=np.int64); offset+=n
            groups=np.repeat(np.arange(n//4),4)
            stat=rng.normal(size=(n,27)).astype(np.float32)
            stat[:,0]+=y*.3
            csv=s.SPLIT/f'{split}.csv'
            pd.DataFrame({'leakage_group_id':groups,'source_row_index':source,'label':y}).to_csv(csv,index=False)
            info={'records':n,'input_sha256':s.digest(csv),'files':{}}
            for key,a in [('reference',ref),('alternate',alt),('labels',y),('source_rows',source),('features',stat)]:
                p=folder/f'{key}.npy'; np.save(p,a,allow_pickle=False)
                info['files'][key]={'sha256':s.digest(p),'shape':list(a.shape),'dtype':str(a.dtype)}
            m['splits'][split]=info
        # Deliberately no test directory or arrays. Test processing would fail.
        (s.ENC/'verification_report.txt').write_text('FINAL STATUS: PASS\n')
        s.write_json(s.ENC/'encoding_manifest.json',m)
        with threadpool_limits(limits=2):
            manifest,h=s.setup(); s.fit_models(manifest,h); s.extract_features(manifest,h); s.classify(manifest,h)
        assert (s.REPORT/'evaluation/hmm_evaluation_report.txt').read_text().endswith('FINAL STATUS: PASS\n')
        assert not (s.FEAT/'test.npy').exists()
        assert len(pd.read_csv(s.REPORT/'evaluation/all_validation_metrics.csv'))==6
        print('SYNTHETIC END-TO-END STATUS: PASS')


if __name__=='__main__': main()
