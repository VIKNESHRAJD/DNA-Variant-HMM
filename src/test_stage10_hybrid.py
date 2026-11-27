"""Tests real Stage 9 interfaces with synthetic data; no real dataset writes."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import numpy as np
import torch
import stage9_cnn as s9
from test_stage9_cnn import fixture
import stage10_hybrid as s
from hybrid_model import MODES


def add_hmm(root):
    enc=root/'data/processed/encoded'; feat=root/'data/processed/hmm_features'; feat.mkdir()
    meta=s.read_json(enc/'encoding_manifest.json'); fm={'encoding_manifest_sha256':s.sha(enc/'encoding_manifest.json'),'fit_manifest_sha256':s.sha(root/'artifacts/hmm/fit_manifest.json'),'feature_names':s.NAMES,'classifier_columns':s.USED,'splits':{},'test_processed':False}
    rng=np.random.default_rng(42)
    for split in ('train','validation'):
        n=meta['splits'][split]['records']; y=np.load(enc/split/'labels.npy'); a=np.zeros((n,6),np.float32)
        for j in (0,3):
            a[:,j]=rng.normal(-1.4,.1,n); a[:,j+2]=rng.normal(0,.3,n)+y*.2; a[:,j+1]=a[:,j]+a[:,j+2]/201
        path=feat/f'{split}.npy'; np.save(path,a)
        fm['splits'][split]=dict(rows=n,shape=[n,6],dtype='float32',sha256=s.sha(path),source_rows_sha256=meta['splits'][split]['files']['source_rows']['sha256'])
    s.write_json(feat/'feature_manifest.json',fm)
    p=root/'reports/stage8/evaluation/classifier_manifest.json'; c=s.read_json(p); c['feature_manifest_sha256']=s.sha(feat/'feature_manifest.json'); s.write_json(p,c)


def main():
    torch.set_num_threads(2); dev=torch.device('cpu')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td); fixture(root); add_hmm(root); base=s9.Data(root)
        for mode in ('basic','mutation'):
            s9.train(base,root,SimpleNamespace(model=mode,batch_size=12,epochs=1,patience=3,lr=.001,resume=False),dev)
        s9.evaluate(base,root,root,12,dev)
        data=s.Data(root); data.prepare(root,12,dev)
        expected=data.hmm['train'][data.indices][:,s.USED].astype(float).mean(axis=0)
        assert np.allclose(data.mean,expected)
        x,h,y=next(data.batches('train',12,dev,np.arange(12),False)); cached,_,_=next(data.batches('train',12,dev,np.arange(12),True))
        for mode in MODES:
            model=data.model(mode); model.eval()
            assert model.embedding(x).shape==(12,96)
            assert torch.allclose(model.embedding(x),cached,atol=1e-6)
            z=model(x,h); assert z.shape==(12,)
            if mode.endswith('_cnn'): assert torch.equal(z,model(x,h+100))
            else: assert not torch.allclose(z,model(x,h+100))
            z.sum().backward(); assert all((p.grad is None)==model.frozen for p in model.conv.parameters())
        print('[PASS] Normalization, cached embeddings, HMM masking, frozen/joint gradients')
        for mode in MODES:
            args=SimpleNamespace(model=mode,batch_size=12,epochs=2,patience=3,lr=.001,encoder_lr=.0001,resume=False)
            if mode=='frozen_hybrid':
                original=s9.atomic_save
                def interrupt(obj,path):
                    original(obj,path)
                    if path.name=='checkpoint.pt' and obj['epoch']==1: raise InterruptedError('synthetic interruption')
                s9.atomic_save=interrupt
                try: s.train(data,root,args,dev)
                except InterruptedError: pass
                else: raise AssertionError('Expected interruption')
                finally: s9.atomic_save=original
                args.resume=True
            s.train(data,root,args,dev)
            state=s9.read_checkpoint(root/'artifacts/hybrid'/mode/'best.pt')['state_dict']
            changed=any(not torch.equal(v,data.pretrained[k]) for k,v in state.items() if k.startswith('conv.'))
            assert changed != mode.startswith('frozen_')
        s.evaluate(data,root,12,dev)
        assert not (root/'data/processed/encoded/test').exists()
        selection=s.read_json(root/'reports/stage10/evaluation/hybrid_selection.json'); assert selection['test_evaluated'] is False
        assert len(selection['ablation_differences'])==4
        # Verify tampering fails closed.
        p=root/'data/processed/hmm_features/train.npy'; a=np.load(p); a[0,0]+=1; np.save(p,a)
        try: s.Data(root)
        except RuntimeError as e: assert 'Checksum mismatch' in str(e)
        else: raise AssertionError('Corrupted HMM array accepted')
        print('[PASS] Corrupted HMM input rejected')
    print('SYNTHETIC END-TO-END STATUS: PASS')

if __name__=='__main__': main()
