"""Synthetic tests; creates temporary data only, never touches real project."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import stage9_cnn as s
from cnn_model import encode_pair, PairedCNN


def fixture(root):
    enc=root/'data/processed/encoded'; hmm=root/'artifacts/hmm'; report=root/'reports/stage8/evaluation'
    enc.mkdir(parents=True); hmm.mkdir(parents=True); report.mkdir(parents=True)
    rng=np.random.default_rng(42); m={'total_records':s.TOTAL,'window_size':201,'centre_index':100,'nucleotide_mapping':dict(zip('ACGT',range(4))),'splits':{}}
    for split,n,offset in [('train',48,0),('validation',20,48)]:
        p=enc/split; p.mkdir(); y=np.arange(n,dtype=np.uint8)%2
        r=rng.integers(0,4,(n,201),dtype=np.uint8); r[:,100]=0
        a=r.copy(); a[:,100]=1+y
        arrays={'reference':r,'alternate':a,'labels':y,'source_rows':np.arange(offset,offset+n,dtype=np.int64)}
        specs={}
        for key,x in arrays.items():
            path=p/f'{key}.npy'; np.save(path,x); specs[key]={'sha256':s.sha(path),'shape':list(x.shape),'dtype':str(x.dtype)}
        m['splits'][split]={'records':n,'files':specs}
    s.write_json(enc/'encoding_manifest.json',m); (enc/'verification_report.txt').write_text('FINAL STATUS: PASS\n')
    np.save(hmm/'classifier_indices.npy',np.arange(12,48)); np.save(hmm/'hmm_pool_indices.npy',np.arange(12))
    f={'encoding_manifest_sha256':s.sha(enc/'encoding_manifest.json'),'shared_training_groups':0,'classifier_pool_rows':36,'files':{p.name:s.sha(p) for p in hmm.glob('*.npy')}}
    s.write_json(hmm/'fit_manifest.json',f)
    s.write_json(report/'classifier_manifest.json',{'encoding_manifest_sha256':f['encoding_manifest_sha256'],'fit_manifest_sha256':s.sha(hmm/'fit_manifest.json'),'classifier_training_rows':36,'test_evaluated':False})
    (report/'hmm_evaluation_report.txt').write_text('FINAL STATUS: PASS\n')


def main():
    torch.set_num_threads(2)
    r=torch.zeros((2,201),dtype=torch.uint8); a=r.clone(); a[:,100]=2
    x=encode_pair(r,a,'mutation'); b=encode_pair(r,a,'basic')
    assert x.shape==(2,13,201) and b.shape==(2,8,201)
    assert torch.equal(x[:,:8],b) and torch.all(x[:,8,100]==-1) and torch.all(x[:,10,100]==1)
    assert torch.all(x[:,12].sum(dim=1)==1) and torch.all(x[:,12,100]==1)
    assert torch.all(x[:,8:12,:100]==0) and torch.all(x[:,8:12,101:]==0)
    for mode,t in [('basic',b),('mutation',x)]:
        model=PairedCNN(mode); assert model.embedding(t).shape==(2,96)
        logits=model(t); assert logits.shape==(2,)
        loss=s.loss_fn(logits,torch.tensor([0.,1.]),torch.tensor([.5,2.]))
        loss.backward(); assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print('[PASS] Encodings, embedding, logits, weighted loss and gradients')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td); fixture(root); data=s.Data(root); dev=torch.device('cpu')
        args=SimpleNamespace(model='basic',batch_size=12,epochs=2,patience=3,lr=.001,resume=False)
        original=s.atomic_save
        def interrupted(obj,path):
            original(obj,path)
            if path.name=='checkpoint.pt' and obj['epoch']==1: raise InterruptedError('synthetic interruption')
        s.atomic_save=interrupted
        try:
            s.train(data,root,args,dev)
        except InterruptedError: pass
        else: raise AssertionError('Expected interruption')
        finally: s.atomic_save=original
        args.resume=True; s.train(data,root,args,dev)
        assert s.read_checkpoint(root/'artifacts/cnn/basic/checkpoint.pt')['epoch']==2
        args.resume=False; args.model='mutation'; s.train(data,root,args,dev)
        s.evaluate(data,root,root,12,dev)
        assert 'FINAL STATUS: PASS' in (root/'reports/stage9/evaluation/cnn_evaluation_report.txt').read_text()
        assert not (root/'data/processed/encoded/test').exists()
        assert not s.read_json(root/'reports/stage9/evaluation/cnn_selection.json')['test_evaluated']
    print('SYNTHETIC END-TO-END STATUS: PASS')


if __name__=='__main__': main()
