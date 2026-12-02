import hashlib,json,tempfile,unittest
from pathlib import Path
import pandas as pd
from application.research_dashboard import load_research, MODELS, METRICS, OPS

class Stage138ResearchTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name)
        self.folder=self.root/'reports/stage11'; self.folder.mkdir(parents=True)
        self.protocol={'model_order':sorted(MODELS),'thresholds':{m:{o:.4 for o in OPS} for m in MODELS},'blend_weight':.8}
        p=self.folder/'frozen_protocol.json'; p.write_text(json.dumps(self.protocol))
        h=hashlib.sha256(p.read_bytes()).hexdigest(); self.report=self.folder/'final_evaluation_report.txt'; self.report.write_text(f'Protocol SHA256: {h}\nFINAL STATUS: PASS\n')
        rows=[]
        for m in sorted(MODELS):
            for op in OPS:
                rows.append({'model':m,'operating_point':op,'threshold':.4,'training_rows':100,**{k:.5 for k in METRICS},'average_precision':.6 if m=='joint_hybrid' else .5})
        self.df=pd.DataFrame(rows); self.df.to_csv(self.folder/'all_test_metrics.csv',index=False); self.df[self.df.operating_point=='max_f1'].to_csv(self.folder/'final_model_comparison.csv',index=False)
        pd.DataFrame([{'estimand':'primary_hmm_gain','estimate':.1,'ci_low':-.02,'ci_high':.2,'replicates':1000,'groups':100}]).to_csv(self.folder/'group_bootstrap_intervals.csv',index=False)
    def tearDown(self): self.temp.cleanup()
    def test_valid(self): self.assertEqual(len(load_research(self.root)['metrics']),28)
    def test_missing_report(self):
        self.report.unlink()
        with self.assertRaises(FileNotFoundError): load_research(self.root)
    def test_protocol_mismatch(self):
        self.report.write_text('FINAL STATUS: PASS\n')
        with self.assertRaises(ValueError): load_research(self.root)
    def test_threshold_mismatch(self):
        self.df.loc[0,'threshold']=.7; self.df.to_csv(self.folder/'all_test_metrics.csv',index=False)
        with self.assertRaises(ValueError): load_research(self.root)
    def test_duplicate_model(self):
        self.df.loc[0,'model']=self.df.loc[2,'model']; self.df.to_csv(self.folder/'all_test_metrics.csv',index=False)
        with self.assertRaises(ValueError): load_research(self.root)
    def test_csv_disagreement(self):
        f=self.folder/'final_model_comparison.csv'; t=pd.read_csv(f); t.loc[0,'f1']=.99; t.to_csv(f,index=False)
        with self.assertRaises(ValueError): load_research(self.root)
    def test_gain_mismatch(self):
        f=self.folder/'group_bootstrap_intervals.csv'; t=pd.read_csv(f); t.loc[0,'estimate']=.9; t.to_csv(f,index=False)
        with self.assertRaises(ValueError): load_research(self.root)
if __name__=='__main__': unittest.main()
