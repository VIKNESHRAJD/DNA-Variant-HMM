import tempfile
import unittest
import uuid
from pathlib import Path
from application.uat_service import UATDatabase,sus_score,summarize,TASKS,OUTCOMES,export_csv


def tasks(outcome='Unassisted success'):
    return {k:{'outcome':outcome,'seconds':None if outcome=='Not attempted' else 30,'errors':None if outcome=='Not attempted' else 0} for k in TASKS}


class TestUAT(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.db=UATDatabase(Path(self.tmp.name)/'uat.sqlite3'); self.code=str(uuid.uuid4())
    def save(self,**kw):
        args=dict(code=self.code,consent=True,profile='Other',answers=[3]*10,tasks=tasks(),comment=''); args.update(kw); return self.db.save(**args)
    def test_scores_extremes(self):
        self.assertEqual(sus_score([5,1]*5),100); self.assertEqual(sus_score([1,5]*5),0); self.assertEqual(sus_score([3]*10),50)
    def test_invalid_sus(self):
        for data in ([3]*9,[3]*9+[None],[3]*9+[True],[3]*9+[6]):
            with self.assertRaises(ValueError): sus_score(data)
    def test_consent_required(self):
        with self.assertRaises(ValueError): self.save(consent=False)
        self.assertEqual(self.db.records(),[])
    def test_task_validation(self):
        t=tasks(); t['T1']['seconds']=0
        with self.assertRaises(ValueError): self.save(tasks=t)
        with self.assertRaises(ValueError): self.save(tasks={})
    def test_unattempted(self):
        self.save(tasks=tasks('Not attempted')); a=summarize(self.db.records())['tasks'][0]
        self.assertIsNone(a['completion_rate']); self.assertEqual(a['not_attempted'],1)
    def test_duplicate_and_persistence(self):
        self.assertTrue(self.save()); self.assertFalse(self.save()); self.assertEqual(len(UATDatabase(self.db.path).records()),1)
    def test_outcomes_and_denominators(self):
        for o in OUTCOMES: self.save(code=str(uuid.uuid4()),tasks=tasks(o))
        a=summarize(self.db.records())['tasks'][0]; self.assertEqual(a['attempted'],3); self.assertAlmostEqual(a['completion_rate'],2/3); self.assertAlmostEqual(a['unassisted_rate'],1/3); self.assertEqual(a['median_success_seconds'],30)
    def test_empty_summary(self):
        self.assertIsNone(summarize([])['mean_sus']); self.assertEqual(summarize([])['n'],0)
    def test_withdrawal(self):
        self.save(); self.assertTrue(self.db.delete(self.code)); self.assertFalse(self.db.delete(self.code)); self.assertEqual(self.db.records(),[])
    def test_clear(self):
        self.save(); self.assertEqual(self.db.clear(),1); self.assertEqual(self.db.records(),[])
    def test_csv_escape(self):
        self.assertIn("'=1+1",export_csv([{'comment':'=1+1'}],['comment']).decode('utf-8-sig'))
    def test_comment_limit(self):
        with self.assertRaises(ValueError): self.save(comment='x'*501)
