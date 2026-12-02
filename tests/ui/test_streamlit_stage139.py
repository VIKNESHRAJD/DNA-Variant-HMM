"""Streamlit AppTest: page-level synthetic smoke/interaction tests, not browser rendering."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from threading import RLock

ROOT=Path(__file__).resolve().parents[2]
HAS_STREAMLIT=importlib.util.find_spec('streamlit') is not None


def get_button(at,label):
    return next(w for w in at.button if w.label==label)


@unittest.skipUnless(HAS_STREAMLIT,'Streamlit not installed; run locally')
class TestStreamlitUI(unittest.TestCase):
    def page(self,name,module='application.workspace'):
        from streamlit.testing.v1 import AppTest
        at=AppTest.from_string(f'from {module} import {name}\n{name}()',default_timeout=30).run()
        self.assertFalse(at.exception, str(at.exception)); return at

    def test_overview_entrypoint(self):
        from streamlit.testing.v1 import AppTest
        at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
        self.assertFalse(at.exception,str(at.exception)); self.assertTrue(any('Decode the genome' in t.value for t in at.title))

    def test_single_requires_consent(self):
        at=self.page('single'); get_button(at,'Analyze variant').click().run()
        self.assertFalse(at.exception,str(at.exception)); self.assertTrue(any('Confirm' in e.value for e in at.error))

    def test_single_valid_synthetic_inference(self):
        # Explicit fake model and reference genome; does not access local datasets or checkpoints.
        class Genome:
            def extract_sequences(self,c,pos,r,a):
                if r==a: raise ValueError('REF and ALT must differ')
                return {'variant':{'chromosome':'chr1','position':int(pos),'reference':r,'alternate':a},'reference_sequence':'A'*201,'alternate_sequence':'A'*100+'G'+'A'*100}
        class Engine:
            def predict(self,r,a,operating_point):
                return {'classification':'Pathogenic','predicted_label':1,'raw_score':.8,'calibrated_score':.6,'threshold':.4,'mutation':'A>G','operating_point':operating_point,'model':'joint_hybrid','model_sha256':'synthetic','protocol_sha256':'synthetic','hmm_features':{'mock':.1},'hmm_details':{'benign':{'mutation_difference':-.1},'pathogenic':{'mutation_difference':.1}}}
        with patch('application.workspace.resources',return_value=(Engine(),Genome(),RLock())):
            at=self.page('single'); at.text_input(key='single_pos').set_value('101'); at.checkbox[0].check(); get_button(at,'Analyze variant').click().run()
            self.assertFalse(at.exception,str(at.exception)); self.assertEqual(at.session_state['result']['prediction']['raw_score'],.8)
            at.selectbox(key='single_alt').select('A'); get_button(at,'Analyze variant').click().run()
            self.assertFalse(at.exception,str(at.exception)); self.assertTrue(any('must differ' in e.value for e in at.error)); self.assertNotIn('result',at.session_state)

    def test_batch_empty_state(self):
        with patch('application.workspace.sample_csv',return_value=b'chromosome,position,REF,ALT\n'):
            at=self.page('batch'); self.assertTrue(any('scale' in t.value for t in at.title))

    def test_xai_requires_prediction(self):
        at=self.page('xai'); self.assertTrue(any('Analyze a single variant first' in i.value for i in at.info))

    def test_performance_missing_report(self):
        with patch('application.workspace.load_research',side_effect=FileNotFoundError('synthetic absent report')):
            at=self.page('performance'); self.assertTrue(any('unavailable or inconsistent' in e.value for e in at.error))

    def test_history_empty_temporary_database(self):
        from application.history import HistoryDatabase
        with tempfile.TemporaryDirectory() as td:
            with patch('application.history.HistoryDatabase',return_value=HistoryDatabase(Path(td)/'test.sqlite3')):
                at=self.page('history'); self.assertTrue(any('No saved records' in i.value for i in at.info))

    def test_uat_empty_and_consent_validation(self):
        from application.uat_service import UATDatabase
        with tempfile.TemporaryDirectory() as td:
            db=UATDatabase(Path(td)/'uat.sqlite3')
            with patch('application.uat_page.UATDatabase',return_value=db):
                at=self.page('usability','application.uat_page'); self.assertTrue(any('No completed usability' in i.value for i in at.info)); self.assertTrue(all(at.radio(key=f'uat_sus_{i}').value is None for i in range(1,11)))
                get_button(at,'Submit anonymous evaluation').click().run(); self.assertFalse(at.exception,str(at.exception)); self.assertTrue(any('Consent is required' in e.value for e in at.error)); self.assertEqual(db.records(),[])

    def test_uat_valid_synthetic_submission(self):
        from application.uat_service import UATDatabase,TASKS
        with tempfile.TemporaryDirectory() as td:
            db=UATDatabase(Path(td)/'uat.sqlite3')
            with patch('application.uat_page.UATDatabase',return_value=db):
                at=self.page('usability','application.uat_page'); at.checkbox(key='uat_consent').check()
                for key in TASKS: at.selectbox(key='uat_outcome_'+key).select('Not attempted')
                for i in range(1,11): at.radio(key=f'uat_sus_{i}').set_value(3)
                get_button(at,'Submit anonymous evaluation').click().run(); self.assertFalse(at.exception,str(at.exception)); self.assertEqual(len(db.records()),1); self.assertEqual(db.records()[0]['sus'],50)
