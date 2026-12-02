import tempfile
import unittest
from pathlib import Path
from scripts.stage140_release import CORE, UI, inventory, verify_inventory, blocked, verify_protocol
import json, hashlib

class ReleaseTests(unittest.TestCase):
    def test_safe_path_screening(self):
        for path in ('data/raw/a.fa','artifacts/a.pt','.streamlit/secrets.toml','foo.sqlite3-wal','.biotheme-backup-2026/app.py','reports/stage13/participant.csv'):
            self.assertTrue(blocked(path),path)
        for path in ('README.md','application/workspace.py','reports/stage11/final_model_comparison.csv','application/assets/molecular_atlas.svg'):
            self.assertFalse(blocked(path),path)
    def test_inventory_and_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for path in CORE+UI:
                p=root/path; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(path)
            m={'files':inventory(root,CORE+UI)}
            verify_inventory(root,m)
            (root/CORE[0]).write_text('changed')
            with self.assertRaises(RuntimeError): verify_inventory(root,m)
    def test_inventory_path_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError): verify_inventory(Path(d),{'files':[{'path':'../secret'}]})
    def test_protocol_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'reports/stage11'; p.mkdir(parents=True)
            (p/'frozen_protocol.json').write_text(json.dumps({'identity':{}}))
            (p/'final_evaluation_report.txt').write_text('FINAL STATUS: PASS\nProtocol SHA256: bad\n')
            with self.assertRaises(RuntimeError): verify_protocol(Path(d))

if __name__=='__main__': unittest.main()
