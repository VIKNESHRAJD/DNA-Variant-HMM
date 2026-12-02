# Stage 139 — GeneInsight AI testing and user acceptance

This is an upgrade for the Stage 138 unified workspace. Install into the root of DNA-Variant-HMM; it replaces **only `app.py`**. All earlier services, datasets, Stage 11 reports, and checkpoints remain unchanged. Requires Stage 138 and Steps 132–137 already installed. Keep server bound to `127.0.0.1`. This is a local, single-user supervised study, not a public multi-user service.

## Setup on macOS

Stop Streamlit with Control+C; activate the existing environment.

```bash
cd ~/DataScience/DNA-Variant-HMM
source .venv/bin/activate
mkdir -p .stage139-backup
cp -n app.py .stage139-backup/app.py
unzip -o ~/Downloads/GeneInsight_Stage139.zip -d .
python -m pip install 'streamlit>=1.42' plotly reportlab
python -m unittest discover -s tests/ui -v
python scripts/stage139_verify.py --samples 30 --repeats 3 --xai
python -m streamlit run app.py
```

New tests: 12 UAT service + 4 verification helper + 9 AppTest tests. Expected full suite if all preceding 36 tests are present: 61 tests, **no skips on Mac**. AppTest exercises pages directly as callable functions with synthetic resources and includes the actual entry point's overview. It does not operate a real browser, verify CSS, upload/download bytes or guarantee navigation correctness; use the manual checklist. Test data and DBs are temporary. `TEST_STAGE139.log` records tests actually run in the build environment. On the Mac, record test output (including skips/errors) using `python -m unittest discover -s tests/ui -v 2>&1 | tee artifacts/stage13/qa/unit_tests.log` after `mkdir -p artifacts/stage13/qa`.

The real verification script hashes the validation manifest, arrays, cached scores and frozen protocol, checks cache identity and selected source-row IDs, reconstructs GRCh38 sequences, compares raw/calibrated scores at both frozen thresholds, checks single vs batch parity, and reports CPU startup, median/p95 latency and throughput. It does not read held-out test data or fit anything. Default tolerances are 0.0002 for raw and calibrated scores; a difference in classification is a failure even if a score is near a threshold. Investigate rather than relaxing tolerances. `--xai` adds one real explanation and completeness diagnostics. Numerical XAI completeness is reported separately from score parity; a failed completeness check is a warning requiring review. Output is `artifacts/stage13/qa/verification.json`; ERROR/FAIL is nonzero exit. Time excludes UI/network overhead; the sample is 30 deterministic development examples and timings vary by hardware, process load and cold/warm state. RSS is process-wide peak, not per-model allocation. No fabricated benchmark metrics are shipped.

## Manual user acceptance testing

Open `http://localhost:8501`. Run through all seven navigation pages. Test both native light and dark modes (dark mode still pending based on the previous checklist), a narrow browser window, tab/keyboard focus, zoom, chart labels/contrast, sidebar and back-navigation, actual upload/download, invalid variant warnings, history persistence and PDF readability. Use the supplied protocol in `UAT_PROTOCOL.md` for a supervised user study.

The Usability study page contains a task observer form and standard SUS items. Participant consent is required. Questions have no preselected answers; the task timer is manually recorded by an observer, not automatic instrumentation. Each submitted evaluation has a random withdrawal code. Feedback is stored only locally, in `artifacts/stage13/usability.sqlite3`. The analytics tab aggregates submitted responses, computes SUS and completion rates and offers private CSV exports. No demographic identifiers or genomic inputs are requested. Optional comments must not contain identifying information. The database is unencrypted and not access-controlled; **do not expose this server to the Internet or share it with untrusted remote users**. Use one supervised participant at a time; start the next participant with the reset button. A new browser session can submit again, so the facilitator must prevent duplicate participation. Deletion removes database rows, not previously exported files or backups.

## Git

Verify `git check-ignore -v artifacts/stage13/usability.sqlite3` after creating the database. Do not commit participant-level data, local SQLite databases, raw prediction reports or model artifacts. If necessary add `artifacts/stage13/` and `*.sqlite3*` to `.gitignore`. Commit only source and non-sensitive protocol/test documentation after checking `git diff --stat` and `git status`. You can share aggregate results after consent and institutional approval, with no individual comments or codes.

```bash
git add app.py application/uat_service.py application/uat_page.py scripts/stage139_verify.py tests/ui/test_uat_service.py tests/ui/test_stage139_verify.py tests/ui/test_streamlit_stage139.py README_STAGE139.md UAT_PROTOCOL.md UAT_REPORT_TEMPLATE.md
git diff --cached --stat
git commit -m "Complete Step 139: usability study and inference verification"
git push origin main
```
