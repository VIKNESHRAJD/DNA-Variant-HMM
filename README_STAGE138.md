# GeneInsight AI — Step 138

This is an overlay for the existing DNA-Variant-HMM repository. It requires Steps 132–137 to have been installed successfully. It does not include or change model checkpoints, genome, datasets, original notebooks, report generator, SQLite or research reports.

## Install on Mac
Stop Streamlit (Control+C). In Terminal:

```bash
cd ~/DataScience/DNA-Variant-HMM
source .venv/bin/activate
python -m pip install 'streamlit>=1.42' plotly reportlab
mkdir -p .stage138-backup
cp app.py .stage138-backup/app.py
cp .streamlit/config.toml .stage138-backup/config.toml
unzip -o ~/Downloads/GeneInsight_Stage138.zip -d .
python -m unittest discover -s tests/ui -v
python -m streamlit run app.py
```

Open http://localhost:8501. In the Streamlit menu (top right), choose Settings then Theme for light/dark/system appearance. The theme config does not force a light background. The application uses native widgets and theme-aware CSS; small-screen browser rendering still needs manual verification.

The new entry point registers six callable pages with `st.navigation`. Streamlit ignores the old `pages/` directory for navigation; retain those files as rollback references. Shared UI resources use CPU, one cached engine/genome and an RLock. The application deploys `joint_hybrid` with original calibration, not the exploratory optimized blend. The performance dashboard loads only reports/stage11 and checks protocol hash, both operating points, model set, thresholds, CSV agreement and primary AP difference. Images are original saved PNGs; missing reports show a clear error. It does not independently reproduce held-out evaluation.

History remains local and unencrypted, shared across sessions; bind to localhost and use only public/demo variants. No production access controls. The last completed batch remains available to History until replaced, even if a different file is selected. Consent is requested for the particular save. The existing Step 137 PDF report remains numerical rather than embedding interactive graphs. No user feedback collection is implemented in this overlay; Step 139 will address UAT.

## Files
- app.py (complete replacement)
- .streamlit/config.toml (complete replacement)
- application/shared_ui.py (new)
- application/workspace.py (new, complete six pages)
- application/research_dashboard.py (new)
- tests/ui/test_research_dashboard.py (new, seven synthetic report tests)

## Rollback
Stop Streamlit; copy `.stage138-backup/app.py` and `.stage138-backup/config.toml` back to their original paths. Restart Streamlit. Existing service modules and old pages are unaffected. Do not overwrite your backup on repeat installation.

## Local acceptance checks
1. Overview and all sidebar pages open; internal navigation preserves session state.
2. Single: load development example, confirm public data, analyze, inspect scores and JSON.
3. Batch: download sample, upload, analyze, filter and export. Try a malformed row.
4. XAI: navigate from single prediction, inspect three contrasts and diagnostics, export.
5. Performance: confirm numbers exactly match the saved Stage 11 CSV; compare both operating points and review AP interval and original curves. Do not tune from held-out results.
6. History: save only with consent, export PDF, restart, check persistence, delete a demo entry.
7. Change light/dark appearance and shrink browser width; verify readability and keyboard navigation.
8. Run all prior unit tests and real development prediction parity tests from Steps 132/133.

This overlay was syntax checked and the seven report tests use synthetic fixtures. Streamlit is not installed in the build environment; actual UI rendering and checkpoint compatibility require your Mac. No actual model predictions or Stage 11 metric values are fabricated in the app.
