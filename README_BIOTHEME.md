# GeneInsight AI — Molecular Observatory

A visual upgrade for the installed Stage 138 + 139 application. Dark is the project default; existing browser preferences may override it. The illustration is conceptual DNA and RNA artwork, not an actual sequence or molecular reconstruction. The application remains a DNA SNV predictor; it does not perform RNA analysis.

## Install on your Mac

Stop Streamlit with Control+C. Save `GeneInsight_BioTheme.zip` in Downloads.

```sh
cd ~/DataScience/DNA-Variant-HMM
source .venv/bin/activate
backup=".biotheme-backup-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$backup/application" "$backup/.streamlit" "$backup/tests/ui"
cp app.py "$backup/"
cp application/shared_ui.py application/workspace.py application/uat_page.py "$backup/application/"
cp .streamlit/config.toml "$backup/.streamlit/"
cp tests/ui/test_streamlit_stage139.py "$backup/tests/ui/"
unzip -o ~/Downloads/GeneInsight_BioTheme.zip -d .
python -m streamlit run app.py
```

Open http://localhost:8501. If your browser still shows light mode, use Streamlit's menu → Settings → Theme and select Dark or the configured custom theme. Restart the server after a TOML change.

## What's included

- `app.py`: seven-page navigation and new research branding; existing page URLs preserved.
- `.streamlit/config.toml`: explicit dark theme, unchanged local-only address and upload limit.
- `application/shared_ui.py`: common styling, DNA nucleotide rendering, branding, art; shared resources and original helper interfaces preserved.
- `application/workspace.py`: new editorial overview, six research shortcuts, redesigned headings; existing analysis logic preserved.
- `application/uat_page.py`: redesigned title; survey logic unchanged.
- `application/assets/molecular_atlas.svg`: original vector artwork (offline).
- `tests/ui/test_streamlit_stage139.py`: expected overview title updated; other assertions unchanged.

No model or database changes. No new dependency. No inference or test dataset is accessed during installation. No network fonts or external assets.

## Verification

```sh
python -m unittest discover -s tests/ui -v
```

The upgrade was syntax-checked, its TOML validated and the SVG rasterized successfully in the build environment. Streamlit was unavailable there, so run the browser/UI tests locally. Native UI widgets are retained; CSS targeting Streamlit test IDs can vary with framework versions. Check overview navigation, light/dark appearance, sequence colors, mobile-width layout, and the full analysis workflow. The existing dark mode uses local-only deployment. The app is not suitable for clinical or public multi-user deployment.

For rollback, stop the server and restore the backed-up files to their respective locations. The new SVG can remain unused.
