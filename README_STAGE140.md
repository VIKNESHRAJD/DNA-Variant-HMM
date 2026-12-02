# GeneInsight AI — Stage 140 release and installation guide

This is an overlay for the existing Stage 139 + BioTheme project, not a standalone clone or an installer for the earlier stages. No models, data, SQLite files, source under `src/`, Streamlit UI or frozen protocol are replaced. The archive replaces only the root README; back it up first. All commands are from the project root, with the existing virtual environment activated.

## 1. Install the release overlay

Stop Streamlit (Control+C). Download `GeneInsight_Stage140.zip` into Downloads.

```bash
cd ~/DataScience/DNA-Variant-HMM
source .venv/bin/activate
backup=".stage140-backup-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$backup"
cp README.md requirements.txt .gitignore "$backup/"
unzip -o ~/Downloads/GeneInsight_Stage140.zip -d .
python -m pip check
python scripts/stage140_release.py snapshot
```

Keep the working environment rather than upgrading all packages. `deployment/requirements.txt` is a direct dependency list for the known research and application code; the existing root requirements are preserved because their exact content was not available. Review both lists and the earlier stage snapshots. Add `-r deployment/requirements.txt` to the root requirements if compatible (only once), or merge after reviewing version constraints. On a clean machine, recreate the same Python/OS architecture where practical, install the **reviewed private lock** generated on the original machine and run `pip check`; a lock from macOS may not install on Linux. Avoid changing a verified environment merely to satisfy a newer framework release. For a new environment without the original lock, installation from `deployment/requirements.txt` is only a starting point; verify all parity tests before accepting it. Never load untrusted pickle/joblib/checkpoint files. The snapshot may contain private direct URLs or local paths; do not publish it without review.

## 2. Preflight and launch

```bash
python scripts/stage140_release.py check --live --qa
python -m unittest discover -s tests/ui -v
python -m unittest discover -s tests/deployment -v
python scripts/stage139_verify.py --samples 30 --repeats 3 --xai
bash scripts/start_geneinsight.sh
```

Open http://127.0.0.1:8501. The launcher checks required files and frozen model/source hashes and forces loopback-only binding, CORS/XSRF protections and a 2 MiB upload limit. Dark styling remains in `.streamlit/config.toml`. If port 8501 is in use, stop the earlier server before restarting. The local live check also tests a single development example and verifies the performance report. The benchmark reads validation arrays only, never opens the test set; review any XAI completeness warning. The four new deployment tests supplement the 61 prior application tests, expected total 65 across two commands (assuming all files installed). The test logs in this archive are synthetic deployment tests only. No live checkpoint, genome or browser verification was possible in the build environment.

## 3. Safe faculty demo

Keep the app on 127.0.0.1; present on your Mac or use screen sharing. For supervised UAT one participant at a time can use public examples on the same machine. The history and UAT databases are shared across browser sessions, unencrypted, and have no multi-user isolation. Do not expose the existing app via a public tunnel, LAN bind, open firewall or direct cloud deployment. For a future remote app, design authentication, authorization and per-user data isolation, TLS, input/rate limits, secrets management, storage/retention controls, and administrator-only analytics; get institutional approval before participant testing. Do not upload patient data. A separate stateless read-only demo using approved public variants and aggregates is an alternative, not included here.

### Online options
- GitHub Pages: static portfolio only; it cannot run the Python inference server. Publish sanitized screenshots, project summary and methodology separately.
- Streamlit Community Cloud: GitHub integration for lightweight apps. A separate demonstration version must be designed with permitted model artifacts, memory/disk capacity, a supported Python version and no shared private databases. See https://docs.streamlit.io/deploy/streamlit-community-cloud and https://docs.streamlit.io/knowledge-base/deploy/resource-limits.
- Private VM: provision storage for full GRCh38 FASTA/index and approved checkpoints; run behind an authenticated HTTPS gateway with persistent protected storage, restrict users and separate sessions. This deployment is not production-ready as-is.

## 4. Reproducibility and artifacts

```bash
python scripts/stage140_release.py inventory --qa
python scripts/stage140_release.py verify-inventory artifacts/stage13/release/artifact_manifest.json
```

The inventory streams SHA-256 hashes (the full FASTA may take time). It lists the exact runtime files and optional QA inputs, not the full training/test dataset. It never opens held-out test arrays. The inventory records current FASTA bytes, not historical proof that the genome is the original download. Preserve the exact original ClinVar release date, source URLs, raw acquisition checksums, original environment snapshots, dataset split and encoding manifests, test-opened marker, all trained artifacts and reports in a separately protected offline/private backup. Do not regenerate the final test protocol. Copy inventoried paths to a trusted private backup preserving directory structure and verify the manifest at the destination with `python scripts/stage140_release.py verify-inventory artifacts/stage13/release/artifact_manifest.json --root /path/to/private-backup`. Restore the missing files to the same project-relative paths; the release overlay alone does not contain models or genome. Keep backups outside the public repository. Do not distribute artifacts until data-source terms, permissions and supervisor approval have been checked.

## 5. GitHub synchronization

Review and append `deployment/gitignore-additions.txt` to the existing `.gitignore` (do not replace custom entries). It does not remove previously tracked data. Check that history, UAT data, checkpoints and raw data are ignored. If the guard reports an already-tracked private path, stop and review; ignoring it does not erase existing Git history. Remove it from the index only with approval and assess whether history cleanup or secret rotation is necessary. The guard is a filename/worktree-size screening tool, not a complete secret scanner or inspection of historical commits.

```bash
git status --short
git remote -v
git branch --show-current
# Add the ignore rules only after reviewing them; run once:
cat deployment/gitignore-additions.txt >> .gitignore
git check-ignore -v artifacts/stage13/history.sqlite3 artifacts/stage13/usability.sqlite3 data/raw/reference/hg38.fa
# Explicitly stage reviewed source, tests, public docs and non-secret config.
git add README.md README_STAGE140.md .gitignore deployment/requirements.txt deployment/gitignore-additions.txt docs/FINAL_CHECKLIST.md scripts/stage140_release.py scripts/start_geneinsight.sh tests/deployment/test_stage140_release.py TEST_STAGE140.log
git add app.py .streamlit/config.toml application/*.py application/assets/molecular_atlas.svg scripts/stage139_verify.py tests/ui/*.py
# Review existing Stage 138/139 docs separately and stage only approved files.
git diff --cached --stat
git diff --cached --name-only
python scripts/stage140_release.py git-check
git commit -m "Complete GeneInsight AI: deployment, verification and research documentation"
# Push the actual current branch, after checking origin points to your repository.
git push -u origin "$(git branch --show-current)"
```

Do not commit unreviewed participant comments, prediction exports, notebooks containing secrets or raw data, private environment locks, screenshots of private data, or SQLite databases. Aggregate research outputs should only be shared after review. Check `git diff --cached` before committing. Do not blindly use `git add .`. GitHub rejects regular files larger than 100 MiB; a fresh clone does not contain ignored model data. Use GitHub release tags for approved source only; large models belong in separately controlled storage. See https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github. When local checks and approval are complete, optionally tag and push `v1.0.0` (check the name is not already used). Never include sensitive data in the release asset.

## 6. Final acceptance

Use `docs/FINAL_CHECKLIST.md`, record actual test results and completion dates, and keep private reports local. Use the prior UAT protocol and report template; collect consent and real user data before claiming usability outcomes. Software implementation completion does not imply successful final research evaluation or clinical readiness. No remote GitHub repository or local Mac files were modified by generating this overlay.
