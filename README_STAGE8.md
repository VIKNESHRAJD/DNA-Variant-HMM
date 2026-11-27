# Stage 8 — Categorical HMM

From the DNA-Variant-HMM project root, install the four Python files into `src/`. No existing source files need modification. The code assumes the Stage 5/6 schemas and manifest produced by the earlier stages.

```bash
source .venv/bin/activate
python -m py_compile src/hmm_core.py src/test_hmm_core.py src/stage8_hmm.py src/test_stage8_pipeline.py
python src/test_hmm_core.py
python src/test_stage8_pipeline.py
caffeinate -i python src/stage8_hmm.py fit
caffeinate -i python src/stage8_hmm.py features
caffeinate -i python src/stage8_hmm.py classify
cat reports/stage8/evaluation/hmm_evaluation_report.txt
```

Run one command at a time; stop on errors. The synthetic test uses a temporary directory, no project data. The production commands refuse to overwrite existing outputs. Keep `data/` and `artifacts/` out of Git. Reports and manifests may be committed.

Design: two reference-context HMMs, four latent states each, smoothed Baum–Welch, two random initializations, at most 12,000 windows per class. The HMM fitting pool is separated from classifier fitting by Stage 5 connected groups. The same classifier fitting pool is used for all three logistic classifiers. Test windows and labels are not loaded during Stage 8. The train feature array includes all train rows, but classifier fit uses only `artifacts/hmm/classifier_indices.npy`. Future supervised fusion should respect that split or implement cross-fitting. HMM feature columns 0,2,3,5 are used by the classifier; other columns are redundant by construction. Scores are not clinical probabilities.

Local checks: exact toy forward and posterior expected count tests, paired likelihood equivalence at all toy positions and centre of 201-base windows, EM objective test, invalid-input checks, and synthetic end-to-end test passed in the assistant's Python environment. No real ClinVar records or Mac performance were tested.
