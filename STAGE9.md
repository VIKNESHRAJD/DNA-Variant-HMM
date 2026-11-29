# Stage 9 — Paired CNNs

Use the existing Stage 8 classifier pool and existing validation split. Test arrays are never read. No prior Python files need edits. NumPy, pandas, scikit-learn, matplotlib and PyTorch are required. The code works with channels-first float32 inputs and uses CPU encoding, CUDA/MPS/CPU model computation. For local installation, verify compatible wheels using `python -m pip install --only-binary=:all: torch` in the existing virtual environment; do not downgrade the environment if it fails. On Colab use its preinstalled CUDA-enabled PyTorch.

## Local commands (from project root)

```sh
python src/test_stage9_cnn.py
python src/stage9_cnn.py check --device auto
caffeinate -i python src/stage9_cnn.py train --model basic --device auto
caffeinate -i python src/stage9_cnn.py train --model mutation --device auto
caffeinate -i python src/stage9_cnn.py evaluate --device auto
```

Defaults: batch 256, max epochs 8, patience 3, learning rate .001, weight decay .0001, seed 42. To resume use the same arguments plus `--resume`. The most recent complete epoch (including optimizer and best model) is saved; partial epochs are repeated. If both models need a different batch size use that size for both. Existing checkpoints are protected; back up the model folder before starting a different configuration. The training script hashes its code and dataset provenance; do not change code during a run. Device/library changes may affect numerical results, so keep them consistent if possible. Use trusted local checkpoints only.

## Colab

```sh
python src/make_stage9_colab_bundle.py --output ~/Downloads/DNA-Variant-HMM_Stage9_Colab.zip
```

Upload this ZIP manually to the root of My Drive. Open `notebooks/stage9_cnn.ipynb` in Colab, select a GPU runtime, set `USE_COLAB = True` and execute cells. The notebook extracts the data to `/content/DNA-Variant-HMM` and writes checkpoints/reports to `/content/drive/MyDrive/DNA-Variant-HMM-stage9-run`. Do not run local and Colab training for the same experiment simultaneously. In a new runtime rerun setup and use the same training arguments; the notebook detects existing checkpoints. Keep Drive connected; interruption during a save may still cause data loss, so preserve backups of completed checkpoints. Export results with the last notebook cell and copy back to the Mac using the guide in chat. GPU allocation is not guaranteed.

## Outputs

`artifacts/cnn/{basic,mutation}/`: checkpoint.pt, best.pt, history.csv, training_summary.json, validation_scores.npz (scores plus source-row IDs). `reports/stage9/evaluation/`: all_validation_metrics.csv, model_comparison.csv, cnn_selection.json, cnn_evaluation_report.txt, history CSVs, learning curves, ROC/PR plots, confusion matrices. Keep data and model binaries out of Git. Use the validation-selected thresholds only for research; scores are not calibrated clinical probabilities. Stage 10 should use the identical classifier fitting pool and the 96-dimensional embedding. Test evaluation remains deferred to Stage 11.

## Verification

Synthetic test covers encoding, forward/backward, weighted loss, resumed training and evaluation without any test directory. Actual ClinVar metrics and accelerator compatibility are not established by this test.
