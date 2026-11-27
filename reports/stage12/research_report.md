# DNA Variant Effect Prediction Using Deep Learning and HMM

## Abstract
This study evaluates local DNA sequence representations for binary ClinVar variant classification. The pipeline uses 201-base GRCh38 reference and alternate single-nucleotide variant windows, group-disjoint splits, statistical features, categorical HMMs and convolutional neural networks. The prespecified held-out comparison contrasts a fine-tuned CNN + HMM with a matched fine-tuned CNN control. On 230,849 test variants, the hybrid achieved AP 0.504368, ROC-AUC 0.835793, F1 0.493736 and MCC 0.418537. The paired group-bootstrap AP difference was +0.001727 (95% interval +0.000067 to +0.003481); positive interval excluding zero. These results concern association with ClinVar labels, not clinical diagnosis.

## Problem and objectives
Test whether probabilistic HMM sequence likelihoods add predictive information to a CNN trained on local reference/alternate DNA. Assess discrimination, calibration, frozen classification operating points and group-aware uncertainty; inspect model behaviour without test-driven tuning.

## Data and methods
- Total verified records: 1,535,029; training 1,075,022; validation 229,158; test 230,849. Test positive prevalence 0.125874.
- ClinVar benign/likely benign versus pathogenic/likely pathogenic SNVs; A/C/G/T encoding and variant centre index 100. Reference genome GRCh38. Confirm the exact ClinVar release date and accession from the original acquisition records before submission.
- Stage 5 groups shared gene annotations, allele identifiers, overlapping windows and exact sequences including reverse complements. Homology/aliases may remain unresolved.
- Baselines: statistical features, Logistic Regression, Random Forest, histogram gradient boosting and majority-class dummy. Two four-state HMMs estimate class-associated reference sequence likelihoods using Baum–Welch. CNNs encode paired reference/alternate sequence, with a 96-dimensional embedding and optional explicit mutation channels. Hybrid model concatenates four normalized HMM likelihood features to the CNN embedding.
- Matched CNN/hybrid fitting pool: 806,019 records; HMM fitting groups separate. Stage 7 used the full training split, so comparisons with later models are contextual.
- Stage 11 optimized a fixed blend on development data (hybrid weight 1.00), calibrated scores and selected thresholds before opening the held-out test. Validation was reused in earlier stages.
- Primary metric: raw Average Precision. Primary comparison: joint_hybrid vs joint_cnn. Bootstrap draws: 1,000; test groups: 2,461; largest group fraction: 0.021196. Intervals are conditional on trained weights and depend on group independence assumptions.

## Results (held-out test, maximum-F1 development thresholds)
| model | training_rows | average_precision | roc_auc | precision | recall | f1 | mcc | accuracy | balanced_accuracy | brier_calibrated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| joint_hybrid | 806019 | 0.504368 | 0.835793 | 0.479132 | 0.509257 | 0.493736 | 0.418537 | 0.868542 | 0.714768 | 0.083662 |
| optimized_hybrid_blend | 806019 | 0.504368 | 0.835793 | 0.479132 | 0.509257 | 0.493736 | 0.418537 | 0.868542 | 0.714768 | 0.083662 |
| joint_cnn | 806019 | 0.502640 | 0.835139 | 0.457583 | 0.537201 | 0.494206 | 0.416415 | 0.861589 | 0.722751 | 0.083861 |
| frozen_hybrid | 806019 | 0.497839 | 0.833635 | 0.486397 | 0.486062 | 0.486230 | 0.412276 | 0.870703 | 0.706077 | 0.084276 |
| frozen_cnn | 806019 | 0.496781 | 0.832990 | 0.455885 | 0.531145 | 0.490646 | 0.412437 | 0.861186 | 0.719929 | 0.084364 |
| mutation | 806019 | 0.486993 | 0.830298 | 0.443753 | 0.532556 | 0.484116 | 0.404249 | 0.857132 | 0.718213 | 0.085094 |
| basic | 806019 | 0.462977 | 0.818735 | 0.432845 | 0.501962 | 0.464848 | 0.382598 | 0.854520 | 0.703625 | 0.087218 |
| random_forest | 1075022 | 0.289546 | 0.726652 | 0.256701 | 0.534276 | 0.346784 | 0.234987 | 0.746644 | 0.655751 | 0.100871 |
| hist_gradient_boosting | 1075022 | 0.286656 | 0.729152 | 0.254968 | 0.544428 | 0.347292 | 0.235950 | 0.742407 | 0.657672 | 0.100935 |
| logistic_regression | 1075022 | 0.192640 | 0.632640 | 0.172075 | 0.666632 | 0.273542 | 0.135881 | 0.554302 | 0.602379 | 0.107663 |
| statistical_matched | 806019 | 0.191011 | 0.629500 | 0.168140 | 0.687315 | 0.270184 | 0.131180 | 0.532612 | 0.598825 | 0.107699 |
| statistical_plus_hmm | 806019 | 0.190836 | 0.630349 | 0.170789 | 0.660128 | 0.271369 | 0.131803 | 0.553786 | 0.599300 | 0.107671 |
| hmm_only | 806019 | 0.141402 | 0.544522 | 0.126354 | 0.986785 | 0.224024 | 0.011015 | 0.139511 | 0.502144 | 0.110009 |
| dummy | 1075022 | 0.125874 | 0.500000 | 0.125874 | 1.000000 | 0.223603 | 0.000000 | 0.125874 | 0.500000 | 0.110081 |

Primary hybrid confusion matrix: TN 185,704, FP 16,087, FN 14,260, TP 14,798. Threshold 0.31462579 on calibrated scores. Raw AP/ROC-AUC rank the original scores; confusion metrics use frozen calibrated thresholds.

Primary AP difference: +0.001727 (+0.1727 percentage points); 95% interval [+0.000067, +0.003481]. Interpretation: positive interval excluding zero. The optimized blend comparison is exploratory. No winner is newly selected from test performance.

## Explainability and error analysis
HMM matrices and GC emission summaries describe statistical states only; state labels are not aligned between the two HMMs. CNN filters are visualized as weights, not validated motifs. Integrated Gradients explains the **fine-tuned hybrid component**, not the optimized ensemble or calibrated probability, on 12 deterministically selected held-out cases across confusion categories. 12 cases meet the numerical completeness tolerance. DNA attribution contrasts REF/ALT against REF/REF while holding HMM values fixed; all DNA changes occur at the mutation position, so zero attribution elsewhere is by construction, not proof of irrelevance. A separate context contrast replaces shared flanks with uniform nucleotide channels while keeping central bases and mutation channels unchanged; it describes context sensitivity to a continuous neutral reference, not literal nucleotide edits. HMM attribution contrasts observed features against training-pool means while holding CNN embedding fixed. These three conditional contrasts do not sum to a joint decomposition. Interpolated inputs may not represent biological sequences. Subgroup mutation and GC-bin metrics are retrospective; small strata are flagged.

## Limitations and future research
ClinVar ascertainment and label uncertainty, sequence-only inputs, unresolved homology, class imbalance, model-seed variability, finite bootstrap groups, possible dataset shift, and nonclinical calibration limit interpretation. The data are not a representative population sample. The model does not replace variant interpretation guidelines, expert assessment or functional assays. Future model development based on these results requires a new independent test dataset.

## Reproducibility
Frozen protocol SHA-256: `c30ae29c1a5e1b57f96a82ad173b997c5c6566f4f827fbfe0677d1c38d6f27ea`. See Stage 5–11 reports, environment snapshots, model manifests and source code. The original dataset and model weights were not modified in this explanation stage.

## Sources to document before submission
ClinVar: https://www.ncbi.nlm.nih.gov/clinvar/ ; GRCh38: https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000001405.40/ . Add the exact release/version, access dates, institution-required citations and relevant verified literature. This is a generated research draft, not a literature review.
