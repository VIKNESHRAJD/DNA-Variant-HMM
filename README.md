# DNA Variant Effect Prediction Using Deep Learning and HMM

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Research](https://img.shields.io/badge/Domain-Bioinformatics-2563EB)
![Model](https://img.shields.io/badge/Architecture-CNN%20%2B%20HMM-6750A4)

An M.Sc. Data Science research project that investigates whether combining deep learning with probabilistic sequence modelling improves the prediction of human single-nucleotide variant pathogenicity.

**VIKNESHRAJ D** · M.Sc. Data Science · Department of Mathematics · SASTRA Deemed University

> Academic research only. This model predicts associations with ClinVar variant classifications. It is not a clinical diagnostic tool and does not estimate an individual's risk of developing a disease.


## GeneInsight AI — Molecular Observatory

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Research only](https://img.shields.io/badge/Research-only-0F766E)

> Decode the genome. Explore the intelligence behind genetic variation.

![Conceptual DNA and RNA molecular atlas](application/assets/molecular_atlas.svg)

*Conceptual artwork, not an actual molecular reconstruction. RNA is a design motif; predictions support DNA SNVs only.*

GeneInsight AI is the Stage 13 application layer of this research project. It uses the original fine-tuned `joint_hybrid` CNN–HMM, its frozen Stage 11 Platt calibrator and development-selected thresholds, with GRCh38 sequence extraction. The dark Molecular Observatory interface includes seven pages:

| Workspace | Function |
|---|---|
| Overview | Research atlas and navigation |
| Single variant | Verify GRCh38 REF/ALT and predict from paired 201-base windows |
| Batch analysis | CSV or site-only VCF, at most 500 records / 2 MiB; row-level rejection and export |
| Explainable AI | Three conditional Integrated Gradients contrasts and numerical verification |
| Model performance | Read the actual saved Stage 11 results for 14 configurations and both operating points |
| History & reports | Opt-in SQLite history, PDF/JSON/CSV downloads |
| Usability study | Consent-based task observation, SUS scoring and aggregate analytics |

### Run the existing application locally

```bash
cd ~/DataScience/DNA-Variant-HMM
source .venv/bin/activate
python -m pip check
python scripts/stage140_release.py check --live --qa
bash scripts/start_geneinsight.sh
```

Open http://127.0.0.1:8501. The default is dark; existing browser appearance preferences may override it. A fresh source clone requires the original trusted checkpoints, GRCh38 FASTA/index, validation examples and Stage 11 reports restored to their project-relative paths. See [the deployment guide](README_STAGE140.md) for the dependency list, private artifact inventory and reproducibility instructions. **No retraining is needed for deployment.**

### Application verification

```bash
python -m unittest discover -s tests/ui -v
python -m unittest discover -s tests/deployment -v
python scripts/stage139_verify.py --samples 30 --repeats 3 --xai
```

Local test completion, benchmark numbers, final held-out values and participant outcomes must be reported from the actual saved outputs, not inferred from synthetic fixtures. The new deployment tests verify the inventory, checksum mismatch handling and path screening. See [release checklist](docs/FINAL_CHECKLIST.md), [UAT protocol](UAT_PROTOCOL.md) and [UAT report template](UAT_REPORT_TEMPLATE.md).

### Safe demonstration

Use the app on localhost with public demonstration variants, or share your screen. Local SQLite history and usability storage are unencrypted and shared by all sessions; this is not a public multi-user service. A static GitHub Pages portfolio may present methodology and approved screenshots, but cannot execute Streamlit inference. Cloud deployment requires separate isolation and security work.

## Table of contents

- [GeneInsight AI — Molecular Observatory](#geneinsight-ai--molecular-observatory)
- [Project overview](#project-overview)
- [Problem statement and objectives](#problem-statement-and-objectives)
- [Dataset and preprocessing](#dataset-and-preprocessing)
- [System architecture](#system-architecture)
- [Model methodology](#model-methodology)
- [Experimental results](#experimental-results)
- [Final evaluation and explainability](#final-evaluation-and-explainability)
- [Project structure](#project-structure)
- [Installation and execution](#installation-and-execution)
- [Implementation roadmap](#implementation-roadmap)
- [Reproducibility](#reproducibility)
- [Applications and limitations](#applications-and-limitations)
- [Future work](#future-work)
- [References](#references)

## Project overview

Human DNA consists of four nucleotides: A, C, G and T. A single-nucleotide variant (SNV) occurs when one nucleotide differs from the reference genome. Some variants are harmless, while others can affect biological functions and contribute to disease.

The aim of this project is to classify a DNA variant into one of two groups:

| Label | ClinVar classification |
| --- | --- |
| `0` | Benign / Likely benign |
| `1` | Pathogenic / Likely pathogenic |

The model uses paired reference and alternate DNA sequences, each containing 201 nucleotides. A Convolutional Neural Network (CNN) extracts sequence representations, and two Hidden Markov Models (HMMs) estimate sequence likelihoods and mutation-related likelihood changes. The hybrid classifier combines these features to predict the variant class.

The project also includes traditional machine learning baselines, statistical analysis, leakage-aware dataset splitting, probability calibration, ablation experiments and Explainable AI (XAI).

## Problem statement and objectives

Experimental assessment of every genetic variant is difficult and time-consuming. Sequence-based prediction can help prioritize variants for further investigation. Existing approaches include statistical scores, sequence-based neural networks, protein-level predictors and methods using additional genomic annotations. However, the value of adding explicit HMM likelihood features to a compact mutation-aware CNN needs to be tested under a controlled evaluation protocol.

The research question is:

**Does the addition of HMM-derived probabilistic features improve pathogenicity prediction compared with a matched CNN-only model on gene-disjoint data?**

The objectives are to:

- Construct a verified SNV dataset using ClinVar and the GRCh38 reference genome.
- Reduce evaluation leakage through connected-group splitting rather than random row splitting.
- Establish statistical machine learning and HMM baselines.
- Develop basic and mutation-aware CNN models.
- Combine CNN embeddings with HMM likelihood features and measure their individual contributions.
- Evaluate discrimination, calibration, classification errors and group-aware statistical uncertainty.
- Interpret model predictions using Integrated Gradients and document the limitations.

The contribution is a controlled hybrid modelling experiment, not a claim that CNN–HMM fusion is entirely new or that it outperforms all existing variant predictors.

## Dataset and preprocessing

### Data sources

| Source | Purpose |
| --- | --- |
| [NCBI ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) | Allele identifiers, genomic coordinates and clinical significance labels |
| [ClinVar downloads](https://ftp.ncbi.nlm.nih.gov/pub/clinvar/) | Variant summary and VCF files |
| [UCSC hg38 downloads](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/) | GRCh38 reference genome FASTA |

The experiment is based on a specific downloaded ClinVar snapshot. Record its release date and original file checksums when reproducing the study; downloading the latest release may produce different counts and results.

### Data preparation results

| Processing stage | Number of records |
| --- | ---: |
| Initially valid labelled summary rows | 1,536,523 |
| Candidates after allele consistency checks | 1,535,573 |
| Usable VCF matches | 1,535,043 |
| Matched variants after coordinate verification | 1,535,031 |
| **Verified sequence pairs** | **1,535,029** |

The pipeline filters clinical labels, matches allele identifiers, excludes unsupported or inconsistent variants, verifies genomic coordinates, checks the reference nucleotide against GRCh38 and removes ambiguous DNA windows. The initial count refers to filtered labelled rows, not the full raw ClinVar archive.

### DNA sequence construction

For a variant at 1-based genomic position `P`, the zero-based centre is `c = P - 1`.

```python
reference_sequence = genome[c - 100 : c + 101]
alternate_sequence = reference_sequence[:100] + ALT + reference_sequence[101:]
```

```text
                    Mutation position (index 100)
                                 |
Reference: [100 upstream bases]  A  [100 downstream bases]
Alternate: [100 upstream bases]  G  [100 downstream bases]
                                 |
                              A -> G
```

Both sequences must be 201 bases long, contain only A/C/G/T and differ at exactly the centre. Windows are represented in reference-genome orientation. The example above illustrates an A-to-G SNV, not an actual model prediction.

### Leakage-aware splitting

Records sharing a gene annotation, allele identifier, overlapping genomic windows or identical sequence windows (including reverse complements) are linked into connected leakage groups. Each connected group is assigned to exactly one split.

| Split | Records | Target proportion |
| --- | ---: | ---: |
| Training | 1,075,022 | 70% |
| Validation | 229,158 | 15% |
| Held-out test | 230,849 | 15% |
| **Total** | **1,535,029** | **100%** |

The test count is derived from the verified total and recorded train/validation counts. Actual split sizes vary slightly from the targets because groups cannot be divided arbitrarily.

The training split is further separated into an HMM fitting pool (269,003 records) and a downstream classifier fitting pool (806,019 records). The HMM fitting pool is not reused for fitting the matched downstream classifiers. This design reduces leakage; it does not guarantee independence across all homologous genes or gene aliases.

## System architecture

```mermaid
flowchart TD
    A[ClinVar summary and VCF] --> C[Filter and match SNVs]
    B[GRCh38 reference genome] --> C
    C --> D[Verified REF and ALT windows]
    D --> E[Connected-group dataset splitting]
    E --> F[DNA encoding]
    F --> G[27 statistical features]
    F --> H[Two categorical HMMs]
    F --> I[Mutation-aware CNN]
    G --> J[Machine learning baselines]
    H --> K[Four HMM likelihood features]
    I --> L[96 CNN embedding features]
    K --> M[100-dimensional feature fusion]
    L --> M
    M --> N[Hybrid binary classifier]
    N --> O[Development selection and calibration]
    J --> O
    O --> P[Freeze model and threshold protocol]
    P --> Q[Held-out test evaluation]
    Q --> R[Group bootstrap and error analysis]
    Q --> S[Integrated Gradients and research reports]
```

The diagram represents the overall research workflow. Each model is trained only with its permitted fitting data; validation and held-out test groups are not used to update trained model weights.

## Model methodology

### 1. Statistical machine learning

The pipeline extracts 27 features from each DNA sequence pair:

- 12 ordered nucleotide substitution indicators and one transition indicator.
- Reference, alternate and difference in GC content for the full window and local 21-base window.
- One-hot representations of the left and right neighbouring nucleotides.

The baseline models are Dummy Classifier, Logistic Regression, Random Forest and Histogram Gradient Boosting. Gene names, variant identifiers and coordinates are not used as predictive features.

### 2. Hidden Markov Models

Two categorical HMMs are trained using reference windows associated with benign and pathogenic variants, respectively. Each HMM has four hidden states and four observable symbols (A, C, G, T).

The parameters of an HMM are:

$$
\lambda=(\pi,A,B)
$$

where $\pi$ is the initial state distribution, $A$ is the transition matrix and $B$ is the nucleotide emission matrix.

Baum–Welch (an Expectation-Maximization algorithm) estimates the parameters through the Forward–Backward algorithm. Forward inference then calculates the likelihood of each reference and alternate sequence. The HMM training configuration uses up to 12,000 windows per class, two random initializations, at most 12 EM iterations per initialization and a pseudocount of 1.

For either trained HMM, the mutation likelihood difference is:

$$
\Delta=\log P(S_{alt}\mid\lambda)-\log P(S_{ref}\mid\lambda)
$$

The four selected features are the benign and pathogenic HMM reference log-likelihoods per nucleotide and their respective mutation likelihood differences. They are standardized using only the downstream fitting pool before fusion. The latent states are statistical patterns, not verified biological structures such as exons or promoters.

The HMM-only and statistical-plus-HMM classifiers provide additional matched baselines.

### 3. Mutation-aware Convolutional Neural Network

The basic CNN uses eight input channels (four REF and four ALT). The mutation-aware CNN uses thirteen channels:

$$
X_{mut}=[X_{ref},X_{alt},X_{alt}-X_{ref},M]
$$

Here $M$ is the binary mutation-position mask. Integer-coded sequences are expanded into one-hot tensors batch by batch to reduce memory use.

| Layer | Configuration |
| --- | --- |
| Input | 13 channels × 201 positions |
| Convolution 1 | 24 filters, kernel size 7, ReLU |
| Convolution 2 | 32 filters, kernel size 5, dilation 2, ReLU |
| Feature pooling | Centre position, global mean and global maximum |
| CNN embedding | 96 features |
| Basic classification head | Dense 96 → 32 → 1, dropout 0.2 |

### 4. Hybrid CNN + HMM

```mermaid
flowchart LR
    A[REF and ALT DNA] --> B[Mutation-aware CNN]
    A --> C[Benign and pathogenic HMMs]
    B --> D[96 normalized CNN features]
    C --> E[4 standardized HMM features]
    D --> F[Concatenate 100 features]
    E --> F
    F --> G[Dense 64]
    G --> H[Dense 32]
    H --> I[Binary logit]
    I --> J[Calibrated score and frozen threshold]
```

The hybrid head concatenates the 96-dimensional CNN embedding and four HMM features. It uses dense layers of size 64 and 32, ReLU activations and dropout of 0.2, followed by one output logit.

Four matched experiments compare frozen and fine-tuned CNN encoders, with and without HMM features. CNN-only controls have the same head dimensions, but their four HMM inputs are zeroed. HMM parameters remain fixed in all four experiments.

| Training parameter | Configuration |
| --- | --- |
| Loss | Class-weighted binary cross-entropy with logits |
| Optimizer | AdamW |
| Batch size | 256 |
| Initial epoch budget | 8 |
| Early stopping patience | 3 |
| Hybrid head learning rate | 0.001 |
| CNN fine-tuning learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Gradient clipping | 5.0 |
| Random seed | 42 |
| Model selection metric | Validation Average Precision |

## Experimental results

### Stage 10 — Recorded validation performance

The following numbers are from the executed Stage 10 notebook, not the held-out test set. Threshold-dependent metrics use validation-selected operating points.

| Model | Average Precision | ROC-AUC | Accuracy | F1 | MCC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen CNN | 0.504956 | 0.831654 | 0.849218 | 0.494418 | 0.412364 |
| Frozen CNN + HMM | 0.505292 | 0.832282 | 0.853359 | 0.493656 | 0.412043 |
| Fine-tuned CNN | 0.511051 | 0.834390 | 0.857195 | 0.499472 | 0.419313 |
| **Fine-tuned CNN + HMM** | **0.512024** | **0.834527** | **0.859608** | **0.501116** | **0.421730** |

The fine-tuned hybrid achieved precision of **46.49%**, recall of **54.34%**, and balanced accuracy of **72.51%** at threshold 0.647263.

Average Precision (AP) is the primary metric because pathogenic variants form a minority of the dataset. The validation positive prevalence is approximately 12.98%, so the always-benign classifier achieves about 87.02% accuracy without identifying any pathogenic variants. This is why accuracy alone is not an appropriate basis for model selection.

### Validation confusion matrix

| Actual class | Predicted benign | Predicted pathogenic |
| --- | ---: | ---: |
| Benign | 180,828 | 18,595 |
| Pathogenic | 13,577 | 16,158 |

### Ablation study

| Comparison | AP improvement (percentage points) |
| --- | ---: |
| Frozen hybrid vs. frozen CNN | +0.0336 |
| Fine-tuned hybrid vs. fine-tuned CNN | +0.0973 |
| Fine-tuned hybrid vs. frozen hybrid | +0.6732 |
| Fine-tuned CNN vs. frozen CNN | +0.6095 |

The hybrid obtained the highest AP among these four validation experiments. The gain attributable to HMM features was small, and fine-tuning contributed a larger observed improvement. A positive validation difference does not establish statistical significance or clinical usefulness.

## Final evaluation and explainability

### Stage 11 — Frozen held-out evaluation

Stage 11 partitions the existing validation groups into model selection, calibration and threshold selection subsets. It searches a limited ensemble weight between the fine-tuned hybrid and statistical-plus-HMM model, applies Platt scaling and selects maximum-F1 and recall-target operating points. The protocol is frozen before opening the held-out test set.

The final evaluation is configured for 14 model configurations, including the dummy baseline and optimized blend. The primary hypothesis concerns the **matched fine-tuned hybrid vs. fine-tuned CNN**, not the optimized blend.

The paired group bootstrap uses 1,000 replicates to estimate a 95% confidence interval for the AP difference. Entire connected groups are resampled together. An interval containing zero indicates that the evidence of improvement is inconclusive. The interval is conditional on the trained models and does not capture variability across training seeds.

Final test results are not reproduced in this README because the executed final test report was not available for verification when this document was prepared. Consult the local outputs of Stage 11 before making final generalization claims:

- `reports/stage11/final_evaluation_report.txt`
- `reports/stage11/final_model_comparison.csv`
- `reports/stage11/group_bootstrap_intervals.csv`
- `reports/stage11/frozen_protocol.json`

### Stage 12 — Explainable AI

The Stage 12 notebook is designed to interpret the frozen fine-tuned hybrid and generate research documentation without further training or threshold changes.

It includes HMM transition/emission heatmaps, CNN filter visualizations, Integrated Gradients (IG), nucleotide-level and HMM-feature attributions, and subgroup error analysis. IG explanations distinguish mutation-specific effects from surrounding-context and HMM-feature contributions. Their values depend on the chosen baseline and do not demonstrate biological causation.

Expected output files include `reports/stage12/research_report.md`, `model_card.md`, `explanation_cases.csv`, `dna_position_attributions.csv`, `hmm_attributions.csv`, `error_strata.csv` and `final_status.txt`. Actual explanation results must be verified from the executed notebook.

## Project structure

The following is the intended project layout after installing the Stage 140 overlay on the previous stages. Local datasets, model binaries and some generated reports may be absent from a fresh Git clone.

```text
DNA-Variant-HMM/
├── app.py                       # Streamlit entry point
├── .streamlit/config.toml         # Dark theme / loopback configuration
├── application/                  # Inference, XAI, UI, history and UAT
├── scripts/                      # Benchmark and deployment helpers
├── tests/                        # UI and release tests
├── deployment/                   # Dependency list and ignore guidance
├── docs/FINAL_CHECKLIST.md
├── data/                         # Local data (not tracked)
│   ├── raw/
│   └── processed/
│       ├── splits/
│       ├── encoded/
│       ├── hmm_features/
│       └── stage10_embeddings/
├── src/
│   ├── explore_clinvar.py
│   ├── filter_clinvar.py
│   ├── audit_clinvar.py
│   ├── match_clinvar_alleles.py
│   ├── build_sequences.py
│   ├── split_dataset.py
│   ├── dna_encoding.py
│   ├── encode_dataset.py
│   ├── verify_encoded_dataset.py
│   ├── encoded_loader.py
│   ├── analyze_features.py
│   ├── train_baselines.py
│   ├── evaluate_baselines.py
│   ├── hmm_core.py
│   ├── stage8_hmm.py
│   ├── cnn_model.py
│   ├── stage9_cnn.py
│   ├── hybrid_model.py
│   ├── stage10_hybrid.py
│   └── test_*.py
├── notebooks/
│   ├── stage9_cnn.ipynb
│   ├── stage10_jupyter.ipynb
│   ├── stage10_colab.ipynb
│   ├── stage11_jupyter.ipynb
│   └── stage12_jupyter.ipynb
├── artifacts/                    # Local trained models and checkpoints
├── reports/                      # Metrics, manifests, figures and research reports
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and execution

### Environment setup

The recorded Stage 10 experiment was run on a MacBook Air M5 with 16 GB unified memory using Python 3.15.2, JupyterLab and PyTorch MPS acceleration. CPU and CUDA are supported by the training scripts where compatible PyTorch installations are available. Use the original environment snapshots for reproducibility; package compatibility varies across Python versions and platforms.

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install jupyterlab ipykernel
python -m ipykernel install --user --name dna-variant-hmm --display-name "Python (DNA-Variant-HMM)"
```

If the original virtual environment already exists, activate it instead of recreating it. Do not overwrite trained artifacts or the frozen protocol. A fresh clone alone is insufficient to run the later notebooks: restore or reproduce the required datasets, earlier stage manifests and model checkpoints first. Load only trusted local model binaries.

### Data preparation and baseline workflow

Download the intended ClinVar summary and GRCh38 VCF snapshot and the matching hg38 FASTA. Place them in the locations expected by the data preparation scripts (the reference FASTA is `data/raw/reference/hg38.fa`). Use the original Stage 1–7 instructions and inspect script configuration before a fresh run. The script sequence is:

```text
explore_clinvar.py -> filter_clinvar.py -> audit_clinvar.py
-> match_clinvar_alleles.py -> build_sequences.py
-> split_dataset.py -> encode_dataset.py -> verify_encoded_dataset.py
-> analyze_features.py -> train_baselines.py -> evaluate_baselines.py
```

After preparing and verifying the encoded arrays and baselines, the documented Stage 8 commands are:

```bash
python src/test_hmm_core.py
python src/test_stage8_pipeline.py
python src/stage8_hmm.py fit
python src/stage8_hmm.py features
python src/stage8_hmm.py classify
```

Run these only if Stage 8 outputs do not already exist. The production commands protect existing outputs.

### Notebook-first workflow

Launch JupyterLab from the project root:

```bash
source .venv/bin/activate
jupyter lab
```

Open the relevant notebook using the project kernel, then choose **Run → Run All Cells**.

| Order | Notebook | Purpose |
| --- | --- | --- |
| 1 | `notebooks/stage9_cnn.ipynb` | Basic and mutation-aware CNN training |
| 2 | `notebooks/stage10_jupyter.ipynb` | Hybrid fusion and matched ablation experiments |
| 3 | `notebooks/stage11_jupyter.ipynb` | Development optimization, calibration and frozen held-out evaluation |
| 4 | `notebooks/stage12_jupyter.ipynb` | Explainability, error analysis and research reporting |

Stage 11 requires explicit approval before the final test is opened. Review the frozen protocol and enter `OPEN FINAL TEST` only when model development is complete. Never delete the protocol or test-opened marker to tune on the same held-out results. Stage 12 performs retrospective analysis only. For an existing completed experiment, do not repeat training; preserve and reuse its checkpoints and reports.

## Implementation roadmap

| Stage | Research activity |
| ---: | --- |
| 1 | Project and environment setup |
| 2 | Data collection |
| 3 | Data cleaning and label auditing |
| 4 | ClinVar matching and sequence verification |
| 5 | Leakage-aware dataset splitting |
| 6 | Sequence encoding and feature engineering |
| 7 | Statistical analysis and machine learning baselines |
| 8 | Categorical HMM modelling |
| 9 | Deep learning CNN models |
| 10 | Hybrid CNN–HMM fusion and matched ablation |
| 11 | Model optimization, calibration and final evaluation |
| 12 | Explainable AI and research documentation |
| 13 | GeneInsight AI application, QA, UAT and local deployment |

The project includes thirteen implementation stages; Stage 13 adds an application and deployment tooling. Local software acceptance and real-user evaluation remain to be verified. Stage 10 has recorded full-data validation outputs; Stage 11 completion was reported by the project author, while the final test and Stage 12 results require independent verification from the local reports.

## Reproducibility

The research workflow includes deterministic seeds, checksum manifests, shape and identifier checks, memory-mapped arrays, checkpoint recovery and synthetic algorithm tests. Synthetic test results verify software behaviour and must not be confused with actual ClinVar predictive performance.

Preserve the original data snapshot, reference assembly, environment versions, model artifacts, split reports and frozen evaluation protocol. Keep raw genomic data, large arrays, model weights and secrets out of version control. Review `.gitignore` before committing generated files.

```gitignore
data/
artifacts/
.venv/
__pycache__/
.ipynb_checkpoints/
*.pyc
*.joblib
*.pt
*.pth
.DS_Store
.env
```

The project uses publicly available research data; refer to the original data providers' terms. No source-code license is asserted in this README; consult the repository's license file, if one exists, before redistributing code.

## Applications and limitations

Potential research applications include prioritizing variants for genetic disease studies, exploring sequence-based variant interpretation and comparing probabilistic and neural sequence representations.

Important limitations:

- ClinVar labels are submitted interpretations that can change with new evidence; they are not direct experimental measurements of biological effects.
- Only SNVs with supported labels and valid 201-base DNA windows are modelled. Variants of uncertain significance are not a supervised target class.
- Sequence-only features omit protein structure, conservation, phenotype, population frequency and other potentially important evidence.
- Connected-group splitting reduces known leakage but may not capture all relationships between homologous genes.
- The HMM validation improvement is small and has not been established as significant by the validation table alone.
- Recall and precision remain limited; the model cannot diagnose disease, infer an individual's disease risk or replace clinical genetic interpretation.
- The study uses a single principal training seed and has no demonstrated external clinical validation.

## Future work

Potential extensions include alternative HMM state counts, pretrained DNA language models, longer sequence windows, additional genomic annotations, repeated-seed experiments and independent temporal or external validation. Comparisons with established variant predictors should use a common leakage-controlled benchmark. Any model revised using findings from the current test set requires a new independent test set.

## References

1. Landrum et al. (2018). ClinVar: improving access to variant interpretations and supporting evidence. *Nucleic Acids Research*. [DOI](https://doi.org/10.1093/nar/gkx1153)
2. Rabiner (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE*. [DOI](https://doi.org/10.1109/5.18626)
3. Kircher et al. (2014). A general framework for estimating the relative pathogenicity of human genetic variants. *Nature Genetics*. [DOI](https://doi.org/10.1038/ng.2892)
4. Zhou and Troyanskaya (2015). Predicting effects of noncoding variants with deep learning-based sequence model. *Nature Methods*. [DOI](https://doi.org/10.1038/nmeth.3547)
5. Grimm et al. (2015). The evaluation of tools used to predict the impact of missense variants is hindered by two types of circularity. *Human Mutation*. [DOI](https://doi.org/10.1002/humu.22768)
6. Saito and Rehmsmeier (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*. [DOI](https://doi.org/10.1371/journal.pone.0118432)
7. Cheng et al. (2023). Accurate proteome-wide missense variant effect prediction with AlphaMissense. *Science*. [DOI](https://doi.org/10.1126/science.adg7492)
8. Sundararajan, Taly and Yan (2017). Axiomatic attribution for deep networks. *ICML*. [Paper](https://proceedings.mlr.press/v70/sundararajan17a.html)

## Author and acknowledgement

**VIKNESHRAJ D**  
M.Sc. Data Science, Department of Mathematics  
SASTRA Deemed University  
[GitHub profile](https://github.com/VIKNESHRAJD)

Academic project submitted to **Dr. Vipin V**.

Acknowledgement to the NCBI ClinVar and UCSC Genome Browser teams for providing public genomic resources and to the maintainers of the open-source scientific Python ecosystem.
