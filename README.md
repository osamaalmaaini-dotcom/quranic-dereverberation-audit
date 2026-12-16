# Stage-wise audit of a four-stage dereverberation pipeline for Qur'anic recitation

> **Supplementary material** for the manuscript *Assessing Dereverberation Preprocessing of Qur'anic Recitation for Automated Analysis* (IEEE Open Journal of the Computer Society, manuscript OJCS-2026-12-1331): [Almaaini-supp.pdf](Almaaini-supp.pdf) — Supplementary Figures S1–S5 and Tables S1–S27.

Code and results for the study of what the four-stage dereverberation pipeline of Al Maaini et al. (*Information* 17(7):714, 2026) changes in recorded Qur'anic recitation. Authors: O. Al Maaini, K. Al Ruqeishi and K. Hayat, University of Nizwa, Oman.

The study equalises the energy of seven frequency bands in every analysis window, then tests with two instruments (a CNN trained from scratch and a frozen PANNs CNN14 with a linear probe) whether the processed recording can be told from the original. Energy-only models, negative controls, unit tests and an oracle that removes only the late reverberant tail bound what the test can see.

The archived results in `data/` hold every number reported in the study. The code in `code/` regenerates them from the audio.

## Contents

| Path | What it is |
|---|---|
| `code/published_pipeline.py` | The published four-stage pipeline, verbatim, plus a stage-switchable copy that `self_test()` checks bit for bit. |
| `code/study_config.py` | Paths, constants, room simulation (image-source method, inverse Sabine) and source selection. |
| `code/audit.py` | Per-window equalisation, energy-only controls, unit tests, stage decomposition, replication on AQQD, noise-floor analysis, WPE, the first controlled corpus with the oracle, and localisation. |
| `code/audit_q1.py` | The second instrument (PANNs CNN14 probe), Stage 4 in context, intrusive and non-intrusive quality measures, Qur'anic ASR, and the generality analysis (MetricGAN+ and WPE). |
| `code/aqqd_windows.py` | Window counts and zero-padding of every AQQD recording, used by the binomial model and the padding check. |
| `code/grouping_check.py` | AQQD results with cross-validation folds grouped by recording session instead of by file. |
| `code/session_generality.py` | MetricGAN+ and the energy-only controls on AQQD with session-grouped folds. |
| `code/regen8_v2.py`, `code/regen8_v2_parallel.py` | The eight-source controlled corpus with one distinct noise file per base; the second file runs the probe and metric steps on several CPU cores with the same functions. |
| `code/replication24.py` | The 24-source controlled corpus: three simulated rooms, five RT60 values, five noise levels (600 items). |
| `code/dereverb24.py` | The second 24-source corpus without added noise (120 items). The study uses its pipeline and oracle conditions. |
| `code/quran_text_subset.json` | Uthmani text of the verses in the AQQD recordings (from risan/quran-json), the reference for the character error rate of the Qur'anic ASR. |
| `code/estimator_swap.py` | The causal test: the pipeline with Stage 2's floor estimated from the tail-free oracle twin. |
| `analysis/` | Statistics computed from the results: padding robustness, reverberation bounds, recording-level bootstrap, the cross-corpus model, Holm correction and the binomial model. |
| `data/*_results.json`, `data/analysis_v3.json`, `data/aqqd_windows.json` | The archived results. |
| `data/manifest.json` | Fixed sample membership: 48 primary recordings, AQQD Set A (100) and Set B (104), and the sources of the controlled corpora. |
| `data/audio_manifest.csv` | SHA-256 hash of every primary, AQQD Set A/B and eight-source corpus audio file. |
| `reproduce.py` | One entry point for every step. |

## Pre-registration

Each analysis script writes its predictions and decision rule into its results file before it computes anything. They are stored under the `predictions` key of each results file, with a timestamp.

## Data

- **Primary dataset:** 48 recitation recordings from EveryAyah.com, as used in the evaluation of the published pipeline.
- **AQQD:** the R000 subset of the Annotated Qur'anic Qira'at Dataset (Harvard Dataverse). Set membership is in `data/manifest.json`; the sources of the 24-source corpora are listed in their results files under `sources`.

The audio is not redistributed. After downloading it, check every file against `data/audio_manifest.csv`.

## Environment

```
conda env create -f environment.yml
pip install https://github.com/detly/gammatone/archive/master.zip
pip install --no-deps https://github.com/jfsantos/SRMRpy/archive/master.zip
```

`environment.yml` was written by `tools_make_environment.py` from the package versions recorded in the results. Pretrained models are downloaded on first use:

| Model | Source |
|---|---|
| PANNs CNN14 (`Cnn14_mAP=0.431.pth`) | Zenodo record 3987831 |
| DNSMOS P.835 | Microsoft DNS-Challenge repository, via `torchmetrics` |
| UTMOS | `tarepan/SpeechMOS` v1.2.0 |
| Qur'anic ASR | `tarteel-ai/whisper-base-ar-quran` on Hugging Face |

## Reproducing

Set `PRIMARY_DIR` and `AQQD_DIR` (or edit `code/study_config.py`), then:

```
python reproduce.py all      # every step, in order (hours, GPU)
python reproduce.py swap     # one step: audit, analysis, windows, grouping, session, corpus8, corpus24, corpus24b, swap
```

Fresh results are written to `results/` (or `OUTPUT_DIR`); compare them with the archived files in `data/`. `audit.py` and `audit_q1.py` write `results/audit_v2_results.json`, archived here as `data/audit_results.json`. CNN training uses fixed seeds and deterministic cuDNN settings; on other GPU hardware or drivers, differences in the last digit are possible.

## Licence

Code: MIT licence (see `LICENSE`). Results files in `data/`: CC BY 4.0.
