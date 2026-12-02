# Machine learning and deep learning for EEG-based ADHD classification: leakage, diagnostic specificity and generalisation on five datasets

MATLAB code and result tables for a systematic evaluation of nine feature families and EEGNet for EEG-based ADHD classification on five public datasets (699 participants). The pipeline measures how much accuracy comes from evaluation leakage (segment-level splitting and overlapping windows), tests whether the remaining signal is specific to ADHD by applying the classifier to patients with other diagnoses, and tests transfer between cohorts, with and without label-free Riemannian re-centring.

## Author

Sibghatullah I. Khan, Sreenidhi Institute of Science and Technology, Hyderabad, India
Email: sibghatikhan@gmail.com · ORCID: 0000-0003-1263-8100

## Datasets

The EEG data are not redistributed. Download them from the original sources:

| Label | Dataset | Source |
|---|---|---|
| D1 | IEEE DataPort, EEG data for ADHD / Control children (121 children) | https://doi.org/10.21227/rzfh-zn36 |
| D2 | TDBRAIN, version 3.1 (adults, eyes-closed rest) | https://doi.org/10.1038/s41597-022-01409-z |
| D3 | Mendeley, adults with ADHD and controls (cognitive challenge) | https://doi.org/10.17632/6k4g25fhzg.1 |
| D4 | BALLADEER (children, CGX dry-electrode headset) | https://doi.org/10.21227/nevp-3a70 |
| D5 | Vahid et al., flanker-task trials (144 children) | https://doi.org/10.3390/jcm8071055 |

## Repository layout

- `code/` MATLAB scripts, numbered by stage in the order they are run.
- `results/` result tables (`*.csv`) and stage reports (`*Report*.txt`) produced by the scripts.
- `MANIFEST.txt` list of every file in this release.

## How to run

1. Download the five datasets and set `ROOT` at the top of each script to your project folder.
2. Run the scripts in order of their stage number. Each stage reads the outputs of the earlier stages and writes its own results to file, so any stage can be rerun on its own.
3. Every random step (fold assignment, subsampling, label shuffling, network initialisation) uses a fixed seed, so the results are reproduced exactly.

Requirements: MATLAB R2023b with the Signal Processing, Wavelet, Statistics and Machine Learning, and Deep Learning Toolboxes.

## Evaluation protocols

- **P3, leakage-free:** participant-grouped nested five-fold cross-validation, repeated three times, with all feature selection and tuning inside the training folds.
- **P1, segment-level:** identical to P3, except that epochs rather than participants are assigned to folds.
- **P0, overlapping windows:** windows with 0, 50, 75 and 90 per cent overlap, split at random or by participant.

## Citation

If you use this code, please cite it using `CITATION.cff` (Zenodo concept DOI 10.5281/zenodo.22836980).

## Licence

See `LICENSE`.
