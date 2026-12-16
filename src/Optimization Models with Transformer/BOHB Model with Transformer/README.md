# BOHB-Based Transformer Model for EEG Seizure Detection

## 1. Project Overview

This directory contains the MATLAB implementation of Bayesian Optimization and Hyperband (BOHB) for hyperparameter optimization of a Transformer-based deep learning model for EEG-based epileptic seizure detection.

The implementation combines initial hyperparameter sampling with history-guided candidate generation and successive halving to identify promising Transformer configurations under a limited computational budget.

The primary objective is to investigate how automated hyperparameter optimization can improve the performance of Transformer-based EEG classification models.

## 2. Research Objectives

The main objectives of this implementation are:

- Develop a Transformer-based deep learning model for binary EEG classification.
- Implement BOHB-inspired hyperparameter optimization.
- Explore different Transformer configurations using a predefined search space.
- Use performance history to guide the generation of subsequent candidate configurations.
- Apply successive halving to allocate computational resources progressively to promising candidates.
- Preserve optimization results and trained model artifacts for subsequent analysis.

## 3. Dataset Description

The experiments use EEG recordings from the Bonn EEG Dataset.

The dataset is organized into two classes for the binary classification task:

| Class | Label | Description |
|---|---:|---|
| Healthy | 0 | Healthy EEG recordings |
| Seizure | 1 | Epileptic seizure EEG recordings |

The original Bonn EEG dataset documentation reports a sampling frequency of 173.61 Hz and 4,096 samples per recording.

The present implementation uses a reduced sequence length to manage the computational cost of Transformer training.

### Official Dataset Source

Bonn EEG Dataset – University of Pompeu Fabra (UPF):

https://www.upf.edu/web/ntsa/downloads

Official dataset download page:

https://www.upf.edu/web/ntsa/downloads/-/asset_publisher/xvT6E4pczrBw/content/2001-indications-of-nonlinear-deterministic-and-finite-dimensional-structures-in-time-series-of-brain-electrical-activity-dependence-on-recording-regi

### Dataset Citation

Andrzejak, R. G., Lehnertz, K., Rieke, C., Mormann, F., David, P., & Elger, C. E. (2001). Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity: Dependence on recording region and brain state. *Physical Review E, 64*, 061907.

DOI
