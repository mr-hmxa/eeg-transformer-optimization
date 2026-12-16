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

DOI: https://doi.org/10.1103/PhysRevE.64.061907

## 4. Dataset Directory Structure

The MATLAB implementation expects the dataset to be organized into separate `healthy` and `seizure` directories containing `.txt` EEG recordings.

Expected structure:

```text
EEG subset/
│
├── healthy/
│   ├── recording_001.txt
│   ├── recording_002.txt
│   └── ...
│
└── seizure/
    ├── recording_001.txt
    ├── recording_002.txt
    └── ...
```

### Local Dataset Path

The previously used local dataset directory is:

```text
D:\My Research\zipzip\EEG subset
```

The main MATLAB script uses the following path configuration:

```matlab
datasetPath = 'D:\My Research\zipzip\EEG subset';

healthyPath = fullfile(datasetPath, 'healthy');
seizurePath = fullfile(datasetPath, 'seizure');
```

**Important:** This is a local Windows directory and must be changed when running the project on another computer.

The raw EEG dataset is not included in this GitHub repository. Users must obtain it separately from the official source.

## 5. Data Loading and Preprocessing

The implementation performs the following preprocessing operations:

1. Load EEG text files from the healthy and seizure directories.
2. Read the signal values using MATLAB's `readmatrix` function.
3. Assign class labels to the corresponding recordings.
4. Retain the configured number of samples from each recording.
5. Shuffle the dataset.
6. Divide the data into training, validation, and testing partitions according to the implemented splitting procedure.
7. Convert EEG sequences into cell arrays for compatibility with sequence-based Transformer training.

### Sequence Length Configuration

The following parameter controls the number of samples retained from each recording:

```matlab
shrinkfreq = 1041;
```

The implementation retains the first 1,041 sample rows from each recording. This reduces the sequence length and computational workload during model training.

The original full-length recordings were computationally expensive to process. Therefore, this reduced sequence configuration was adopted to make repeated optimization experiments more manageable.

## 6. BOHB Optimization Methodology

The BOHB implementation combines hyperparameter sampling with successive halving.

The overall optimization procedure consists of the following stages:

### 6.1 Initial Hyperparameter Sampling

The initial candidate configurations are generated through the `BOHB_Sampler.m` function.

The sampler selects configurations from predefined hyperparameter search spaces.

### 6.2 Transformer Model Evaluation

Each candidate configuration is passed to the Transformer training function.

The model is trained using the corresponding hyperparameters and evaluated using its validation performance.

### 6.3 History-Guided Sampling

The `BOHB_ModelSampler.m` function uses the recorded optimization history to guide subsequent candidate generation.

The implementation separates configurations according to their losses and focuses on the better-performing group.

New configurations are generated by perturbing selected promising configurations.

### 6.4 Successive Halving

The implementation progressively reduces the number of candidate configurations.

Candidates are evaluated with increasing training budgets, and weaker configurations are eliminated after successive evaluation rounds.

### 6.5 Final Model Selection

The candidate configurations are compared using the defined optimization score.

The best-performing candidate is selected and its corresponding trained network and training information are preserved.

## 7. Hyperparameter Search Space

The BOHB implementation explores the following Transformer hyperparameters:

| Hyperparameter | Search Space |
|---|---|
| Hidden Dimension | 64, 128, 256 |
| Attention Heads | 4, 8 |
| Feedforward Multiplier | 2, 4 |
| Learning Rate | 0.0001, 0.001, 0.01 |
| Dropout | 0.2, 0.3 |
| Batch Size | 6, 8, 12 |

The feedforward dimension is calculated using:

```matlab
ffnSize = multiplier * hiddenSize;
```

The predefined search space contains 216 possible hyperparameter combinations.

The actual configurations evaluated depend on the BOHB sampling and successive-halving procedure.

## 8. Experimental Configuration

The main experimental settings include:

| Parameter | Value |
|---|---:|
| Optimization Algorithm | BOHB |
| Dataset Reduction Setting | 1041 |
| Training Ratio | 0.8 |
| Maximum Training Epochs | 15 |
| Reduction Factor | 3 |
| Validation Frequency | 50 |
| Alpha | 0.4 |
| Beta | 0.6 |
| Execution Environment | CPU |
| Deep Learning Optimizer | Adam |

The bracket and resource-allocation settings are determined by the Hyperband scheduling procedure implemented in the main script.

## 9. Optimization Objective

The implementation evaluates candidate configurations using training and validation accuracy.

The combined optimization score is calculated as:

```matlab
score = alpha * (ValAccuracy / 100) ...
      + beta  * (trainAcc / 100);
```

The corresponding validation-based loss is:

```matlab
loss = 1 - (ValAccuracy / 100);
```

The validation-based loss is also recorded in the optimization history and used by the history-guided sampler.

The selected values of alpha and beta determine the relative contribution of validation and training accuracy to the combined score.

## 10. Transformer Architecture

The deep learning model is implemented using MATLAB's Deep Learning Toolbox.

The architecture consists of the following principal components:

1. Sequence Input Layer
2. Fully Connected Projection Layer
3. Layer Normalization
4. Multi-Head Self-Attention
5. Dropout and Residual Connection
6. Feedforward Neural Network
7. ReLU Activation
8. Dropout and Residual Connection
9. Global Average Pooling
10. Fully Connected Classification Layer
11. Softmax Output Layer

The model uses the Adam optimizer for training.

The Transformer architecture processes EEG sequences and generates predictions for the two classification categories.

## 11. Computational Reliability and Checkpointing

Transformer training and hyperparameter optimization require substantial computational resources.

During experimentation, extended training sessions could run for approximately 8–12 hours. System interruptions, laptop hangs, or unexpected shutdowns created a risk of losing intermediate results.

To minimize this risk, saving mechanisms were incorporated into the optimization workflow.

The implementation preserves optimization information and trained model artifacts at designated stages, supporting experiment tracking and recovery of previously saved outputs.

## 12. Project Structure

```text
BOHB Model with Transformer/
│
├── README.md
│
├── DLT_BOHB_V18.m
│
├── BOHB_Sampler.m
│
├── BOHB_ModelSampler.m
│
└── trainTransformerModel.m
```

### Source Code Descriptions

| File | Description |
|---|---|
| `DLT_BOHB_V18.m` | Main script responsible for dataset preparation, BOHB scheduling, candidate evaluation, successive halving, and final model selection. |
| `BOHB_Sampler.m` | Generates initial candidate hyperparameter configurations from the predefined search space. |
| `BOHB_ModelSampler.m` | Generates history-guided candidate configurations using previously evaluated configurations and their losses. |
| `trainTransformerModel.m` | Builds and trains the Transformer-based EEG classification model using the supplied hyperparameters. |

## 13. Software Requirements

The implementation requires:

- MATLAB
- MATLAB Deep Learning Toolbox
- A compatible MATLAB release supporting the layers and functions used in the implementation.
- Sufficient system memory and computational resources for deep learning experiments.
- The Bonn EEG dataset in the required directory structure.

## 14. Installation and Execution

### Step 1: Obtain the Source Code

Download or clone this repository.

### Step 2: Obtain the Dataset

Download the Bonn EEG Dataset separately and organize the recordings into the required `healthy` and `seizure` directories.

### Step 3: Configure the Dataset Path

Open `DLT_BOHB_V18.m` and update the dataset path:

```matlab
datasetPath = 'D:\My Research\zipzip\EEG subset';
```

Replace this path with the actual location of the dataset on your computer.

### Step 4: Configure MATLAB

Open the BOHB project directory in MATLAB and ensure all supporting `.m` files are accessible through the current directory or MATLAB path.

### Step 5: Run the Main Script

Execute:

```matlab
DLT_BOHB_V18
```

The script starts the BOHB optimization workflow and evaluates candidate Transformer configurations.

## 15. Output Files

The implementation saves optimization and model artifacts in MATLAB `.mat` format.

The main output categories include:

- Intermediate bracket-level optimization results.
- Candidate model information.
- Training and validation information.
- Final selected trained Transformer model.

The exact output filenames are specified in the main MATLAB script.

## 16. Reproducibility and Evaluation Notes

For reproducible experiments, maintain consistent dataset organization, preprocessing settings, data partitions, hyperparameter search spaces, and model configurations.

The validation partition should be used for model selection and optimization, while the independent test partition should remain reserved for final performance evaluation.

Randomized operations should also be controlled through an appropriate random seed when reproducibility is required.

The repository provides the MATLAB implementation; raw EEG recordings are obtained separately from the original dataset source.

## 17. Research Context

This BOHB implementation is part of a broader comparative investigation of optimization approaches for Transformer-based EEG seizure detection.

The research explores multiple optimization techniques, including:

- Bayesian Optimization and Hyperband (BOHB)
- Hyperband Optimization (HBO)
- Particle Swarm Optimization (PSO)
- Adaptive Particle Swarm Optimization (APSO)

The separate implementations support comparative analysis of hyperparameter optimization strategies for deep learning-based EEG classification.

---

**Project:** Transformer-Based EEG Seizure Detection

**Optimization Method:** Bayesian Optimization and Hyperband (BOHB)

**Programming Language:** MATLAB

**Research Areas:** Deep Learning, EEG Signal Processing, Transformer Networks, Hyperparameter Optimization, and Intelligent Systems.
