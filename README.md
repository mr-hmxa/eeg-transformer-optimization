# Transformer-Based EEG Seizure Detection Using Optimized Deep Learning Models

## 1. Project Overview

This repository presents a comparative research implementation of Transformer-based deep learning models for epileptic seizure detection using Electroencephalography (EEG) signals.

The project investigates the application of different hyperparameter optimization strategies to identify promising configurations of a Transformer-based neural network for binary EEG classification.

Four optimization approaches are implemented and investigated:

1. Adaptive Particle Swarm Optimization (APSO)
2. Bayesian Optimization and Hyperband (BOHB)
3. Hyperband Optimization (HBO)
4. Particle Swarm Optimization (PSO)

The implementations are developed in MATLAB and integrate optimization algorithms with a Transformer-based deep learning architecture.

The repository also includes model evaluation scripts, performance visualization tools, experimental documentation, and research flowcharts.

## 2. Research Objectives

The primary objectives of this research are:

- Develop a Transformer-based deep learning framework for EEG signal classification.
- Investigate metaheuristic and Bayesian optimization strategies for automated hyperparameter optimization.
- Explore promising Transformer configurations through different optimization techniques.
- Compare optimization strategies using consistent model evaluation procedures.
- Investigate classification performance and prediction-error behavior.
- Develop a reproducible MATLAB research implementation.
- Provide documented source code, experimental settings, and research visualizations.

## 3. Proposed Research Framework

The overall research workflow consists of the following stages:

1. EEG dataset acquisition.
2. Signal loading and preprocessing.
3. Binary classification label assignment.
4. Dataset preparation and partitioning.
5. Transformer model development.
6. Hyperparameter optimization using four optimization strategies.
7. Candidate model evaluation and selection.
8. Final Transformer model training.
9. Performance evaluation and comparative analysis.
10. Research visualization and reporting.

The optimization algorithms search for promising Transformer configurations using their respective optimization mechanisms.

## 4. Optimization Algorithms

### 4.1 Adaptive Particle Swarm Optimization (APSO)

APSO is implemented as an adaptive particle-based optimization approach for searching Transformer hyperparameter configurations.

The implementation includes:

- Particle initialization.
- Hyperparameter decoding.
- Constraint handling.
- Fitness evaluation.
- Personal-best and global-best tracking.
- Adaptive particle updates.
- Candidate model comparison.
- Intermediate result preservation.

The current documented experimental configuration uses 10 particles and 6 optimization iterations.

**Implementation:** `APSO Model with Transformer/`

### 4.2 Bayesian Optimization and Hyperband (BOHB)

BOHB combines history-guided hyperparameter sampling with Hyperband-based resource allocation.

The implementation includes:

- Initial hyperparameter sampling.
- Transformer candidate evaluation.
- Optimization history recording.
- Performance-guided configuration generation.
- Successive halving.
- Bracket-level result preservation.
- Final candidate selection.

The predefined search space contains 216 possible hyperparameter combinations.

**Implementation:** `BOHB Model with Transformer/`

### 4.3 Hyperband Optimization (HBO)

HBO uses bracket-based resource allocation and successive halving to progressively evaluate candidate Transformer configurations.

The implementation includes:

- Random candidate configuration generation.
- Hyperband bracket initialization.
- Training-budget allocation.
- Candidate model evaluation.
- Successive-halving rounds.
- Checkpoint and bracket-level saving.
- Final model selection.

The supplied search space contains 72 possible combinations, with batch size fixed at 8.

**Implementation:** `HBO Model with Transformer/`

### 4.4 Particle Swarm Optimization (PSO)

PSO is implemented using MATLAB's `particleswarm` optimization function.

Each particle represents a candidate Transformer hyperparameter configuration.

The implementation includes:

- Swarm initialization.
- Lower and upper search boundaries.
- Candidate configuration decoding.
- Attention-head compatibility checks.
- Fitness function evaluation.
- F1-score-based objective minimization.
- Best configuration selection.
- Final Transformer model training.

The current documented configuration uses a swarm size of 10 and a maximum of 6 optimization iterations.

**Implementation:** `PSO Model with Transformer/`

## 5. Transformer-Based Deep Learning Architecture

A Transformer-based deep learning model is used for sequence-based EEG classification.

The architecture contains the following principal components:

1. Sequence Input Layer
2. Fully Connected Projection Layer
3. Layer Normalization
4. Multi-Head Self-Attention
5. Dropout
6. Residual Connections
7. Feedforward Neural Network
8. ReLU Activation
9. Global Average Pooling
10. Fully Connected Classification Layer
11. Softmax Output Layer

The implementation uses configurable model parameters, including hidden dimension, attention heads, feedforward dimension, dropout rate, learning rate, and batch size.

Model training is implemented using MATLAB's Deep Learning Toolbox.

## 6. Dataset Description

The research uses the Bonn EEG Dataset for binary classification of healthy and epileptic seizure EEG recordings.

The dataset is organized into two categories in the MATLAB implementations:

| Category | Label |
|---|---:|
| Healthy EEG | 0 |
| Epileptic Seizure EEG | 1 |

### Dataset Source

University of Pompeu Fabra (UPF):

[Official Bonn EEG Dataset Download Page](https://www.upf.edu/web/ntsa/downloads)

### Dataset Reference

Andrzejak, R. G., Lehnertz, K., Rieke, C., Mormann, F., David, P., & Elger, C. E. (2001).

*Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity: Dependence on recording region and brain state.*

Physical Review E, 64, 061907.

DOI: https://doi.org/10.1103/PhysRevE.64.061907

### Dataset Organization

The MATLAB implementations expect the dataset to be organized into separate directories:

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

The raw EEG dataset is not included in this repository. Users must obtain it separately from the official dataset source.

### Data Preprocessing

The implementations use a configurable sequence-length reduction setting:

```matlab
shrinkfreq = 1041;
```

The preprocessing procedures include signal loading, sample selection, class-label assignment, dataset shuffling, partitioning, and sequence preparation.

## 7. Comparative Evaluation Framework

The repository includes MATLAB scripts for evaluating and comparing the four optimized Transformer models.

The evaluation framework covers:

### Classification Evaluation

- Confusion Matrix
- Accuracy
- Precision
- Recall
- F1-Score

### Probability-Based Error Analysis

- Cross-Entropy Loss
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Coefficient of Determination (R²)
- Absolute Error

R² is calculated as a supplementary measure using predicted probabilities and binary labels.

### Visualization

The repository includes scripts for:

- Training Accuracy Comparison
- Training Loss Comparison
- MSE Comparison
- RMSE Comparison
- MAE Comparison
- R² Comparison
- Cross-Entropy Loss Comparison
- Absolute Error Comparison
- Individual Model Confusion Matrices
- Sample-Wise Error Analysis

The evaluation scripts and visualization tools are maintained separately from the optimization implementations.

## 8. Repository Structure

The repository is organized into source code, documentation, evaluation tools, visualization scripts, and research results.

```text
eeg-transformer-optimization/
│
├── README.md
│
├── src/
│   │
│   ├── Optimization Models with Transformer/
│   │   │
│   │   ├── APSO Model with Transformer/
│   │   │   ├── README.md
│   │   │   ├── APSO_Research_Grade.m
│   │   │   ├── decodeParticle.m
│   │   │   ├── findWorstTopModelIndex.m
│   │   │   ├── isBetter.m
│   │   │   ├── repairHeadConstraint.m
│   │   │   └── trainTransformerModel.m
│   │   │
│   │   ├── BOHB Model with Transformer/
│   │   │   ├── README.md
│   │   │   ├── DLT_BOHB_V18.m
│   │   │   ├── BOHB_Sampler.m
│   │   │   ├── BOHB_ModelSampler.m
│   │   │   └── trainTransformerModel.m
│   │   │
│   │   ├── HBO Model with Transformer/
│   │   │   ├── README.md
│   │   │   ├── DLT_HBP_V15.m
│   │   │   ├── sampleRandomConfigs.m
│   │   │   └── trainTransformerModel.m
│   │   │
│   │   └── PSO Model with Transformer/
│   │       ├── README.md
│   │       ├── DLT_PSO_V18.m
│   │       ├── fitnessFunction.m
│   │       └── trainTransformerModel.m
│   │
│   ├── evaluation/
│   │   ├── README.md
│   │   ├── CrossEntropy_AbsoluteError_Analysis.m
│   │   └── ConfusionMatrix_Analysis.m
│   │
│   └── visualization/
│       ├── README.md
│       └── PerformanceMetrics_Visualization.m
│
├── documentation/
│   ├── flowcharts/
│   ├── methodology/
│   └── experimental-setup/
│
└── results/
    ├── training-curves/
    ├── performance-metrics/
    └── confusion-matrices/
```

*Note: The directory tree describes the intended organization. Actual filenames and file extensions should match the files uploaded to GitHub.*

## 9. Software Requirements

The project uses MATLAB and its optimization and deep learning capabilities.

Required software and toolboxes include:

- MATLAB
- MATLAB Deep Learning Toolbox
- MATLAB Global Optimization Toolbox for the PSO implementation
- A compatible MATLAB release supporting the layers and functions used in the Transformer architecture.

The specific requirements may vary slightly between optimization implementations.

## 10. Execution Instructions

### Step 1: Obtain the Repository

Clone or download the repository:

```bash
git clone https://github.com/mr-hmxa/eeg-transformer-optimization.git
```

### Step 2: Obtain the Dataset

Download the Bonn EEG Dataset separately from the official UPF source.

Organize the EEG recordings into the required `healthy` and `seizure` directories.

### Step 3: Configure Dataset Paths

Open the relevant MATLAB main script and update the dataset directory:

```matlab
datasetPath = 'YOUR_DATASET_DIRECTORY';
```

Replace the placeholder with the actual local dataset path.

### Step 4: Configure MATLAB

Open the required optimization directory in MATLAB and ensure that all supporting MATLAB function files are accessible through the current working directory or MATLAB path.

### Step 5: Run an Optimization Implementation

Run the corresponding main script:

**APSO**
```matlab
APSO_Research_Grade
```

**BOHB**
```matlab
DLT_BOHB_V18
```

**HBO**
```matlab
DLT_HBP_V15
```

**PSO**
```matlab
DLT_PSO_V18
```

For evaluation and visualization, prepare the required saved model artifacts and run the corresponding scripts in their respective directories.

Execution time depends on dataset configuration, hardware resources, model parameters, and allocated training budgets.

## 11. Computational Reliability and Checkpointing

The optimization experiments involve repeated Transformer training and computationally intensive evaluations.

During experimentation, continuous training sessions could require approximately 8–12 hours. Unexpected system interruptions and laptop shutdowns created a risk of losing intermediate computational progress.

To address this challenge, saving and checkpointing mechanisms were incorporated into the implementations.

These mechanisms preserve important optimization information, intermediate results, and trained model artifacts at designated stages.

The specific checkpointing behavior is documented in the corresponding MATLAB scripts.

## 12. Reproducibility and Evaluation Protocol

For reliable comparative evaluation, maintain consistent:

- Dataset organization.
- Preprocessing procedures.
- Training, validation, and test partitions.
- Classification label definitions.
- Model evaluation procedures.
- Test sample ordering.

The validation set should be used for hyperparameter selection and model development.

The independent test set must remain separate from optimization and validation-based model selection and should only be used for final performance evaluation.

Randomized operations should use an appropriate random seed when reproducibility is required.

All comparative results should be generated using the same independent test recordings and verified ground-truth labels.

## 13. Research Flowcharts and Documentation

The repository includes supporting documentation to explain the overall research workflow.

The documentation covers:

- APSO optimization workflow.
- BOHB optimization workflow.
- Hyperband optimization workflow.
- PSO optimization workflow.
- Transformer architecture workflow.
- Research methodology.
- Experimental configuration.
- Evaluation and visualization procedures.

These resources support methodological transparency and facilitate understanding of the implementations.

## 14. Computational and Data Availability

The MATLAB source implementations and documentation are maintained in this repository.

The original EEG dataset is not redistributed here and must be obtained from its official source.

Large trained-model artifacts, temporary checkpoints, and intermediate data files are not required to execute the source-code organization itself. Where necessary, users should generate or obtain compatible artifacts separately.

## 15. Research Context

This project investigates the use of optimization algorithms to improve the configuration of Transformer-based deep learning models for EEG seizure detection.

By implementing APSO, BOHB, HBO, and PSO within a common research framework, the repository provides a basis for comparative analysis of different hyperparameter optimization strategies.

The accompanying evaluation scripts, visualizations, and methodology documentation support further examination and reproducible development of the research.

## 16. Citation

### Bonn EEG Dataset

If you use the Bonn EEG Dataset in your research, please cite its original publication:

Andrzejak, R. G., Lehnertz, K., Rieke, C., Mormann, F., David, P., & Elger, C. E. (2001). *Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity: Dependence on recording region and brain state.* Physical Review E, 64, 061907.

https://doi.org/10.1103/PhysRevE.64.061907

### Associated Research Publication

A research manuscript describing the optimization framework associated with this repository has been submitted for publication.

Its complete citation and DOI will be added here once the publication is officially available.

## 17. License and Usage

No specific open-source license is declared in this repository at present.

Please do not assume that the source code, research materials, or associated figures are available for unrestricted redistribution or commercial reuse.

---

**Project:** Transformer-Based EEG Seizure Detection

**Programming Language:** MATLAB

**Optimization Methods:** APSO, BOHB, HBO, and PSO

**Research Areas:** Deep Learning, EEG Signal Processing, Transformer Networks, Hyperparameter Optimization, and Intelligent Systems.
