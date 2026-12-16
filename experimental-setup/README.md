# Experimental Setup

## 1. Overview

This directory documents the experimental configurations, computational environment, dataset preparation procedures, and hyperparameter settings used in the comparative investigation of Transformer-based EEG seizure detection.

The experiments investigate four optimization strategies:

- Adaptive Particle Swarm Optimization (APSO)
- Bayesian Optimization and Hyperband (BOHB)
- Hyperband Optimization (HBO)
- Particle Swarm Optimization (PSO)

The purpose of this documentation is to support experimental transparency, consistency, and reproducibility.

## 2. Dataset Configuration

The experiments use the Bonn EEG Dataset for binary classification.

The dataset is organized into two categories:

| Category | Label |
|---|---:|
| Healthy EEG | 0 |
| Epileptic Seizure EEG | 1 |

### Dataset Directory Structure

```text
EEG subset/
├── healthy/
│   ├── recording_001.txt
│   └── ...
└── seizure/
    ├── recording_001.txt
    └── ...
```

The MATLAB implementations load recordings from these directories using `dir` and `readmatrix`.

### Dataset Source

University of Pompeu Fabra (UPF):

https://www.upf.edu/web/ntsa/downloads

Original dataset reference:

Andrzejak et al. (2001), Physical Review E, 64, 061907.

https://doi.org/10.1103/PhysRevE.64.061907

## 3. Data Preprocessing Configuration

The optimization implementations use a reduced EEG sequence length to manage computational requirements.

The principal setting is:

```matlab
shrinkfreq = 1041;
```

The preprocessing procedure includes:

1. Loading healthy and seizure EEG recordings.
2. Reading signal data from text files.
3. Retaining the configured number of samples.
4. Assigning binary classification labels.
5. Combining the recordings.
6. Randomly shuffling the dataset.
7. Preparing sequences for Transformer-based classification.

The training scripts use an 80% training ratio where configured.

For valid independent evaluation, training, validation, and test partitions must be separated. The test partition must remain excluded from hyperparameter optimization and model selection.

## 4. Computational Environment

The implementations are developed in MATLAB using deep learning and optimization functions.

### Software Requirements

- MATLAB
- MATLAB Deep Learning Toolbox
- MATLAB Global Optimization Toolbox for the PSO implementation
- Compatible MATLAB support for the Transformer layers and training functions used in the source code

### Execution Environment

The Transformer training implementation specifies CPU execution:

```matlab
'ExecutionEnvironment', 'cpu'
```

The computational requirements depend on the selected model configuration, dataset size, training budget, and hardware resources.

## 5. Transformer Model Configuration

The Transformer architecture uses the following major components:

1. Sequence Input Layer
2. Fully Connected Projection
3. Layer Normalization
4. Multi-Head Self-Attention
5. Dropout
6. Residual Connections
7. Feedforward Neural Network
8. ReLU Activation
9. Global Average Pooling
10. Classification Output Layer

The model parameters are configured independently by the optimization algorithms.

## 6. Optimization-Specific Experimental Settings

### 6.1 Adaptive Particle Swarm Optimization (APSO)

| Parameter | Configuration |
|---|---:|
| Number of Particles | 10 |
| Maximum Iterations | 6 |
| Maximum Training Epochs | 15 |
| Number of Top Candidate Models | 4 |
| Dataset Reduction Setting | 1041 |
| Training Ratio | 0.80 |

The implementation uses adaptive particle-swarm optimization to search for promising Transformer configurations.

The optimized parameters include learning rate, attention heads, Transformer layers, hidden dimension, batch size, and dropout rate, as defined by the implementation.

### 6.2 Bayesian Optimization and Hyperband (BOHB)

| Parameter | Configuration |
|---|---:|
| Maximum Training Epochs | 15 |
| Reduction Factor | 3 |
| Validation Frequency | 50 |
| Alpha | 0.4 |
| Beta | 0.6 |
| Dataset Reduction Setting | 1041 |
| Training Ratio | 0.80 |

The BOHB implementation combines candidate sampling with history-guided configuration generation and successive halving.

Its search space includes hidden dimension, attention heads, feedforward dimension, learning rate, dropout, and batch size.

### 6.3 Hyperband Optimization (HBO)

| Parameter | Configuration |
|---|---:|
| Maximum Training Epochs | 15 |
| Reduction Factor | 3 |
| Validation Frequency Argument | 5 |
| Alpha | 0.4 |
| Beta | 0.6 |
| Dataset Reduction Setting | 1041 |
| Training Ratio | 0.80 |

The HBO implementation uses bracket-based resource allocation and successive halving to progressively eliminate weaker configurations.

Its batch size is fixed at 8 in the supplied random configuration sampler.

### 6.4 Particle Swarm Optimization (PSO)

| Parameter | Configuration |
|---|---:|
| Number of Optimized Parameters | 6 |
| Swarm Size | 10 |
| Maximum Iterations | 6 |
| Candidate Training Epochs | 2 |
| Final Training Epochs | 15 |
| Dataset Reduction Setting | 1041 |
| Training Ratio | 0.80 |

The PSO implementation optimizes six Transformer hyperparameters:

- Hidden dimension
- Feedforward dimension
- Number of attention heads
- Dropout rate
- Batch size
- Learning rate

The optimization objective is based on minimizing the F1-score loss:

```matlab
loss = 1 - F1;
```

## 7. Hyperparameter Search Spaces

The algorithms use different search-space definitions.

### BOHB

The supplied implementation defines candidate values for:

- Hidden dimension: [64, 128, 256]
- Attention heads: [4, 8]
- Feedforward multiplier: [2, 4]
- Learning rate: [0.0001, 0.001, 0.01]
- Dropout: [0.2, 0.3]
- Batch size: [6, 8, 12]

This corresponds to 216 possible combinations in the predefined search space.

### HBO

The supplied implementation defines:

- Hidden dimension: [64, 128, 256]
- Attention heads: [4, 8]
- Feedforward multiplier: [2, 4]
- Learning rate: [0.0001, 0.001, 0.01]
- Dropout: [0.2, 0.3]
- Batch size: 8 (fixed)

This corresponds to 72 possible combinations.

### PSO

The PSO implementation uses continuous lower and upper bounds, followed by parameter conversion and compatibility checks.

### APSO

The APSO implementation uses particle-based candidate generation with parameter decoding and attention-head constraints. Its exact search boundaries are defined in the corresponding MATLAB source code.

## 8. Computational Reliability and Checkpointing

The experiments involve computationally intensive Transformer training and repeated optimization evaluations.

Some experimental sessions required approximately 8–12 hours of continuous execution. System interruptions and unexpected shutdowns created a risk of losing intermediate progress.

Saving and checkpointing mechanisms were therefore incorporated into the implementations to preserve intermediate optimization information and important model artifacts.

The precise saving frequency and output files are defined separately in each algorithm's MATLAB implementation.

## 9. Evaluation Configuration

The comparative evaluation framework uses the following metrics:

- Classification Accuracy
- Precision
- Recall
- F1-Score
- Cross-Entropy Loss
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Coefficient of Determination (R²)

The evaluation scripts and visualization procedures are maintained separately within the repository.

All final comparative metrics must be calculated using consistent predictions and a verified independent test partition.

## 10. Dataset Path Configuration

The dataset is not bundled with this repository.

Each MATLAB main script must be configured with the correct local dataset directory.

Example:

```matlab
datasetPath = 'YOUR_DATASET_DIRECTORY';

healthyPath = fullfile(datasetPath, 'healthy');
seizurePath = fullfile(datasetPath, 'seizure');
```

Users should update this path according to their local system.

## 11. Reproducibility

For reproducible experimentation, maintain consistent:

- Dataset organization
- Data preprocessing
- Data partitioning
- Model architecture
- Optimization parameters
- Evaluation procedures
- MATLAB software environment

Randomized operations should use an appropriate fixed random seed when exact reproducibility is required.

The independent test data must not be used during hyperparameter optimization or validation-based model selection.

## 12. Research Context

This experimental framework supports a comparative investigation of metaheuristic and Bayesian optimization strategies for Transformer-based EEG seizure detection.

The documented configurations provide an overview of the experimental settings associated with APSO, BOHB, HBO, and PSO implementations.

Detailed implementation-specific settings remain defined in their respective MATLAB source files.

---

**Project:** Transformer-Based EEG Seizure Detection

**Category:** Experimental Setup and Reproducibility

**Programming Language:** MATLAB

**Research Areas:** Deep Learning, EEG Signal Processing, Transformer Networks, Hyperparameter Optimization, and Intelligent Systems.
