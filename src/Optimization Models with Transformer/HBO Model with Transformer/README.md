# Hyperband-Optimized Transformer Model for EEG Seizure Detection

## 1. Project Overview

This directory contains the MATLAB implementation of Hyperband Optimization (HBO) for hyperparameter optimization of a Transformer-based deep learning model for EEG seizure detection.

The implementation applies Hyperband's bracket-based resource allocation and successive-halving strategy to evaluate multiple candidate Transformer configurations under a limited computational budget.

Random candidate configurations are generated from a predefined hyperparameter search space. The candidates are progressively evaluated using different training budgets, and lower-performing configurations are eliminated to retain more promising solutions.

The primary objective is to identify effective Transformer hyperparameter configurations for binary EEG classification while managing computational resources efficiently.

## 2. Research Objectives

The main objectives of this implementation are:

- Develop a Transformer-based deep learning model for EEG signal classification.
- Implement Hyperband Optimization for automated hyperparameter selection.
- Explore multiple Transformer configurations using a predefined search space.
- Allocate training resources across different configurations and optimization brackets.
- Apply successive halving to eliminate weaker configurations.
- Identify promising configurations based on the defined performance score.
- Preserve intermediate checkpoints and final optimization results for subsequent analysis.

## 3. Dataset Description

The experiments use the Bonn EEG Dataset for binary classification.

The current MATLAB implementation organizes the input recordings into two classes:

| Class | Label | Description |
|---|---:|---|
| Healthy | 0 | Healthy EEG recordings |
| Seizure | 1 | Epileptic seizure EEG recordings |

The official Bonn dataset download page reports a sampling frequency of 173.61 Hz and 4,096 samples per EEG time series.

### Official Dataset Source

University of Pompeu Fabra (UPF) – Bonn EEG Dataset:

https://www.upf.edu/web/ntsa/downloads

Direct dataset information and download page:

https://www.upf.edu/web/ntsa/downloads/-/asset_publisher/xvT6E4pczrBw/content/2001-indications-of-nonlinear-deterministic-and-finite-dimensional-structures-in-time-series-of-brain-electrical-activity-dependence-on-recording-regi

### Original Research Reference

Andrzejak, R. G., Lehnertz, K., Rieke, C., Mormann, F., David, P., & Elger, C. E. (2001).

*Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity: Dependence on recording region and brain state.*

Physical Review E, 64, 061907.

DOI: https://doi.org/10.1103/PhysRevE.64.061907

## 4. Dataset Directory Structure

The MATLAB implementation expects the dataset to be organized into two separate directories named `healthy` and `seizure`.

Expected directory structure:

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

The main script uses MATLAB's `dir` function to identify the `.txt` recordings in each directory and `readmatrix` to load their signal values.

### Local Dataset Path

The previously used local Windows dataset directory is:

```text
D:\My Research\zipzip\EEG subset
```

The corresponding MATLAB configuration is:

```matlab
datasetPath = 'D:\My Research\zipzip\EEG subset';

healthyPath = fullfile(datasetPath, 'healthy');
seizurePath = fullfile(datasetPath, 'seizure');
```

**Important:** This is a local computer path, not a portable repository path. Update it according to the location of the dataset on your system.

The raw EEG recordings are not included in this repository. Users must obtain them separately from the official dataset source.

## 5. Data Loading and Preprocessing

The implementation performs the following operations:

1. Locate EEG recordings in the healthy and seizure directories.
2. Load the text-based recordings using `readmatrix`.
3. Retain the configured number of samples from each recording.
4. Assign binary classification labels.
5. Combine the recordings into a common dataset.
6. Randomly shuffle the dataset.
7. Prepare the data for Transformer-based sequence classification.
8. Convert EEG recordings into cell arrays containing individual sequences.

### Dataset Reduction

The following parameter controls the number of retained samples:

```matlab
shrinkfreq = 1041;
```

The implementation uses:

```matlab
data = data(1:shrinkfreq, :);
```

This retains the first 1,041 rows of each loaded recording.

The reduction was introduced to make repeated Transformer training and hyperparameter optimization more computationally manageable.

**Dataset specification note:** The official UPF download page describes each original TXT recording as containing 4,096 samples. If the locally imported files contain 4,098 rows, verify their dimensions separately and distinguish the local file dimensions from the published dataset specification.

## 6. Hyperband Optimization Methodology

Hyperband is a resource-allocation strategy for hyperparameter optimization. It evaluates candidate configurations using different training budgets and progressively allocates more resources to promising configurations.

The implementation follows these major stages:

### 6.1 Hyperparameter Search Space

The algorithm begins by defining the possible values for each Transformer hyperparameter.

### 6.2 Random Configuration Generation

The function `sampleRandomConfigs.m` generates candidate configurations from the predefined search space.

The function also checks candidate compatibility and maintains unique configuration keys to reduce repeated evaluations.

### 6.3 Bracket Initialization

Hyperband determines the number of brackets using the maximum training budget and the reduction factor.

Each bracket begins with a different number of configurations and an associated initial training budget.

### 6.4 Successive Halving

Within each bracket, candidate configurations are trained and evaluated.

The configurations are ranked according to their performance scores. Weaker candidates are eliminated, while the stronger candidates proceed to the next round with a larger training budget.

### 6.5 Final Model Selection

After evaluating the brackets, the implementation combines the retained results and identifies the best-performing candidate according to the defined optimization score.

The final selected network and corresponding training information are preserved.

## 7. Hyperparameter Search Space

The implementation explores the following search space:

| Hyperparameter | Candidate Values |
|---|---|
| Hidden Dimension | 64, 128, 256 |
| Number of Attention Heads | 4, 8 |
| Feedforward Multiplier | 2, 4 |
| Learning Rate | 0.0001, 0.001, 0.01 |
| Dropout Rate | 0.2, 0.3 |
| Batch Size | 8 (fixed) |

The feedforward layer dimension is calculated as:

```matlab
ffnSize = multiplier * hiddenSize;
```

Attention-head compatibility is checked using:

```matlab
if mod(hiddenSize, numHeads) ~= 0
    continue;
end
```

### Total Search-Space Combinations

The search space contains:

- 3 hidden dimensions
- 2 attention-head configurations
- 2 feedforward multipliers
- 3 learning-rate values
- 2 dropout values
- 1 fixed batch-size value

Therefore:

```text
3 × 2 × 2 × 3 × 2 × 1 = 72
```

The total number of possible unique hyperparameter configurations is **72**.

The actual number evaluated by Hyperband depends on the bracket configuration and successive-halving procedure.

## 8. Hyperband Experimental Configuration

The main experimental configuration is:

| Parameter | Value |
|---|---:|
| Optimization Algorithm | Hyperband Optimization |
| Dataset Reduction Setting | 1041 |
| Training Ratio | 0.80 |
| Maximum Training Epochs | 15 |
| Reduction Factor | 3 |
| Validation Frequency | 5 |
| Alpha | 0.4 |
| Beta | 0.6 |
| Batch Size | 8 |
| Execution Environment | CPU |

### Reduction Factor

The reduction factor controls how many candidate configurations are retained after each successive-halving round.

A reduction factor of 3 means that approximately one-third of the candidate configurations are retained for the next round, subject to the implementation's rounding rule.

## 9. Hyperband Bracket Scheduling

The number of brackets is calculated using:

```matlab
brackets = floor(log(maxEpochs) / log(red_factor));
```

The number of candidate configurations assigned to a bracket is calculated using:

```matlab
no_configs = ceil( ...
    2 * (brackets + 1) / (s + 1) * red_factor^s);
```

The initial training budget is:

```matlab
Epoches = maxEpochs * red_factor^(-s);
```

The training budget increases across successive-halving rounds using:

```matlab
r_i = ceil(Epoches * red_factor^i_round);
```

For the current configuration:

- Maximum epochs = 15
- Reduction factor = 3
- Number of brackets = 2

The resulting bracket allocation is:

| Bracket | Initial Configurations | Training Budget Across Rounds |
|---|---:|---|
| s = 2 | 18 | 2, 5, 15 epochs |
| s = 1 | 9 | 5, 15 epochs |
| s = 0 | 6 | 15 epochs |

This scheduling strategy evaluates configurations using different combinations of candidate counts and training budgets.

## 10. Candidate Evaluation and Scoring Function

Each candidate configuration is evaluated using the Transformer training function.

The implementation obtains training accuracy and validation accuracy from the training information.

The combined score is calculated as:

```matlab
score = alpha * (ValAccuracy / 100) ...
      + beta  * (trainAcc / 100);
```

The current coefficients are:

```matlab
alpha = 0.4;
beta  = 0.6;
```

Consequently, validation accuracy contributes 40% and training accuracy contributes 60% to the combined score.

The candidate configurations are ranked according to this score during successive halving.

**Research note:** Since the training accuracy has a higher contribution, the selected score should be interpreted together with validation performance and possible overfitting.

## 11. Transformer Model Architecture

The Transformer model is constructed using MATLAB's Deep Learning Toolbox.

The architecture consists of the following components:

1. Sequence Input Layer
2. Fully Connected Projection Layer
3. Layer Normalization
4. Multi-Head Self-Attention
5. Dropout Layer
6. Residual Connection
7. Layer Normalization
8. Feedforward Neural Network
9. ReLU Activation
10. Dropout Layer
11. Residual Connection
12. Global Average Pooling
13. Fully Connected Classification Layer
14. Softmax Output Layer

### Model Training

The model uses the Adam optimization algorithm.

The training function receives the candidate hyperparameters, training data, validation data, validation frequency, and allocated training budget.

The model is trained using MATLAB's `trainNetwork` function.

The execution environment is configured as CPU.

## 12. Computational Reliability and Checkpointing

Hyperparameter optimization involves repeated Transformer training processes and can require substantial computational resources.

During the experiments, training sessions could run continuously for approximately 8–12 hours. Unexpected laptop shutdowns, system hangs, or interruptions created a risk of losing intermediate results.

To reduce this risk, checkpointing and result-saving mechanisms were incorporated into the implementation.

The main script saves intermediate optimization information at designated stages, including:

- Successive-halving round checkpoints.
- Bracket-level results.
- Combined optimization results.
- Final selected model information.

These mechanisms help preserve computational progress and support subsequent inspection of long-running experiments.

## 13. Project Structure

```text
HBO Model with Transformer/
│
├── README.md
│
├── DLT_HBP_V15.m
│
├── sampleRandomConfigs.m
│
└── trainTransformerModel.m
```

### Source Code Descriptions

| File | Description |
|---|---|
| `DLT_HBP_V15.m` | Main Hyperband script responsible for dataset preparation, bracket scheduling, candidate evaluation, successive halving, checkpointing, and final model selection. |
| `sampleRandomConfigs.m` | Generates unique random Transformer hyperparameter configurations from the predefined search space. |
| `trainTransformerModel.m` | Constructs and trains the Transformer-based EEG classification model using the supplied candidate configuration. |

## 14. Software Requirements

The implementation requires:

- MATLAB.
- MATLAB Deep Learning Toolbox.
- A MATLAB release supporting the deep learning layers and functions used in the model.
- Sufficient system memory and computational resources.
- The Bonn EEG dataset in the required directory structure.

## 15. Installation and Execution

### Step 1: Obtain the Source Code

Download or clone the project repository.

### Step 2: Obtain the Dataset

Download the Bonn EEG Dataset separately from the official UPF source.

Organize the recordings into the following directories:

```text
EEG subset/
├── healthy/
└── seizure/
```

### Step 3: Configure the Dataset Path

Open the main MATLAB script and update:

```matlab
datasetPath = 'D:\My Research\zipzip\EEG subset';
```

Replace the path with the actual location of your dataset.

### Step 4: Configure the MATLAB Environment

Open the HBO project directory in MATLAB.

Ensure that all supporting MATLAB files are accessible through the current working directory or MATLAB path.

### Step 5: Run the Main Script

Execute:

```matlab
DLT_HBP_V15
```

The script initializes the Hyperband optimization procedure, generates candidate configurations, trains Transformer models, and saves the resulting optimization artifacts.

## 16. Output Files

The implementation generates MATLAB `.mat` files containing intermediate and final optimization information.

The output categories include:

- Round-level Hyperband checkpoints.
- Bracket-level optimization results.
- Combined results from evaluated configurations.
- Final selected Transformer model information.
- Training and validation records.

The exact filenames are defined in the main MATLAB script.

## 17. Reproducibility and Evaluation Protocol

For reproducible experimentation, maintain consistent:

- Dataset organization.
- Preprocessing procedures.
- Dataset partitions.
- Hyperparameter search-space definitions.
- Training budgets.
- Model architecture.
- Optimization settings.

Randomized operations should use a fixed random seed when reproducibility is required.

The validation partition should be used for candidate selection and optimization. A separate independent test partition should remain untouched throughout hyperparameter optimization and model selection.

Final performance should be reported using the independent test partition rather than the validation results used during optimization.

## 18. Research Context

This implementation is part of a broader comparative study of optimization strategies for Transformer-based EEG seizure detection.

The research investigates multiple optimization approaches, including:

- Hyperband Optimization (HBO)
- Bayesian Optimization and Hyperband (BOHB)
- Particle Swarm Optimization (PSO)
- Adaptive Particle Swarm Optimization (APSO)

Maintaining separate implementations allows the optimization strategies to be studied and compared using a consistent Transformer-based classification framework.

---

**Project:** Transformer-Based EEG Seizure Detection

**Optimization Method:** Hyperband Optimization (HBO)

**Programming Language:** MATLAB

**Research Areas:** Deep Learning, EEG Signal Processing, Transformer Networks, Hyperparameter Optimization, and Intelligent Systems.
