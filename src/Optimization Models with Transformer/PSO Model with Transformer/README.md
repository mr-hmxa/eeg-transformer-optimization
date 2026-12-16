# PSO-Based Transformer Model for EEG Seizure Detection

## 1. Project Overview

This directory contains the MATLAB implementation of Particle Swarm Optimization (PSO) for hyperparameter optimization of a Transformer-based deep learning model for EEG seizure detection.

The implementation uses MATLAB's `particleswarm` optimization function to search for promising Transformer hyperparameter configurations.

Each particle represents a candidate set of model hyperparameters. Candidate configurations are evaluated through a custom F1-score-based fitness function, and PSO searches for configurations that minimize the corresponding classification loss.

The primary objective is to optimize Transformer model parameters for binary classification of healthy and epileptic seizure EEG signals.

## 2. Research Objectives

The main objectives of this implementation are:

- Develop a Transformer-based deep learning model for EEG classification.
- Implement Particle Swarm Optimization for automated hyperparameter optimization.
- Define lower and upper bounds for the Transformer hyperparameters.
- Evaluate candidate configurations using a custom fitness function.
- Optimize the model using an F1-score-based objective.
- Identify the best-performing hyperparameter configuration.
- Train a final Transformer model using the selected configuration.
- Preserve the final trained model and experimental information.

## 3. Dataset Description

The implementation uses EEG recordings from the Bonn EEG Dataset for binary classification.

The current dataset organization consists of two classes:

| Class | Label | Description |
|---|---:|---|
| Healthy | 0 | Healthy EEG recordings |
| Seizure | 1 | Epileptic seizure EEG recordings |

### Official Dataset Source

University of Pompeu Fabra (UPF) – Bonn EEG Dataset:

https://www.upf.edu/web/ntsa/downloads

Original Research Reference:

Andrzejak, R. G., Lehnertz, K., Rieke, C., Mormann, F., David, P., & Elger, C. E. (2001).

*Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity: Dependence on recording region and brain state.*

Physical Review E, 64, 061907.

DOI: https://doi.org/10.1103/PhysRevE.64.061907

The raw EEG dataset is not included in this repository. Users must obtain it separately from the official source.

## 4. Dataset Directory Structure

The MATLAB implementation expects two directories named `healthy` and `seizure`, each containing EEG recordings in `.txt` format.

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

### Local Dataset Path

The dataset path used in the uploaded PSO main script is:

```text
D:\UoP Time line\My Research\EEG subset
```

The corresponding MATLAB configuration is:

```matlab
datasetPath = 'D:\UoP Time line\My Research\EEG subset';

healthyPath = fullfile(datasetPath, 'healthy');
seizurePath = fullfile(datasetPath, 'seizure');
```

**Important:** This is a local Windows directory. Update the `datasetPath` variable according to the location of the dataset on your computer.

## 5. Data Loading and Preprocessing

The implementation performs the following operations:

1. Locate EEG recordings in the healthy and seizure directories.
2. Load EEG signals using MATLAB's `readmatrix` function.
3. Retain the configured number of samples from each recording.
4. Assign binary labels to the healthy and seizure recordings.
5. Combine the recordings into a common dataset.
6. Randomly shuffle the dataset.
7. Divide the data according to the configured training ratio.
8. Convert the EEG recordings into cell arrays for sequence-based Transformer training.

### Dataset Reduction

The following parameter controls the number of retained samples:

```matlab
shrinkfreq = 1041;
```

The implementation uses:

```matlab
data = data(1:shrinkfreq, :);
```

This retains the first 1,041 rows of each loaded EEG recording.

The reduced sequence length was introduced to make repeated model training and optimization experiments more computationally manageable.

## 6. Particle Swarm Optimization Methodology

Particle Swarm Optimization is a population-based optimization algorithm inspired by the collective movement of particles.

In this implementation, each particle represents a candidate Transformer hyperparameter configuration.

The PSO algorithm searches the defined parameter space by updating particle positions according to the optimization process and evaluating the corresponding fitness values.

The main workflow includes:

### 6.1 Search-Space Initialization

Define the number of optimized parameters and their lower and upper bounds.

### 6.2 Swarm Initialization

Initialize the particle swarm using MATLAB's `particleswarm` function.

### 6.3 Fitness Evaluation

Each candidate configuration is passed to `fitnessFunction.m`, which converts the particle position into Transformer parameters and evaluates the model.

### 6.4 F1-Score-Based Optimization

The fitness function trains the Transformer model and calculates Precision, Recall, and F1-score using the validation predictions.

The PSO algorithm minimizes the resulting loss.

### 6.5 Best Configuration Selection

After optimization, the best particle position and its corresponding fitness value are returned.

### 6.6 Final Model Training

The selected hyperparameters are used to train the final Transformer model with the configured training budget.

## 7. Hyperparameter Search Space

The PSO implementation optimizes six Transformer hyperparameters.

| Parameter | Lower Bound | Upper Bound |
|---|---:|---:|
| Hidden Dimension | 64 | 256 |
| Feedforward Dimension | 256 | 512 |
| Number of Attention Heads | 4 | 8 |
| Dropout Rate | 0.2 | 0.4 |
| Batch Size | 6 | 12 |
| Learning Rate | 0.001 | 0.01 |

The lower and upper bounds are defined in the main script:

```matlab
lb = [64, 256, 4, 0.2, 6, 1e-3];
ub = [256, 512, 8, 0.4, 12, 1e-2];
```

The particle dimensions are interpreted as follows:

| Particle Dimension | Transformer Parameter |
|---|---|
| x(1) | Hidden Dimension |
| x(2) | Feedforward Dimension |
| x(3) | Number of Attention Heads |
| x(4) | Dropout Rate |
| x(5) | Batch Size |
| x(6) | Learning Rate |

Integer-valued parameters are rounded before being used for model training.

### Attention-Head Compatibility

The implementation checks whether the hidden dimension is divisible by the number of attention heads:

```matlab
if mod(params.hiddenSize, params.numHeads) ~= 0
    loss = 1;
    return;
end
```

This ensures that the attention head dimension can be calculated as:

```matlab
keyDim = modelHiddenSize / numHeads;
```

## 8. PSO Experimental Configuration

The main optimization settings are:

| Parameter | Value |
|---|---:|
| Optimization Algorithm | Particle Swarm Optimization |
| Number of Optimized Parameters | 6 |
| Swarm Size | 10 |
| Maximum Iterations | 6 |
| Candidate Training Epochs | 2 |
| Final Training Epochs | 15 |
| Dataset Reduction Setting | 1041 |
| Training Ratio | 0.80 |
| Final Training Validation Frequency Argument | 50 |

### MATLAB PSO Configuration

```matlab
options = optimoptions('particleswarm', ...
    'SwarmSize', 10, ...
    'MaxIterations', 6, ...
    'Display', 'iter');
```

The swarm size controls the number of particles, while the maximum iteration setting controls the configured optimization iterations.

The final number of fitness evaluations can also depend on the optimizer's execution and stopping conditions.

## 9. Fitness Function and Optimization Objective

The fitness function is implemented in:

```text
fitnessFunction.m
```

Its main responsibility is to evaluate candidate Transformer configurations.

The function performs the following operations:

1. Decode the six particle parameters.
2. Check attention-head compatibility.
3. Train a candidate Transformer model.
4. Generate predictions on the validation data.
5. Calculate the confusion matrix.
6. Calculate Precision, Recall, and F1-score.
7. Return the objective value to PSO.

### Precision

Precision measures the proportion of predicted positive samples that are correctly classified.

\[
Precision = \frac{TP}{TP+FP}
\]

### Recall

Recall measures the proportion of actual positive samples correctly identified.

\[
Recall = \frac{TP}{TP+FN}
\]

### F1-Score

The F1-score is calculated using the harmonic mean of Precision and Recall.

\[
F1 = 2\frac{Precision \times Recall}{Precision+Recall}
\]

### Fitness Objective

The optimization objective is:

```matlab
loss = 1 - F1;
```

The PSO algorithm minimizes this loss. A higher F1-score produces a lower objective value.

The positive classification category is the seizure class (label 1).

## 10. Transformer Model Architecture

The Transformer model is implemented using MATLAB's Deep Learning Toolbox.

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
12. Layer Normalization
13. Global Average Pooling
14. Fully Connected Classification Layer
15. Softmax Output Layer

### Model Hyperparameters

The architecture receives its configurable parameters from the PSO candidate:

- Hidden dimension
- Feedforward dimension
- Number of attention heads
- Dropout rate
- Batch size
- Learning rate

### Training Configuration

The Transformer training function uses:

- Adam optimizer
- Categorical classification output
- Sequence-based EEG input
- Shuffling after every epoch
- CPU execution environment

The training process is implemented through MATLAB's `trainNetwork` function.

## 11. Computational Reliability

Transformer-based optimization experiments can require substantial computational resources and extended execution time.

During experimentation, continuous training sessions could run for approximately 8–12 hours. Unexpected laptop shutdowns, system hangs, and interruptions created a risk of losing computational progress.

Therefore, result-saving mechanisms were incorporated to preserve important experimental outputs.

The PSO main script saves the final trained model and associated workspace information in MATLAB `.mat` format.

## 12. Project Structure

```text
PSO Model with Transformer/
│
├── README.md
│
├── DLT_PSO_V18.m
│
├── fitnessFunction.m
│
└── trainTransformerModel.m
```

### Source Code Descriptions

| File | Description |
|---|---|
| `DLT_PSO_V18.m` | Main PSO script responsible for dataset preparation, search-space initialization, optimization execution, final model training, and result saving. |
| `fitnessFunction.m` | Evaluates candidate configurations through Transformer training and F1-score-based fitness calculation. |
| `trainTransformerModel.m` | Builds and trains the Transformer-based EEG classification model using the supplied hyperparameters. |

## 13. Software Requirements

The implementation requires:

- MATLAB.
- MATLAB Global Optimization Toolbox for `particleswarm`.
- MATLAB Deep Learning Toolbox for Transformer model construction and training.
- A compatible MATLAB release supporting the deep learning functions used in the implementation.
- Sufficient memory and computational resources.
- The Bonn EEG dataset in the required directory structure.

## 14. Installation and Execution

### Step 1: Obtain the Source Code

Download or clone the repository.

### Step 2: Obtain the Dataset

Download the Bonn EEG Dataset separately from the official UPF source.

Organize the recordings into:

```text
EEG subset/
├── healthy/
└── seizure/
```

### Step 3: Configure the Dataset Path

Open `DLT_PSO_V18.m` and update:

```matlab
datasetPath = 'D:\UoP Time line\My Research\EEG subset';
```

Replace the path with the actual dataset location on your computer.

### Step 4: Configure MATLAB

Open the PSO project directory in MATLAB and ensure that all supporting MATLAB files are accessible through the current directory or MATLAB path.

### Step 5: Run the Main Script

Execute:

```matlab
DLT_PSO_V18
```

The script initializes the PSO optimization process, evaluates candidate configurations, selects the best hyperparameters, and trains the final Transformer model.

## 15. Output Files

The main implementation saves the final model using:

```text
PSO_Final_Model_S1.mat
```

The saved MATLAB file contains the final model and associated workspace variables available at the time of saving.

The output can be used for subsequent inspection and analysis.

## 16. Reproducibility and Evaluation Notes

For reproducible experiments, maintain consistent:

- Dataset organization.
- Preprocessing procedures.
- Data partitions.
- Hyperparameter bounds.
- PSO optimization settings.
- Transformer architecture.
- Model-training configuration.

Randomized operations should use a fixed random seed when reproducibility is required.

The validation data should be used for fitness evaluation and hyperparameter selection. An independent test partition must remain separate from optimization and model selection and should be used only for final performance evaluation.

The validation results used during PSO optimization should not be presented as independent test performance.

## 17. Research Context

This PSO implementation is part of a broader comparative investigation of optimization methods for Transformer-based EEG seizure detection.

The broader research explores:

- Particle Swarm Optimization (PSO)
- Adaptive Particle Swarm Optimization (APSO)
- Hyperband Optimization (HBO)
- Bayesian Optimization and Hyperband (BOHB)

Maintaining separate implementations enables systematic investigation of different hyperparameter optimization strategies within the EEG classification research framework.

---

**Project:** Transformer-Based EEG Seizure Detection

**Optimization Method:** Particle Swarm Optimization (PSO)

**Programming Language:** MATLAB

**Research Areas:** Deep Learning, EEG Signal Processing, Transformer Networks, Metaheuristic Optimization, and Intelligent Systems.
