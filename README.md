# EEG Transformer Model Evaluation

## 1. Overview

This directory contains MATLAB scripts for evaluating and comparing four optimized Transformer-based deep learning models developed for EEG seizure detection.

The evaluation framework focuses on classification performance, prediction errors, and comparative analysis of the following optimization approaches:

- Adaptive Particle Swarm Optimization (APSO)
- Bayesian Optimization and Hyperband (BOHB)
- Hyperband Optimization (HBO)
- Particle Swarm Optimization (PSO)

The evaluation scripts use trained model artifacts and their associated test datasets to calculate performance measures and generate publication-oriented visualizations.

## 2. Evaluation Objectives

The primary objectives are:

- Evaluate the classification performance of optimized Transformer models.
- Compare actual EEG class labels with model predictions.
- Generate confusion matrices for individual optimization methods.
- Calculate Cross-Entropy Test Loss and Absolute Error.
- Compare the evaluation results across all four optimization approaches.
- Generate high-resolution figures for research analysis and reporting.

## 3. Evaluation Scripts

This directory contains two MATLAB evaluation scripts.

### 3.1 CrossEntropy_AbsoluteError_Analysis.m

This script evaluates the predicted probabilities of the four trained models and compares their Cross-Entropy Test Loss and Absolute Error.

**Main operations:**

1. Load the saved Transformer model artifacts.
2. Generate classification predictions and probability scores.
3. Extract the actual binary classification labels.
4. Obtain the predicted probability associated with the seizure class.
5. Apply probability clamping to avoid numerical issues when calculating logarithmic loss.
6. Calculate sample-wise Cross-Entropy Loss.
7. Calculate sample-wise Absolute Error.
8. Compute overall average Cross-Entropy Test Loss.
9. Compute overall Mean Absolute Error.
10. Generate comparative bar graphs and sample-wise error plots.
11. Export the generated figures as high-resolution PNG files.

**Evaluation measures:**

Cross-Entropy Loss:

\[
L=-\frac{1}{N}\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
\]

Absolute Error:

\[
AE_i=|p_i-y_i|
\]

Where:

- \(y_i\) represents the actual binary EEG label.
- \(p_i\) represents the predicted probability of the positive class.
- \(N\) represents the number of evaluated test samples.

**Generated visualizations:**

- Overall Cross-Entropy Test Loss Comparison
- Per-Test-Sample Cross-Entropy Loss Comparison
- Overall Absolute Error Comparison
- Per-Test-Sample Absolute Error Comparison

### 3.2 ConfusionMatrix_Analysis.m

This script generates separate confusion matrices for the four optimized Transformer models.

A confusion matrix summarizes the relationship between actual and predicted classification labels.

**Classification categories:**

| Class | Label | Description |
|---|---:|---|
| Healthy | 0 | Healthy EEG recordings |
| Seizure | 1 | Epileptic seizure EEG recordings |

**Main operations:**

1. Load the trained model artifacts and corresponding test datasets.
2. Generate predicted class labels using MATLAB's `classify` function.
3. Calculate a confusion matrix for each optimization approach.
4. Visualize actual versus predicted classification categories.
5. Display the classification counts within individual matrix cells.
6. Apply consistent figure formatting and visualization settings.
7. Export each confusion matrix as a high-resolution PNG image.

For a binary classification task, the confusion matrix contains:

| Metric | Meaning |
|---|---|
| True Positive (TP) | Seizure samples correctly classified as seizure |
| True Negative (TN) | Healthy samples correctly classified as healthy |
| False Positive (FP) | Healthy samples incorrectly classified as seizure |
| False Negative (FN) | Seizure samples incorrectly classified as healthy |

**Generated confusion matrices:**

- BOHB Confusion Matrix
- HBO Confusion Matrix
- PSO Confusion Matrix
- APSO Confusion Matrix

## 4. Evaluated Optimization Methods

Both scripts support comparative evaluation of the following approaches:

| Optimization Method | Description |
|---|---|
| APSO | Adaptive Particle Swarm Optimization |
| BOHB | Bayesian Optimization and Hyperband |
| HBO | Hyperband Optimization |
| PSO | Particle Swarm Optimization |

The comparative framework enables the investigation of differences in classification performance and prediction behavior across the optimized Transformer models.

## 5. Required Input Files

The MATLAB scripts expect the following saved model artifacts:

```text
APSO_RESULT_Model4.mat
HBO_RESULT_01.mat
PSO_RESULT_S1.mat
BOHB_RESULT_01_S1.mat
```

The loaded MATLAB files must contain the variables required by the evaluation scripts.

These include the trained networks and their associated test datasets.

### Expected MATLAB Variables

| Optimization Method | Trained Network | Test Inputs | Test Labels |
|---|---|---|---|
| APSO | `net_APSO` | `XTest_APSO` | `YTest_APSO` |
| BOHB | `net_BOHB` | `XTest_BOHB` | `YTest_BOHB` |
| HBO | `net_HBO` | `XTest_HBO` | `YTest_HBO` |
| PSO | `net_PSO` | `XTest_PSO` | `YTest_PSO` |

**Important:** The saved `.mat` files must be available in the MATLAB working directory or on the MATLAB path before executing the evaluation scripts.

The raw EEG dataset is not required to be loaded again when the required trained models and test data are already stored in the saved MATLAB artifacts.

## 6. Output Figures

### Cross-Entropy and Absolute Error Analysis

The output figures include:

- Overall Cross-Entropy Loss Comparison
- Per-Sample Cross-Entropy Loss
- Overall Absolute Error Comparison
- Per-Sample Absolute Error

The current script exports these figures using the filename pattern:

```text
Figure_*.png
```

### Confusion Matrix Analysis

The generated confusion matrices are exported as:

```text
BOHB_ConfusionMatrix.png
HBO_ConfusionMatrix.png
PSO_ConfusionMatrix.png
APSO_ConfusionMatrix.png
```

### Figure Quality

The visualization scripts use:

- White figure backgrounds
- Times New Roman typography
- Consistent model-specific colors
- 600 DPI figure export

## 7. Software Requirements

The evaluation framework requires:

- MATLAB
- MATLAB Deep Learning Toolbox for model prediction and classification operations
- Saved trained Transformer model artifacts
- Compatible MATLAB data structures and test datasets

MATLAB functions used include:

- `load`
- `classify`
- `predict`
- `confusionmat`
- `bar`
- `plot`
- `imagesc`
- `text`
- `exportgraphics`

## 8. How to Run

### Step 1: Obtain the Evaluation Scripts

Download or clone this repository.

### Step 2: Prepare the Model Artifacts

Place the four required `.mat` files in an accessible MATLAB directory.

### Step 3: Configure the MATLAB Working Directory

Open MATLAB and navigate to the directory containing the evaluation scripts and required model artifacts.

Alternatively, add the relevant directories to the MATLAB path.

### Step 4: Run Cross-Entropy and Absolute Error Analysis

Execute:

```matlab
CrossEntropy_AbsoluteError_Analysis
```

The script generates and exports comparative error-analysis figures.

### Step 5: Run Confusion Matrix Analysis

Execute:

```matlab
ConfusionMatrix_Analysis
```

The script generates separate confusion matrices for APSO, BOHB, HBO, and PSO.

## 9. Evaluation and Reproducibility Considerations

For a fair comparison, all four models must be evaluated using:

- The same independent test recordings.
- Identical actual classification labels.
- Consistent preprocessing procedures.
- Consistent sample ordering.
- The same positive-class definition.

The probability column corresponding to the seizure class must be identified using each model's actual class ordering rather than assuming that the second output column always represents seizure.

The test dataset must remain independent of hyperparameter optimization and model selection. If test samples were previously used for validation or optimization, the resulting evaluation must not be presented as an independent test assessment.

All reported metrics should be calculated from verified predictions and corresponding ground-truth labels.

## 10. Directory Structure

```text
evaluation/
│
├── README.md
│
├── CrossEntropy_AbsoluteError_Analysis.m
│
└── ConfusionMatrix_Analysis.m
```

## 11. Research Context

This evaluation framework supports a comparative research investigation of Transformer-based EEG seizure detection models optimized using different optimization strategies.

The resulting evaluation measures and visualizations provide a common framework for investigating classification behavior, prediction errors, and comparative model performance.

---

**Project:** Transformer-Based EEG Seizure Detection

**Category:** Model Evaluation and Comparative Analysis

**Programming Language:** MATLAB

**Research Areas:** Deep Learning, EEG Signal Processing, Transformer Networks, Classification Evaluation, and Intelligent Systems.
