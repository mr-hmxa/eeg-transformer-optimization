# Performance Visualization and Comparative Analysis of EEG Transformer Models

## 1. Overview

This directory contains MATLAB-based visualization tools for comparative analysis of four optimized Transformer-based deep learning models developed for EEG seizure detection.

The visualization framework investigates training behavior, prediction errors, and evaluation metrics across the following optimization approaches:

- Adaptive Particle Swarm Optimization (APSO)
- Bayesian Optimization and Hyperband (BOHB)
- Hyperband Optimization (HBO)
- Particle Swarm Optimization (PSO)

The primary objective is to provide a consistent visual framework for examining and comparing the performance of different hyperparameter optimization strategies.

## 2. Visualization Objectives

The main objectives of this implementation are:

- Visualize the training accuracy of optimized Transformer models.
- Compare training loss across different optimization methods.
- Calculate and visualize prediction-error metrics.
- Compare overall MSE, RMSE, MAE, and R² values.
- Investigate sample-wise prediction errors.
- Examine the probability assigned to actual classification labels.
- Generate publication-oriented figures for research analysis and reporting.

## 3. Visualization Script

### PerformanceMetrics_Visualization.m

This script performs comprehensive metric calculation and comparative visualization of the four optimized Transformer models.

It loads saved model artifacts, extracts training information, generates predictions, calculates evaluation metrics, and produces comparative figures.

### Main Operations

1. Load the saved Transformer model artifacts.
2. Extract training accuracy and training loss information.
3. Generate predicted class labels and probability scores.
4. Extract actual binary classification labels.
5. Calculate sample-wise prediction errors.
6. Calculate Mean Squared Error (MSE).
7. Calculate Root Mean Squared Error (RMSE).
8. Calculate Mean Absolute Error (MAE).
9. Calculate the Coefficient of Determination (R²).
10. Generate overall metric comparison graphs.
11. Generate individual-sample error visualizations.
12. Export all generated figures as high-resolution PNG files.

## 4. Evaluated Optimization Methods

The visualization framework compares four Transformer optimization approaches:

| Optimization Method | Full Name |
|---|---|
| APSO | Adaptive Particle Swarm Optimization |
| BOHB | Bayesian Optimization and Hyperband |
| HBO | Hyperband Optimization |
| PSO | Particle Swarm Optimization |

Consistent model-specific colors are used throughout the visualization process to facilitate identification and comparison.

## 5. Training Performance Visualization

The implementation visualizes the training behavior of each optimized Transformer model.

### 5.1 Training Accuracy Comparison

The training accuracy graph displays the recorded accuracy values of the four models.

It helps examine the training behavior and compare how the optimized configurations perform during model training.

**Output:** Training Accuracy Comparison

### 5.2 Training Loss Comparison

The training loss graph displays the recorded training loss values for each optimization approach.

It provides a visual comparison of the models' training loss behavior.

**Output:** Training Loss Comparison

## 6. Evaluation Metrics

The script calculates several probability-based prediction-error metrics to compare the optimized Transformer models.

### 6.1 Mean Squared Error (MSE)

Mean Squared Error measures the average squared difference between actual binary labels and predicted positive-class probabilities.

\[
MSE=\frac{1}{N}\sum_{i=1}^{N}(y_i-p_i)^2
\]

### 6.2 Root Mean Squared Error (RMSE)

Root Mean Squared Error is the square root of MSE.

\[
RMSE=\sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i-p_i)^2}
\]

### 6.3 Mean Absolute Error (MAE)

Mean Absolute Error measures the average absolute difference between actual labels and predicted positive-class probabilities.

\[
MAE=\frac{1}{N}\sum_{i=1}^{N}|y_i-p_i|
\]

### 6.4 Coefficient of Determination (R²)

The Coefficient of Determination is calculated using:

\[
R^2=1-\frac{\sum_{i=1}^{N}(y_i-p_i)^2}
{\sum_{i=1}^{N}(y_i-\bar{y})^2}
\]

Where:

- \(y_i\) represents the actual binary classification label.
- \(p_i\) represents the predicted probability of the seizure class.
- \(\bar{y}\) represents the mean of the actual labels.
- \(N\) represents the number of evaluated samples.

The R² value is used as a probability-based regression-style comparison measure and should be interpreted alongside classification metrics.

## 7. Overall Performance Comparison

The implementation generates separate bar graphs to compare the overall performance metrics of the four optimization approaches.

The following figures are generated:

- Mean Squared Error Comparison
- Root Mean Squared Error Comparison
- Mean Absolute Error Comparison
- Coefficient of Determination (R²) Comparison

These figures provide an overall view of the differences between optimized Transformer models.

## 8. Sample-Wise Error Analysis

The implementation also calculates error values for individual EEG test recordings.

The following quantities are derived:

### 8.1 Sample-Wise Squared Error

\[
SE_i=(p_i-y_i)^2
\]

### 8.2 Sample-Wise Absolute Error

\[
AE_i=|p_i-y_i|
\]

### 8.3 Sample-Wise True-Class Confidence

The probability assigned to the actual class can be examined for each EEG recording.

For healthy recordings, this corresponds to the predicted healthy-class probability. For seizure recordings, it corresponds to the predicted seizure-class probability.

This measure helps investigate how confidently each model assigns probabilities to the actual classification categories.

**Note:** The current script's variables named `R2_*_f` store true-class probabilities rather than per-recording R² values. They should be renamed and their plot labels updated to reflect true-class confidence. Also, per-recording RMSE and MAE are mathematically identical in the current implementation because each recording contains a single error value.

## 9. Required Input Files

The visualization script requires the following saved MATLAB model artifacts:

```text
APSO_RESULT_Model4.mat
HBO_RESULT_01.mat
PSO_RESULT_S1.mat
BOHB_RESULT_01_S1.mat
```

These files must contain the variables required by the visualization script.

### Expected MATLAB Variables

| Model | Network | Training Information | Test Inputs | Test Labels |
|---|---|---|---|---|
| APSO | `net_APSO` | `info_APSO` | `XTest_APSO` | `YTest_APSO` |
| BOHB | `net_BOHB` | `info_BOHB` | `XTest_BOHB` | `YTest_BOHB` |
| HBO | `net_HBO` | `info_HBO` | `XTest_HBO` | `YTest_HBO` |
| PSO | `net_PSO` | `info_PSO` | `XTest_PSO` | `YTest_PSO` |

The training information structures must contain the relevant `TrainingAccuracy` and `TrainingLoss` fields.

The `.mat` files must be accessible through the MATLAB working directory or MATLAB path before execution.

The raw EEG dataset does not need to be loaded again when all required model and test-data variables are available in the saved artifacts.

## 10. Visualization Settings

The implementation uses consistent formatting to provide readable and comparable research figures.

| Setting | Configuration |
|---|---|
| Figure Background | White |
| Font | Times New Roman |
| Default Font Size | 13 |
| Line Width | 2 |
| Figure Resolution | 600 DPI |
| Output Format | PNG |

Separate colors are assigned to each optimization method to maintain consistent visual identification.

## 11. Generated Figures

The current implementation generates the following categories of figures.

### Training Performance

1. Training Accuracy Comparison
2. Training Loss Comparison

### Overall Evaluation Metrics

3. MSE Comparison
4. RMSE Comparison
5. MAE Comparison
6. R² Comparison

### Sample-Wise Analysis

7. Sample-Wise MSE Comparison
8. Sample-Wise RMSE Comparison
9. Sample-Wise MAE Comparison
10. Sample-Wise True-Class Confidence Comparison (after correcting the current R²-related variable names and labels)

All generated figures are exported using the following filename pattern:

```text
ERROR_*.png
```

The export resolution is configured to 600 DPI.

## 12. Software Requirements

The visualization implementation requires:

- MATLAB
- MATLAB Deep Learning Toolbox for model prediction and classification
- Saved trained Transformer model artifacts
- Compatible MATLAB model information structures

The main MATLAB functions used include:

- `load`
- `classify`
- `predict`
- `mean`
- `sqrt`
- `sum`
- `plot`
- `bar`
- `legend`
- `grid`
- `exportgraphics`

## 13. How to Run

### Step 1: Obtain the Source Code

Download or clone the research repository.

### Step 2: Prepare the Required Model Artifacts

Place the following files in an accessible MATLAB directory:

```text
APSO_RESULT_Model4.mat
HBO_RESULT_01.mat
PSO_RESULT_S1.mat
BOHB_RESULT_01_S1.mat
```

### Step 3: Configure MATLAB

Open MATLAB and navigate to the directory containing the visualization script.

Ensure that the four saved model artifacts are accessible through the current working directory or MATLAB path.

### Step 4: Run the Visualization Script

Execute:

```matlab
PerformanceMetrics_Visualization
```

The script loads the model artifacts, calculates evaluation metrics, generates comparative figures, and exports the resulting visualizations.

## 14. Reproducibility and Evaluation Considerations

For meaningful comparisons, all four optimization approaches should use:

- The same independent test recordings.
- Identical ground-truth labels.
- Consistent preprocessing procedures.
- Consistent sample ordering.
- The same positive-class definition.

The probability column corresponding to the seizure class must be identified using the actual class ordering of each trained model rather than assuming that the second prediction column always represents the seizure class.

The independent test dataset must not have been used for hyperparameter optimization, validation-based model selection, or other training decisions.

All reported metrics should be calculated from verified predictions and corresponding ground-truth labels.

## 15. Directory Structure

```text
visualization/
│
├── README.md
│
└── PerformanceMetrics_Visualization.m
```

## 16. Research Context

This visualization component supports a comparative research investigation of optimization methods for Transformer-based EEG seizure detection.

By combining training-performance graphs, probability-based error metrics, and sample-wise visualizations, the implementation provides a common framework for examining the performance characteristics of APSO, BOHB, HBO, and PSO.

The resulting figures can support comparative analysis, research documentation, and scientific reporting.

---

**Project:** Transformer-Based EEG Seizure Detection

**Category:** Performance Visualization and Comparative Analysis

**Programming Language:** MATLAB

**Research Areas:** Deep Learning, EEG Signal Processing, Transformer Networks, Performance Evaluation, and Intelligent Systems.
