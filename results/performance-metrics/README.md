# Comparative Performance Metrics

## 1. Overview

This directory contains comparative performance visualizations for four Transformer-based deep learning models optimized using APSO, BOHB, HBO, and PSO.

The figures present probability-based prediction-error measures and classification-related evaluation results obtained from the saved model artifacts.

The primary objective is to provide a quantitative and visual comparison of the optimized Transformer models.

## 2. Evaluated Optimization Methods

| Model | Full Name |
|---|---|
| APSO | Adaptive Particle Swarm Optimization |
| BOHB | Bayesian Optimization and Hyperband |
| HBO | Hyperband Optimization |
| PSO | Particle Swarm Optimization |

## 3. Evaluation Metrics

The comparative analysis includes the following metrics.

### 3.1 Mean Squared Error (MSE)

MSE measures the average squared difference between actual binary labels and predicted positive-class probabilities.

\[
MSE=\frac{1}{N}\sum_{i=1}^{N}(y_i-p_i)^2
\]

### 3.2 Root Mean Squared Error (RMSE)

RMSE is the square root of the Mean Squared Error.

\[
RMSE=\sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i-p_i)^2}
\]

### 3.3 Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual labels and predicted positive-class probabilities.

\[
MAE=\frac{1}{N}\sum_{i=1}^{N}|y_i-p_i|
\]

### 3.4 Coefficient of Determination (R²)

The coefficient of determination is calculated as:

\[
R^2=1-\frac{\sum_{i=1}^{N}(y_i-p_i)^2}
{\sum_{i=1}^{N}(y_i-\bar y)^2}
\]

Where:

- \(y_i\) represents the actual binary classification label.
- \(p_i\) represents the predicted probability of the positive class.
- \(\bar y\) represents the mean of the actual labels.
- \(N\) represents the number of evaluated samples.

For this implementation, R² is a regression-style measure applied to binary labels and predicted probabilities. It should be interpreted alongside classification metrics such as accuracy, precision, recall, and F1-score.

### 3.5 Cross-Entropy Loss

Cross-Entropy Loss evaluates the difference between actual binary labels and predicted class probabilities.

\[
L=-\frac{1}{N}\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
\]

A lower cross-entropy value indicates better probabilistic predictions, provided that the evaluation data and probability definitions are consistent.

### 3.6 Absolute Error

Absolute Error measures the absolute difference between the predicted positive-class probability and the actual binary label.

\[
AE_i=|p_i-y_i|
\]

## 4. Included Performance Visualizations

The directory is intended to contain the following comparative figures.

### Overall Performance Metrics

- Mean Squared Error Comparison
- Root Mean Squared Error Comparison
- Mean Absolute Error Comparison
- Coefficient of Determination (R²) Comparison

### Additional Error Analysis

- Cross-Entropy Test Loss Comparison
- Absolute Error Comparison

### Sample-Wise Analysis

- Sample-Wise MSE
- Sample-Wise MAE
- Sample-Wise Cross-Entropy Loss
- Sample-Wise True-Class Confidence

The sample-wise true-class confidence visualization represents the probability assigned to the actual class. It is not a per-sample R² metric.

## 5. Source MATLAB Scripts

The performance figures are generated using the following scripts:

```text
src/evaluation/CrossEntropy_AbsoluteError_Analysis.m

src/visualization/PerformanceMetrics_Visualization.m
```

The first script calculates Cross-Entropy Loss and Absolute Error.

The second script calculates MSE, RMSE, MAE, and overall R², and generates the corresponding comparative visualizations.

## 6. Recommended Figure Organization

```text
performance-metrics/
│
├── README.md
│
├── MSE_Comparison.png
├── RMSE_Comparison.png
├── MAE_Comparison.png
├── R2_Comparison.png
│
├── CrossEntropy_Loss_Comparison.png
└── Absolute_Error_Comparison.png
```

Additional sample-wise figures may be included in a separate subfolder when available.

## 7. Figure Generation and Export

The MATLAB visualization scripts use publication-oriented settings:

- White figure backgrounds.
- Times New Roman typography.
- Consistent model-specific colors.
- Comparative bar graphs.
- Sample-wise line plots.
- High-resolution PNG export at 600 DPI.

The current source scripts use dynamic output filename patterns:

```text
ERROR_*.png
Figure_*.png
```

The exported images should be identified and renamed descriptively before being placed in this directory.

## 8. Interpretation and Evaluation Considerations

All four optimization approaches should be evaluated using:

- The same independent test recordings.
- Consistent ground-truth labels.
- Identical preprocessing.
- Consistent sample ordering.
- The correct probability column for the seizure class.

The independent test set must not be used during hyperparameter optimization or validation-based model selection.

If the previously saved results used test samples for validation, they should not be presented as independent test results. In that case, the models and figures must be regenerated using a proper data-partitioning protocol.

The MATLAB implementation should also handle invalid numerical values correctly. NaN or Inf loss values should not be silently replaced with zero.

## 9. Directory Structure

```text
performance-metrics/
│
├── README.md
│
├── MSE_Comparison.png
├── RMSE_Comparison.png
├── MAE_Comparison.png
├── R2_Comparison.png
├── CrossEntropy_Loss_Comparison.png
└── Absolute_Error_Comparison.png
```

## 10. Research Context

These performance visualizations support a comparative investigation of optimization strategies for Transformer-based EEG seizure detection.

The metrics provide complementary information about prediction errors and probability-based model performance.

They should be considered together with classification metrics, confusion matrices, training curves, and independent test evaluation.

---

**Project:** Transformer-Based EEG Seizure Detection

**Category:** Comparative Performance Evaluation

**Models:** APSO, BOHB, HBO, and PSO

**Figure Format:** PNG

**Resolution:** 600 DPI
