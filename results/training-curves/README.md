# Training Performance Curves

## 1. Overview

This directory contains training performance visualizations of four Transformer-based deep learning models optimized using different hyperparameter optimization strategies for EEG seizure detection.

The figures provide a comparative view of the training behavior of the following models:

- Adaptive Particle Swarm Optimization (APSO)
- Bayesian Optimization and Hyperband (BOHB)
- Hyperband Optimization (HBO)
- Particle Swarm Optimization (PSO)

The primary purpose is to visualize how the optimized Transformer configurations behave during model training.

## 2. Visualization Objectives

The training curves support the investigation of:

- Training accuracy behavior across optimization approaches.
- Training loss progression during model training.
- Comparative learning behavior of optimized Transformer models.
- Differences in training performance among the four optimization strategies.

## 3. Included Visualizations

### 3.1 Training Accuracy Comparison

This figure compares the recorded training accuracy values of the four optimized Transformer models.

It provides a visual representation of their classification performance during training.

### 3.2 Training Loss Comparison

This figure compares the training loss values recorded during model training.

It helps examine the loss progression and training behavior of different optimized configurations.

## 4. Evaluated Models

| Model | Optimization Method |
|---|---|
| APSO | Adaptive Particle Swarm Optimization |
| BOHB | Bayesian Optimization and Hyperband |
| HBO | Hyperband Optimization |
| PSO | Particle Swarm Optimization |

Consistent model-specific colors are used to distinguish the optimization approaches across the comparative visualizations.

## 5. Source MATLAB Script

The training curves are generated using:

```text
src/visualization/PerformanceMetrics_Visualization.m
```

The script loads the saved model artifacts and extracts the following training information:

- `TrainingAccuracy`
- `TrainingLoss`

The information is obtained from the saved training records associated with each optimized model.

## 6. Figure Generation

The visualization script generates separate figures for:

1. Training Accuracy Comparison
2. Training Loss Comparison

The figures use publication-oriented formatting, including:

- White figure backgrounds.
- Times New Roman font.
- Consistent model-specific colors.
- Defined line widths and markers.
- Grid and axis formatting.
- High-resolution PNG export at 600 DPI.

The current MATLAB script exports figures using the filename pattern:

```text
ERROR_*.png
```

For this directory, the generated training figures should be identified and renamed descriptively before uploading.

Recommended filenames:

```text
Training_Accuracy_Comparison.png
Training_Loss_Comparison.png
```

## 7. Interpretation and Research Considerations

Training accuracy and training loss provide information about the learning behavior of the models.

However, training performance alone does not establish generalization capability.

The training curves should be interpreted alongside independent validation and test performance, classification metrics, and error analysis.

All four models should use compatible training-history definitions and comparable experimental conditions before their curves are directly compared.

## 8. Directory Structure

```text
training-curves/
│
├── README.md
├── Training_Accuracy_Comparison.png
└── Training_Loss_Comparison.png
```

## 9. Research Context

These visualizations support the comparative investigation of Transformer-based EEG seizure detection using APSO, BOHB, HBO, and PSO.

They provide graphical evidence of training behavior and complement the evaluation metrics and confusion matrices maintained in other result directories.

---

**Project:** Transformer-Based EEG Seizure Detection

**Category:** Training Performance Visualization

**Models:** APSO, BOHB, HBO, and PSO

**Figure Format:** PNG

**Resolution:** 600 DPI
