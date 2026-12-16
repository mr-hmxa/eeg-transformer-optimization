# APSO-Based Transformer Model for EEG Seizure Detection

## 1. Overview

This directory contains the MATLAB implementation of an Adaptive Particle Swarm Optimization (APSO) algorithm integrated with a Transformer-based deep learning model for epileptic seizure detection using EEG signals.

The primary objective of this implementation is to optimize Transformer model hyperparameters through an adaptive population-based optimization strategy and evaluate their impact on model performance.

The implementation is part of a broader research study investigating optimization techniques for improving deep learning-based EEG classification.

## 2. Research Objective

The main objectives of this implementation are:

- To develop a Transformer-based deep learning model for EEG signal classification.
- To employ Adaptive Particle Swarm Optimization for automated hyperparameter optimization.
- To explore promising model configurations through population-based search.
- To evaluate candidate configurations using a fitness-based optimization process.
- To preserve intermediate optimization results during computationally intensive experiments.

## 3. Dataset and Preprocessing

The research uses EEG signals from the Bonn EEG dataset, specifically the A and E subsets, for binary classification.

The classification task distinguishes between:

- **Class 0:** Healthy EEG signals.
- **Class 1:** Epileptic seizure EEG signals.

The original dataset contained approximately 4,098 samples. Due to computational constraints and the substantial training time associated with the full dataset, a reduced dataset configuration was adopted for experimentation.

The implementation uses the following setting:

```matlab
shrinkfreq = 1041;
```

This setting was introduced to make the computational workload more manageable while conducting optimization experiments.

**Note:** The dataset is not included in this repository. Users must obtain the dataset separately and configure the corresponding local dataset path.

## Dataset Source

The EEG recordings used in this research were obtained from the Bonn EEG Dataset.

Official Download: https://www.upf.edu/web/ntsa/downloads/-/asset_publisher/xvT6E4pczrBw/content/2001-indications-of-nonlinear-deterministic-and-finite-dimensional-structures-in-time-series-of-brain-electrical-activity-dependence-on-recording-regi

Dataset Reference:
Andrzejak et al. (2001), Physical Review E, 64, 061907.

## 4. APSO Optimization Methodology

Adaptive Particle Swarm Optimization is used to search for promising Transformer hyperparameter configurations.

The algorithm maintains a population of particles, where each particle represents a candidate configuration. Candidate solutions are evaluated through the model-training process, and the optimization procedure updates particle positions based on their performance and the algorithm's adaptive search mechanism.

The implementation maintains candidate fitness information and searches for configurations that improve the selected optimization objective.

The overall optimization workflow includes:

1. Initialization of the particle population.
2. Decoding particle representations into Transformer hyperparameters.
3. Training and evaluating candidate Transformer configurations.
4. Calculation of candidate fitness.
5. Updating particle positions and optimization information.
6. Maintaining and comparing promising candidate models.
7. Saving intermediate optimization information and final results.

### Hyperparameter Optimization

The broader research investigates Transformer hyperparameters such as:

- Learning rate
- Number of attention heads
- Number of Transformer layers
- Hidden dimension
- Batch size
- Dropout rate

The exact search-space definitions and constraints for this APSO implementation are specified in the MATLAB source code.

## 5. Experimental Configuration

The uploaded APSO implementation uses the following main configuration:

| Parameter                             | Value |
|                                       |       |
| Optimization algorithm                | APSO |
| Number of particles                   | 10 |
| Number of iterations                  | 6 |
| Maximum training epochs               | 15 |
| Number of top candidate models        | 4 |
| Dataset reduction setting             | 1041 |

These values represent the configuration used in the current implementation. Other settings, including model architecture and optimization constraints, are defined in the source files.

## 6. Computational Reliability and Checkpointing

Training and optimization experiments are computationally intensive and can require several hours of continuous execution.

During experimentation, individual training sessions frequently required approximately 8–12 hours. Unexpected laptop shutdowns, system hangs, or interruptions could result in the loss of intermediate computational progress.

To address this issue, periodic saving mechanisms were incorporated into the implementation.

These mechanisms help preserve intermediate optimization information and training outputs at different stages of execution.

The checkpointing approach improves experiment reliability by reducing the risk of losing previously generated results during long-running computational processes.

## 7. Project Structure

```text
APSO Model with Transformer/
│
├── README.md
│
├── APSO_Research_Grade.m
│
├── decodeParticle.m
│
├── findWorstTopModelIndex.m
│
├── isBetter.m
│
├── repairHeadConstraint.m
│
└── trainTransformerModel.m
```

### Source File Descriptions

| File                            | Description |
|---                              |---|
| `APSO_Research_Grade.m`         | Main script coordinating APSO optimization and Transformer-based experiments. |
| `decodeParticle.m`              | Decodes particle representations into candidate hyperparameter configurations. |
| `findWorstTopModelIndex.m`      | Identifies the weakest candidate within the maintained top-model collection. |
| `isBetter.m`                    | Compares candidate solutions based on their optimization performance. |
| `repairHeadConstraint.m`        | Repairs attention-head-related constraints in candidate configurations. |
| `trainTransformerModel.m`       | Handles Transformer model training and the associated evaluation process. |

## 8. Software Requirements

- MATLAB
- MATLAB Deep Learning Toolbox
- A computer with sufficient memory and computational resources for Transformer training.

The MATLAB release should support the deep learning layers and functions used in the implementation.

## 9. How to Run

1. Download or obtain the required Bonn EEG dataset separately.
2. Extract the dataset into an appropriate local directory.
3. Open the project in MATLAB.
4. Update the dataset directory in `APSO_Research_Grade.m` to match your local dataset location.
5. Ensure that all supporting MATLAB function files are accessible in the MATLAB working directory or MATLAB path.
6. Review the experimental configuration before execution.
7. Run `APSO_Research_Grade.m` to start the optimization procedure.

**Important:** Training time depends on the dataset configuration, computer hardware, MATLAB environment, and selected model parameters.

## 10. Reproducibility and Research Notes

This repository provides the MATLAB source implementation of the APSO-based Transformer optimization workflow.

For reproducible experiments, users should maintain consistent dataset partitions, preprocessing procedures, model configurations, and evaluation protocols.

Intermediate outputs and optimization artifacts should be preserved for experiment tracking and subsequent analysis.

The dataset itself and any third-party materials remain subject to their respective usage and distribution conditions.

## 11. Research Context

This implementation contributes to a comparative investigation of optimization strategies for Transformer-based EEG seizure detection.

The broader research explores approaches including:

- Adaptive Particle Swarm Optimization (APSO)
- Particle Swarm Optimization (PSO)
- Hyperband Optimization (HBO)
- Bayesian Optimization and Hyperband (BOHB)

Each optimization approach is maintained as a separate implementation within the broader research project.

---

**Project:** Transformer-Based EEG Seizure Detection

**Implementation:** Adaptive Particle Swarm Optimization (APSO)

**Language:** MATLAB

**Research Area:** Deep Learning, EEG Signal Processing, Transformer Networks, and Metaheuristic Optimization.
