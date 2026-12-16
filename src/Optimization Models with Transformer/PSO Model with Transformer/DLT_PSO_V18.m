% =========================================================================
% PROJECT       : Transformer-Based EEG Seizure Detection
% SCRIPT        : DLT_PSO_V18.m
% OPTIMIZATION  : Particle Swarm Optimization (PSO)
% LANGUAGE      : MATLAB
%
% DESCRIPTION:
% This script implements Particle Swarm Optimization (PSO) for
% hyperparameter optimization of a Transformer-based deep learning
% model designed for binary classification of EEG signals.
%
% The MATLAB particleswarm optimizer searches for promising
% Transformer configurations by minimizing an F1-score-based
% objective function.
%
% ======================= OPTIMIZATION WORKFLOW ==========================
% 1. Load healthy and seizure EEG recordings.
% 2. Apply the configured sequence-length reduction.
% 3. Shuffle the EEG dataset and assign classification labels.
% 4. Prepare training and evaluation data.
% 5. Define PSO hyperparameter search bounds.
% 6. Initialize the particle swarm.
% 7. Evaluate candidate configurations using the fitness function.
% 8. Train Transformer models for candidate evaluation.
% 9. Calculate Precision, Recall, and F1-score.
% 10. Minimize the objective function (1 - F1-score).
% 11. Identify the best hyperparameter configuration.
% 12. Train the final Transformer model using the selected parameters.
% 13. Evaluate model performance and save the trained model.
%
% ======================= PSO CONFIGURATION ==============================
% Number of optimized hyperparameters : 6
% Swarm Size                          : 10
% Maximum PSO Iterations               : 6
% Candidate Evaluation Epochs          : 2
% Final Training Epochs                : 15
% Dataset Reduction Setting            : 1041
% Training Ratio                       : 0.80
%
% ======================= HYPERPARAMETER SEARCH SPACE ====================
% Hidden Dimension : [64, 256]
% Feedforward Size : [256, 512]
% Attention Heads  : [4, 8]
% Dropout Rate     : [0.2, 0.4]
% Batch Size       : [6, 12]
% Learning Rate    : [1e-3, 1e-2]
%
% ======================= OPTIMIZATION OBJECTIVE ========================
% Fitness Function : fitnessFunction.m
% Objective        : Minimize (1 - F1-score)
%
% ======================= SUPPORTING FILES ===============================
% 1. fitnessFunction.m
% 2. trainTransformerModel.m
%
% ======================= DATA REQUIREMENTS ==============================
% The dataset must contain two subdirectories:
%   - healthy
%   - seizure
%
% Each directory should contain EEG recordings in .txt format.
% Update datasetPath according to the local dataset directory.
%
% ======================= OUTPUT =========================================
% PSO_Final_Model_S1.mat
%
% ======================= COMPUTATIONAL ENVIRONMENT ======================
% Optimization and Transformer training are configured to execute
% using MATLAB's available CPU-based computational environment.
%
% =========================================================================
clc; clear; close all;
disp('Started PSO Optimization...');

shrinkfreq = 1041;
trainRatio = 0.8;

%% 1. Set Dataset Path
datasetPath = 'D:\UoP Time line\My Research\EEG subset';
healthyPath = fullfile(datasetPath,'healthy'); 
seizurePath = fullfile(datasetPath,'seizure');

healthyFiles = dir(fullfile(healthyPath,'*.txt')); 
seizureFiles = dir(fullfile(seizurePath,'*.txt'));

%% 2. Load EEG Data
signal = []; label = [];
for i = 1:length(healthyFiles)
    data = readmatrix(fullfile(healthyFiles(i).folder, healthyFiles(i).name));
    data = data (1:shrinkfreq, :);
    signal = cat(3,signal,data);
    label = [label;0];
end
for i = 1:length(seizureFiles)
    data = readmatrix(fullfile(seizureFiles(i).folder, seizureFiles(i).name));
    data = data (1:shrinkfreq, :);
    signal = cat(3,signal,data);
    label = [label;1];
end

%% 3. Shuffle Dataset
% rng(1);
idx = randperm( length(label) );
signal = signal (:,:,idx);
label = label (idx);

%% 4. Split Dataset
numSamples = size(signal,3);
numTrain = round(trainRatio*numSamples);

XTrain_raw = signal(:,:,1:numTrain);
YTrain_raw = label(1:numTrain);

XTest_raw = signal(:,:,numTrain+1:end);
YTest_raw = label(numTrain+1:end);

%% 5. Convert to cell arrays (full sequences)
numTrainSamples = size(XTrain_raw,3);
XTrain = cell(numTrainSamples,1);
for i = 1:numTrainSamples
    XTrain{i} = XTrain_raw(:,:,i)';  % [1 x TimeSteps]
end
YTrain = categorical(YTrain_raw);

numTestSamples = size(XTest_raw,3);
XTest = cell(numTestSamples,1);
for i = 1:numTestSamples
    XTest{i} = XTest_raw(:,:,i)';
end
YTest = categorical(YTest_raw);
%% ================= PSO SETTINGS =================

hparameters = 6;

lb = [64, 256, 4, 0.2, 6, 1e-3];
ub = [256, 512, 8, 0.4, 12, 1e-2];

options = optimoptions('particleswarm', ...
    'SwarmSize', 10, ... % no of configs
    'MaxIterations', 6, ...
    'Display','iter');

%% ================= RUN PSO =================

[xBest,fval] = particleswarm( ...
    @(x) fitnessFunction(x,XTrain,YTrain,XTest,YTest), ...
    hparameters, lb, ub, options);

disp("Best Parameters:");
disp(xBest);

%% ================= FINAL TRAINING =================

params.hiddenSize = round(xBest(1));
params.ffnSize    = round(xBest(2));
params.numHeads   = round(xBest(3));
params.dropout    = xBest(4);
params.batchSize  = round(xBest(5));
params.learnRate  = xBest(6);

maxEpochs = 15;
ValFrequency = 50;
showPlots = true;

[bestNet, info] = trainTransformerModel( ...
    params,XTrain,YTrain,XTest,YTest,ValFrequency,maxEpochs,showPlots);

%% ================= TEST PERFORMANCE =================

YPredTest = classify(bestNet,XTest);
testAcc = mean(YPredTest == YTest);

disp(['Final Test Accuracy: ', num2str(testAcc*100),' %']);
save('PSO_Final_Model_S1.mat');
disp('PSO Optimization Completed.');