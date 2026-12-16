% =========================================================================
% PROJECT     : Transformer-Based EEG Seizure Detection
% FILE        : DLT_BOHB_V18.m
% METHOD      : Bayesian Optimization and Hyperband (BOHB)
% LANGUAGE    : MATLAB
%
% DESCRIPTION:
% This script implements a BOHB-based hyperparameter optimization
% workflow for a Transformer-based deep learning model designed
% for binary classification of EEG signals.
%
% OPTIMIZATION WORKFLOW:
% 1. Initialize candidate hyperparameter configurations.
% 2. Evaluate candidate configurations using Transformer training.
% 3. Maintain optimization history based on candidate losses.
% 4. Generate subsequent configurations using history-guided sampling.
% 5. Apply successive halving to progressively eliminate weaker
%    configurations.
% 6. Preserve bracket results and the final selected model.
%
% EXPERIMENTAL CONFIGURATION:
% Dataset reduction setting : 1041
% Training ratio            : 80%
% Maximum training epochs   : 15
% Hyperband reduction factor: 3
% Validation frequency      : 50
% Alpha                     : 0.4
% Beta                      : 0.6
%
% SUPPORTING FILES:
% - BOHB_Sampler.m
% - BOHB_ModelSampler.m
% - trainTransformerModel.m
%
% DATA REQUIREMENTS:
% The dataset directory must contain separate 'healthy' and
% 'seizure' subdirectories containing EEG text files.
%
% OUTPUT:
% - Intermediate bracket result files (.mat)
% - Final trained BOHB model (.mat)
%
% IMPORTANT:
% Update the dataset path before execution. The current implementation
% passes XTest and YTest as validation data during model training.
% Therefore, this split should not be considered an independent,
% untouched test set.
%
% =========================================================================
clc; clear; close all;
disp('Started BOHB Evaluation...');
%% ===================== BASIC SETTINGS =====================
shrinkfreq = 1041;

trainRatio = 0.8;
maxEpochs = 15;
red_factor = 3;
MinValFrequency = 50;

alpha = 0.4;
beta  = 0.6;

%% ===================== LOAD DATA =====================
datasetPath = 'Replace this with your exact DATASET path';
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
% rng(1)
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

%% ===================== BOHB INITIALIZATION =====================
brackets = floor(log(maxEpochs)/log(red_factor));
historyData = [];   % store [params loss]
allResults = [];

%% ===================== BOHB MAIN LOOP =====================
for s = brackets:-1:0
    
    no_configs = ceil(2*(brackets+1)/(s+1) * red_factor^s);
    Epoches = maxEpochs * red_factor^(-s);
    
    fprintf('\n=== Bracket %d | Configs %d | Initial Epochs %d ===\n', s, no_configs, Epoches);
    
    % --------- BOHB SAMPLING ----------
    if isempty(historyData)
        configs = BOHB_Sampler(no_configs);
    else
        configs = BOHB_ModelSampler(historyData, no_configs);
    end
    
    for i_round = 0:s
        
        n_i = floor(no_configs * red_factor^(-i_round));
        r_i = ceil(Epoches * red_factor^i_round);
        
        results_round = struct([]);
        
        for j = 1:length(configs)

           if r_i == maxEpochs
               Pmode = true;
           else
               Pmode = false;
           end
            
           fprintf('Bracket:%d | Round:%d | Config %d/%d | Epochs:%d\n', ...
                s, i_round, j, length(configs), r_i);
            
           try
                [net, info] = trainTransformerModel( ...
                    configs(j), XTrain, YTrain, ...
                    XTest, YTest, ...
                    MinValFrequency, r_i, Pmode);
                
                trainAcc = mean(info.TrainingAccuracy);
                ValAccuracy = info.FinalValidationAccuracy;
                
                score = alpha*(ValAccuracy/100) + beta*(trainAcc/100);
                loss  = 1 - (ValAccuracy/100);
                
           catch
                score = -inf;
                loss  = 1;
                ValAccuracy = 0;
                trainAcc = 0;
                net = []; info = [];
           end
            
            % -------- STORE HISTORY ----------
            paramVector = [ ...
                configs(j).hiddenSize ...
                configs(j).numHeads ...
                configs(j).ffnSize ...
                configs(j).dropout ...
                configs(j).learnRate ...
                configs(j).batchSize ];
            
            historyData = [historyData; paramVector loss];
            
            % -------- STORE ROUND RESULT ----------
            results_round(j).config = configs(j);
            results_round(j).score  = score;
            results_round(j).net    = net;
            results_round(j).info   = info;


            % Save after each round
            disp('Next Round...')
        end
        
        % -------- SUCCESSIVE HALVING ----------
        [~, sortIdx] = sort([results_round.score],'descend');
        topK = ceil(length(configs)/red_factor);
        configs = configs(sortIdx(1:topK));
        
        disp('Next round Started')
    end
    
    allResults = [allResults results_round];
    disp('Next Bracket Started')
    filename = sprintf('Brackets_18_s1_ %d.mat', s);  % 1.mat, 2.mat, 3.mat ...
    save(filename)
end

%% ===================== FINAL BEST =====================
[~, bestIdx] = max([allResults.score]);
bestNet = allResults(bestIdx).net;
bestInfo = allResults(bestIdx).info;
save ('Trained_BOHB_Model_S1.mat')
disp('BOHB Completed.');