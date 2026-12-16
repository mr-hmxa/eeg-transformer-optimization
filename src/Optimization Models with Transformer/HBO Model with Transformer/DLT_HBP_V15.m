% =========================================================================
% PROJECT       : Transformer-Based EEG Seizure Detection
% SCRIPT        : DLT_HBP_V15.m
% OPTIMIZATION  : Hyperband Optimization (HBO)
% LANGUAGE      : MATLAB
%
% DESCRIPTION:
% This script implements Hyperband Optimization (HBO) for hyperparameter
% optimization of a Transformer-based deep learning model for binary
% classification of EEG signals.
%
% The implementation employs random hyperparameter configuration
% generation, bracket-based resource allocation, and successive halving
% to identify promising Transformer model configurations.
%
% ======================= OPTIMIZATION WORKFLOW ==========================
% 1. Load healthy and seizure EEG recordings.
% 2. Apply the configured sequence-length reduction.
% 3. Shuffle the dataset and prepare classification labels.
% 4. Divide the dataset into training and evaluation partitions.
% 5. Generate unique random hyperparameter configurations.
% 6. Initialize Hyperband brackets and training budgets.
% 7. Train candidate Transformer configurations.
% 8. Evaluate candidate performance using the defined scoring function.
% 9. Apply successive halving to retain promising configurations.
% 10. Save intermediate checkpoints and bracket-level results.
% 11. Identify the best-performing configuration across the brackets.
% 12. Preserve final optimization results and training information.
%
% ======================= EXPERIMENTAL SETTINGS ==========================
% Dataset reduction setting : 1041
% Training ratio            : 80:20
% Maximum training epochs   : 15
% Reduction factor          : 3
% Validation frequency      : 5
% Alpha                     : 0.4
% Beta                      : 0.6
% Execution environment     : CPU
%
% ======================= HYPERPARAMETER SEARCH SPACE ====================
% Hidden dimension          : [64, 128, 256]
% Attention heads           : [4, 8]
% Feedforward multiplier    : [2, 4]
% Learning rate             : [1e-4, 1e-3, 1e-2]
% Dropout                   : [0.2, 0.3]
% Batch size                : 8
%
% ======================= SUPPORTING FUNCTIONS ===========================
% 1. sampleRandomConfigs.m
% 2. trainTransformerModel.m
%
% ======================= DATA REQUIREMENTS ==============================
% The dataset must contain two subdirectories:
%   - healthy
%   - seizure
%
% Each directory should contain EEG recordings in .txt format.
% Update the datasetPath variable according to your local directory.
%
% ======================= OUTPUT FILES ===================================
% - Hyperband_Checkpoint_15_3_*.mat
% - Brackets_15_3_*.mat
% - Hyperband_FinalResults_15_3.mat
%
% ======================= COMPUTATIONAL RELIABILITY ======================
% Checkpointing and intermediate result-saving mechanisms are incorporated
% to preserve optimization progress during computationally intensive
% training experiments and reduce potential data loss from interruptions.
%
% =========================================================================
clc; clear; close all;
disp('Started Hyperband Evaluation...');
% samplefreq = 173.61;
shrinkfreq = 1041;

% Hyperband Control Parameters
trainRatio = 0.8;
maxEpochs = 15;          
red_factor = 3;          % The reduction factor controls how many candidate configurations are retained after each successive-halving round.
MinValFrequency = 5;     % validation frequency for training
alpha = 0.4;   % for validation control
beta  = 0.6;   % for training accuracy control

%% 1. Set Dataset Path
datasetPath = 'Entre your exact Dataset Path';
healthyPath = fullfile(datasetPath,'healthy'); % Generate complete Path of file
seizurePath = fullfile(datasetPath,'seizure');

healthyFiles = dir(fullfile(healthyPath,'*.txt')); % The dir function returns a list of files in the specified folder that match the given pattern.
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

%% Hyperband Algorithm
brackets = floor(log(maxEpochs)/log(red_factor)); % maximum number of brackets which Hyperband will try 
existingKeys = {};  % keep track of unique configs
allResults = [];  % store all bracket results

for s = brackets:-1:0       % from largest bracket to smallest bracket 
    no_configs = ceil(2*(brackets+1)/(s+1) * red_factor^s);   % number of configs for this bracket--9
    Epoches = maxEpochs * red_factor^(-s);
    % Logic:
            % Large s → fewer configs, more epochs
            % Small s → more configs, fewer epochs

    % Generate n unique random configs
    configs = sampleRandomConfigs(no_configs, existingKeys);
    
    for i_round = 0:s % Inner loop – Successive Halving rounds
        n_i = floor(no_configs * red_factor^(-i_round)); % training configs of this round (top configs survive from previous round)
        r_i = ceil(Epoches * red_factor^i_round);  % epochs for this round up to nearest integer

        % Sequential training for memory safety
        results_round = struct([]);
        for j = 1:length(configs)

            if r_i == maxEpochs
                Pmode = true;
            else
                Pmode = false;
            end

            % fprintf('Training config %d/%d for %d epochs\n', j, length(configs), r_i);
            fprintf('Bracket:%d | Round:%d | Training Config %d/%d for %d epochs\n', s, i_round, j, length(configs), r_i);
            try
                [net, info] = trainTransformerModel (configs(j), XTrain, YTrain, XTest, YTest, MinValFrequency, r_i, Pmode);
                trainAcc    = mean (info.TrainingAccuracy);
                ValAccuracy = info.FinalValidationAccuracy;
                score       = alpha * (ValAccuracy/100) + beta  * (trainAcc/100);

            catch ME
                warning('Training failed for config %d: %s', j, ME.message);
                ValAccuracy = 0; trainAcc = 0;
                score = -inf; net = []; info = [];
            end

            results_round(j).Configurations     = configs(j);
            results_round(j).ValidationAccuracy = ValAccuracy;
            results_round(j).TrainingAccuracy   = trainAcc;
            results_round(j).score      = score;
            results_round(j).net        = net;
            results_round(j).info       = info;

            % ===== Save only max epoch rounds to allResults =====
            if i_round == s   % last round of this bracket → max epochs
                allResults = [allResults, results_round];
            end
            
        end

        % ===== Score-based selection =====
        [~, sortIdx] = sort([results_round.score], 'descend');
        topresultC         = ceil(length(configs)/red_factor);
        configs      = configs(sortIdx(1:topresultC));

        % Save after each round
        disp('Next Round...')
        filename = sprintf('Hyperband_Checkpoint_15_3 %d.mat', i_round);  % 1.mat, 2.mat, 3.mat ...
        save(filename)
    end

    disp('Next Bracket Started')
    filename = sprintf('Brackets_15_3_ %d.mat', s);  % 1.mat, 2.mat, 3.mat ...
    save(filename)
end

disp('Out in loop.');
save('Hyperband_FinalResults_15_3.mat');

acc  = [allResults.ValidationAccuracy];
loss = [allResults.TrainingAccuracy];
scorre = [allResults.score];


[~, idx] = unique([acc(:) loss(:) scorre(:)], 'rows', 'stable');
results_unique = allResults(idx);

% % Select final best model across all brackets
[~, bestIdx] = max([results_unique.score]);
bestNet = results_unique(bestIdx).net;
bestInfo = results_unique(bestIdx).info;
disp('Hyperband search completed.');

figure;
plot(bestInfo.TrainingLoss)
figure;
plot(bestInfo.TrainingAccuracy)

% %......... Select only top 3 models.........
[~, sortresult] = sort([results_unique.ValidationAccuracy], 'descend');
topresultC         = 3;
configs_new      = results_unique(sortresult(1:topresultC));

%.......... plot and analysis of any row in top (3) results...........
for rr = 1: topresultC
    result_12 = configs_new(1);
    info_12  = result_12.info;
    figure;
    subplot(2,1,1);
    plot(info_12.TrainingAccuracy)
    subplot(2,1,2);
    plot(info_12.TrainingLoss)
end
