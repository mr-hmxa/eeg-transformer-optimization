% =========================================================================
% PROJECT       : Transformer-Based EEG Seizure Detection
% SCRIPT        : APSO_Research_Grade.m
% OPTIMIZATION  : Adaptive Particle Swarm Optimization (APSO)
% LANGUAGE      : MATLAB
%
% DESCRIPTION:
% This script implements Adaptive Particle Swarm Optimization (APSO)
% for hyperparameter optimization of a Transformer-based deep learning
% model designed for binary classification of EEG signals.
%
% The implementation employs an adaptive particle-swarm search strategy
% to explore candidate Transformer configurations and identify promising
% hyperparameters based on the defined optimization objective.
%
% ======================= OPTIMIZATION WORKFLOW ==========================
% 1. Load and prepare healthy and seizure EEG recordings.
% 2. Apply the configured sequence-length reduction.
% 3. Shuffle the dataset and prepare classification labels.
% 4. Divide the data into the required training and evaluation sets.
% 5. Initialize the APSO particle population.
% 6. Decode particle positions into Transformer hyperparameters.
% 7. Evaluate candidate configurations through Transformer training.
% 8. Calculate the fitness of candidate solutions.
% 9. Adapt particle movement during the optimization process.
% 10. Update personal-best and global-best solutions.
% 11. Maintain and compare the best-performing candidate models.
% 12. Preserve intermediate optimization information.
% 13. Identify the best-performing Transformer configuration.
%
% ======================= EXPERIMENTAL CONFIGURATION =====================
% Dataset Reduction Setting : 1041
% Training Ratio            : 80:20
% Number of Particles       : 10
% Maximum Iterations        : 6
% Maximum Training Epochs   : 15
% Number of Top Models      : 4
%
% ======================= OPTIMIZED HYPERPARAMETERS =====================
% Learning Rate
% Number of Attention Heads
% Number of Transformer Layers
% Hidden Dimension
% Batch Size
% Dropout Rate
%
% Exact search-space boundaries and constraints are defined in the
% main MATLAB implementation.
%
% ======================= SUPPORTING FUNCTIONS ==========================
% 1. decodeParticle.m
% 2. findWorstTopModelIndex.m
% 3. isBetter.m
% 4. repairHeadConstraint.m
% 5. trainTransformerModel.m
%
% ======================= DATA REQUIREMENTS ==============================
% The dataset must contain two subdirectories:
%   - healthy
%   - seizure
%
% Each directory should contain EEG recordings in .txt format.
% Update datasetPath according to the local dataset directory.
%
% ======================= COMPUTATIONAL RELIABILITY ======================
% Periodic checkpointing and result-saving mechanisms are incorporated
% to preserve intermediate optimization information during long-running
% computational experiments and reduce potential data loss caused by
% unexpected system interruptions.
%
% =========================================================================
clc; clear; close all;
disp('Started Research-Grade Adaptive PSO (APSO) Hyperparameter Optimization...');
% Please update the dataset path after then you use this code with no error
%% ===================== GENERAL PARAMETERS =====================
shrinkfreq = 1041;  % Dataset size reduction to 1,041 samples to make training computationally feasible; the original dataset of approximately 4,000 samples required around 10 days of training.
trainRatio   = 0.8;
minEpochs    = 3;
maxEpochs    = 15;
ValFrequency = 50;
% Total Combinations is 216
numParticles = 10;
numIterations = 6;

topN = 4;
%% ===================== APSO CONTROL PARAMETERS =====================
wMax = 0.9;  wMin = 0.4;                 % adaptive inertia weight
c1Max = 2.5; c1Min = 0.5;                % cognitive coeff (TVAC, decreasing)
c2Min = 0.5; c2Max = 2.5;                % social coeff   (TVAC, increasing)

VmaxFrac = 0.5;                          % velocity clamp fraction of dimension range
stagnationLimit = 3;                     % iters without gbest improvement -> diversity restoration
mutationFraction = 0.2;                  % fraction of worst particles mutated on stagnation
mutationSigma    = 0.2;                  % Gaussian mutation strength (fraction of dim range)

optValRatio = 0.2;                       % fraction of TRAINING data reserved as internal
                                         % validation set used ONLY by APSO (test set untouched)

%% ===================== DATASET =====================
datasetPath = 'Enter Dataset Path';

healthyFiles = dir(fullfile(datasetPath,'healthy','*.txt'));
seizureFiles = dir(fullfile(datasetPath,'seizure','*.txt'));

signal = []; label = [];

for i = 1:length(healthyFiles)
    data = readmatrix(fullfile(healthyFiles(i).folder, healthyFiles(i).name));
    data = data(1:shrinkfreq,:);
    signal = cat(3,signal,data);
    label = [label;0];
end

for i = 1:length(seizureFiles)
    data = readmatrix(fullfile(seizureFiles(i).folder, seizureFiles(i).name));
    data = data(1:shrinkfreq,:);
    signal = cat(3,signal,data);
    label = [label;1];
end

rng('shuffle');
idx = randperm(length(label));
signal = signal(:,:,idx);
label = label(idx);

numSamples = size(signal,3);
numTrain = round(trainRatio*numSamples);

XTrain_raw = signal(:,:,1:numTrain);
YTrain_raw = label(1:numTrain);

XTest_raw = signal(:,:,numTrain+1:end);
YTest_raw = label(numTrain+1:end);

XTrain = arrayfun(@(i) XTrain_raw(:,:,i)',1:size(XTrain_raw,3),'UniformOutput',false)';
XTest  = arrayfun(@(i) XTest_raw(:,:,i)',1:size(XTest_raw,3),'UniformOutput',false)';

YTrain = categorical(YTrain_raw);
YTest  = categorical(YTest_raw);

%% ===================== TRAIN / INTERNAL-VALIDATION SPLIT =====================
% XTest / YTest are NEVER used during optimization -> avoids data leakage.
% APSO only ever sees XOptTrain/YOptTrain (for fitting) and XOptVal/YOptVal
% (for computing fitness). The test set is touched exactly once, in the
% FINAL MODEL section at the bottom (unchanged), after hyperparameters
% are already frozen.

numTrainAll  = numel(YTrain);
optPermIdx   = randperm(numTrainAll);
numOptVal    = round(optValRatio * numTrainAll);

optValIdx   = optPermIdx(1:numOptVal);
optTrainIdx = optPermIdx(numOptVal+1:end);

XOptTrain = XTrain(optTrainIdx);
YOptTrain = YTrain(optTrainIdx);
XOptVal   = XTrain(optValIdx);
YOptVal   = YTrain(optValIdx);

fprintf('Internal APSO split -> Train: %d | Val: %d | (Test set: %d, untouched until final eval)\n', ...
    numel(YOptTrain), numel(YOptVal), numel(YTest));

%% ===================== SEARCH SPACE =====================
searchSpace.hiddenSize = [64 128 256];
searchSpace.numHeads   = [4 8];
searchSpace.FFN        = [2 4];
searchSpace.learnRate  = [1e-3 1e-2];
searchSpace.dropout    = [0.2 0.3];
searchSpace.batchSize  = [8 10];

dimFields = {'hiddenSize','numHeads','FFN','learnRate','dropout','batchSize'};
numDims = numel(dimFields);

dimSize = zeros(1,numDims);
for d = 1:numDims
    dimSize(d) = numel(searchSpace.(dimFields{d}));
end

Vmax = VmaxFrac .* dimSize;

hDim  = find(strcmp(dimFields,'hiddenSize'));
nhDim = find(strcmp(dimFields,'numHeads'));

%% ===================== PARTICLE INITIALIZATION =====================
pos      = zeros(numParticles, numDims);
vel      = zeros(numParticles, numDims);
pbestPos = zeros(numParticles, numDims);
pbestFit = -Inf(numParticles,1);
pbestValLoss = Inf(numParticles,1);

for p = 1:numParticles
    for d = 1:numDims
        pos(p,d) = randi(dimSize(d));
        vel(p,d) = (rand-0.5) * 2 * Vmax(d) * 0.1;
    end
    [pos(p,hDim), pos(p,nhDim)] = repairHeadConstraint(pos(p,hDim), pos(p,nhDim), searchSpace);
    pbestPos(p,:) = pos(p,:);
end

gbestPos     = pos(1,:);
gbestFit     = -Inf;
gbestValLoss = Inf;

TopModels = repmat(struct('net',[],'info',[],'params',[],'fitness',-Inf,'valLoss',Inf), topN, 1);

%% ===================== CONVERGENCE HISTORY STORAGE =====================
gbestHistory = -Inf(numIterations,1);
wHistory     = zeros(numIterations,1);
c1History    = zeros(numIterations,1);
c2History    = zeros(numIterations,1);

%% ===================== APSO MAIN LOOP =====================
stagnationCounter = 0;

for iter = 1:numIterations

    % ---- Adaptive parameters (kept exactly as required: adaptive w + TVAC) ----
    w  = wMax  - (wMax-wMin)   * (iter-1)/(numIterations-1+eps);
    c1 = c1Max - (c1Max-c1Min) * (iter-1)/(numIterations-1+eps);
    c2 = c2Min + (c2Max-c2Min) * (iter-1)/(numIterations-1+eps);

    wHistory(iter) = w; c1History(iter) = c1; c2History(iter) = c2;

    fprintf('APSO Iteration %d/%d | w=%.3f c1=%.3f c2=%.3f\n', iter, numIterations, w, c1, c2);

    %% ---- Fitness evaluation (internal validation split only, NEVER XTest) ----
    for p = 1:numParticles
        disp(p);
        params = decodeParticle(pos(p,:), dimFields, searchSpace);

        try
            [net,info] = trainTransformerModel(params, XOptTrain, YOptTrain, XOptVal, YOptVal, ...
                                                ValFrequency, minEpochs, false);
            
            trainAcc = max(info.TrainingAccuracy);
            valAcc   = max(info.ValidationAccuracy);
            fitness = valAcc;  % UNCHANGED fitness formula

            valLoss = min(info.ValidationLoss);
            if isnan(valLoss); valLoss = Inf; end
        catch
            fitness = -Inf; valLoss = Inf;
            net = []; info = [];
        end

        % ---- Personal best (with tie-break) ----
        if isBetter(fitness, valLoss, pbestFit(p), pbestValLoss(p))
            pbestFit(p)     = fitness;
            pbestValLoss(p) = valLoss;
            pbestPos(p,:)   = pos(p,:);
        end

        % ---- Global best (with tie-break) ----
        if isBetter(fitness, valLoss, gbestFit, gbestValLoss)
            gbestFit     = fitness;
            gbestValLoss = valLoss;
            gbestPos     = pos(p,:);
            stagnationCounter = 0;
        end

        % ---- Top-N models (UNCHANGED policy, now with tie-break) ----
        worstIdx = findWorstTopModelIndex(TopModels);
        if isBetter(fitness, valLoss, TopModels(worstIdx).fitness, TopModels(worstIdx).valLoss)
            TopModels(worstIdx).net     = net;
            TopModels(worstIdx).info    = info;
            TopModels(worstIdx).params  = params;
            TopModels(worstIdx).fitness = fitness;
            TopModels(worstIdx).valLoss = valLoss;
        end
    end

    gbestHistory(iter) = gbestFit;

    %% ---- Stagnation check ----
    stagnationCounter = stagnationCounter + 1;
    jumpingOut = stagnationCounter >= stagnationLimit;
    if jumpingOut
        fprintf('  -> Stagnation detected (%d iters no improvement): elite-learning Gaussian mutation.\n', stagnationLimit);
    end
    %% ===== STANDARD PSO VELOCITY & POSITION UPDATE =====
    for p = 1:numParticles
        for d = 1:numDims
            r1 = rand; r2 = rand;

            vel(p,d) = w*vel(p,d) ...
                     + c1*r1*(pbestPos(p,d) - pos(p,d)) ...
                     + c2*r2*(gbestPos(d)   - pos(p,d));

            vel(p,d) = max(min(vel(p,d), Vmax(d)), -Vmax(d));   % velocity clamp

            pos(p,d) = pos(p,d) + vel(p,d);                      % standard position update
            pos(p,d) = max(min(pos(p,d), dimSize(d)), 1);        % clamp to valid index range
        end

        % deterministic repair after the move
        [pos(p,hDim), pos(p,nhDim)] = repairHeadConstraint(round(pos(p,hDim)), round(pos(p,nhDim)), searchSpace);
    end

    %% ===== DIVERSITY RESTORATION: Elite Learning + Gaussian Mutation =====
    % Applied AFTER the standard PSO update, and only to the weakest
    % particles (not the whole swarm) -> preserves the core PSO trajectory
    % for the rest of the swarm while injecting targeted diversity.
    if jumpingOut
        [~, sortIdx] = sort(pbestFit, 'ascend');   % worst particles first
        numMutate = max(1, round(mutationFraction * numParticles));
        mutateIdx = sortIdx(1:numMutate);

        for mi = 1:numel(mutateIdx)
            p = mutateIdx(mi);
            for d = 1:numDims
                % Elite learning: anchor near gbest, perturb with Gaussian noise
                pos(p,d) = gbestPos(d) + mutationSigma * dimSize(d) * randn;
                pos(p,d) = max(min(pos(p,d), dimSize(d)), 1);
            end
            [pos(p,hDim), pos(p,nhDim)] = repairHeadConstraint(round(pos(p,hDim)), round(pos(p,nhDim)), searchSpace);
            vel(p,:) = zeros(1,numDims);   % reset velocity after mutation
        end
        stagnationCounter = 0;
    end
end
save('APSO_Partial_model.mat'); % save the results, because it take long time so we need to sav results time by time

%% ===================== RESULTS =====================
globalBestParams = decodeParticle(gbestPos, dimFields, searchSpace);

fprintf('\nBest APSO Hyperparameters (fitness = %.4f, valLoss = %.4f):\n', gbestFit, gbestValLoss);
disp(globalBestParams);

save('APSO_Research_Grade_Result.mat', 'globalBestParams','gbestFit','gbestValLoss', ...
     'gbestHistory','wHistory','c1History','c2History','TopModels');

%% ===================== FINAL MODEL =====================
[finalNet, finalInfo] = trainTransformerModel(globalBestParams, XTrain, YTrain, XTest, YTest, ...
                                               ValFrequency, maxEpochs, true);

save('Final_APSO_Model.mat');
disp('Research-grade APSO optimization completed.');
