function [net, info] = trainTransformerModel(params, XTrain, YTrain, XVal, YVal, ValFrequency, maxEpochs, showPlots)
    % Train a simplified transformer model for EEG classification
    
    % ===================== PLOT CONTROL =====================
    if showPlots
        plotMode = 'training-progress';
    else
        plotMode = 'none';
    end
    
    % ===================== MODEL PARAMETERS =====================
    modelHiddenSize = params.hiddenSize;
    feedforwardSize = params.ffnSize;
    numHeads = params.numHeads;
    dropRate = params.dropout;
    
    keyDim = modelHiddenSize / numHeads;
    numClasses = 2;
    % ===================== NETWORK =====================
    layers = layerGraph();
    
    % Input layer
    layers = addLayers(layers, sequenceInputLayer(1, Name="input"));
    
    % Projection
    layers = addLayers(layers, fullyConnectedLayer(modelHiddenSize, Name="proj"));
    
    % Self-attention block
    layers = addLayers(layers, [
        layerNormalizationLayer(Name="ln1")
        selfAttentionLayer(numHeads, keyDim, Name="attn")
        dropoutLayer(dropRate, Name="drop_attn")
        additionLayer(2, Name="add_attn")
        layerNormalizationLayer(Name="ln2")
    ]);
    
    % Feedforward block
    layers = addLayers(layers, [
        fullyConnectedLayer(feedforwardSize, Name="fc1")
        reluLayer(Name="relu")
        fullyConnectedLayer(modelHiddenSize, Name="fc2")
        dropoutLayer(dropRate, Name="drop_ffn")
        additionLayer(2, Name="add_ffn")
        layerNormalizationLayer(Name="ln3")
    ]);
    
    % Output
    layers = addLayers(layers, [
        globalAveragePooling1dLayer(Name="gap")
        fullyConnectedLayer(numClasses, Name="fc_out")
        softmaxLayer(Name="softmax")
        classificationLayer(Name="classoutput")
    ]);
    
    % ===================== CONNECT LAYERS =====================
    layers = connectLayers(layers,"input","proj");
    layers = connectLayers(layers,"proj","ln1");
    layers = connectLayers(layers,"proj","add_attn/in2");
    layers = connectLayers(layers,"ln2","fc1");
    layers = connectLayers(layers,"ln2","add_ffn/in2");
    layers = connectLayers(layers,"ln3","gap");
    
    % ===================== TRAINING OPTIONS =====================
    options = trainingOptions('adam', ...
        'MaxEpochs', ceil(maxEpochs), ...              % make sure integer
        'MiniBatchSize', params.batchSize, ...
        'InitialLearnRate', params.learnRate, ...
        'Shuffle','every-epoch', ...
        'ValidationData',{XVal,YVal}, ...
        'ValidationFrequency', ValFrequency, ...
        'Plots', plotMode, ...
        'Verbose', false, ...
        'ExecutionEnvironment','cpu');
    
    % ===================== TRAIN =====================
    [net, info] = trainNetwork(XTrain, YTrain, layers, options);

end
