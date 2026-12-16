function loss = fitnessFunction(x,XTrain,YTrain,XVal,YVal)

    params.hiddenSize = round(x(1));
    params.ffnSize    = round(x(2));
    params.numHeads   = round(x(3));
    params.dropout    = x(4);
    params.batchSize  = round(x(5));
    params.learnRate  = x(6);

    if mod(params.hiddenSize,params.numHeads) ~= 0
        loss = 1;
        return;
    end

    try
        [net,~] = trainTransformerModel( ...
            params,XTrain,YTrain,XVal,YVal,50,2,true);

        YPred = classify(net,XVal);

        confMat = confusionmat(YVal,YPred);

        precision = confMat(2,2)/(confMat(2,2)+confMat(1,2)+eps);
        recall    = confMat(2,2)/(confMat(2,2)+confMat(2,1)+eps);
        F1 = 2*(precision*recall)/(precision+recall+eps);

        loss = 1 - F1;

    catch
        loss = 1;
    end
end