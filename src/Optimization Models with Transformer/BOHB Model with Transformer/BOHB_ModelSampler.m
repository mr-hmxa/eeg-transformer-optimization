function configs = BOHB_ModelSampler(historyData, n)

gamma = 0.2;  % top 20%

losses = historyData(:,end);
params = historyData(:,1:end-1);

threshold = quantile(losses, gamma);

good = params(losses <= threshold,:);
bad  = params(losses > threshold,:);

configs = struct([]);

for i = 1:n
    
    idx = randi(size(good,1));
    base = good(idx,:);
    
    candidate = base + randn(size(base))*0.1;
    
    configs(i).hiddenSize = round(candidate(1));
    configs(i).numHeads   = round(candidate(2));
    configs(i).ffnSize    = round(candidate(3));
    configs(i).dropout    = candidate(4);
    configs(i).learnRate  = candidate(5);
    configs(i).batchSize  = round(candidate(6));
end
end