function configs = sampleRandomConfigs(n, existingKeys)
    searchSpace.hiddenSize = [64 128 256];
    searchSpace.numHeads  = [4 8];
    searchSpace.FFN       = [2 4];
    searchSpace.learnRate = [1e-4 1e-3 1e-2];
    searchSpace.dropout  = [0.2 0.3];
    searchSpace.batchSize = 8;

    totalCombinations = ...
    numel(searchSpace.hiddenSize) * ...
    numel(searchSpace.numHeads) * ...
    numel(searchSpace.FFN) * ...
    numel(searchSpace.learnRate) * ...
    numel(searchSpace.dropout) * ...
    numel(searchSpace.batchSize);

    fprintf("Total possible hyperparameter combinations: %d\n", totalCombinations);

    % Predefine structure array to avoid MATLAB dissimilar structure error
    configs = repmat(struct('hiddenSize',[], 'numHeads',[], 'ffnSize',[], 'learnRate',[], 'dropout',[], 'batchSize',[]), n, 1);
    k = 1;

    while k <= n
        cfg = struct();  % start fresh every iteration
        cfg.hiddenSize = searchSpace.hiddenSize(randi(end));
        cfg.numHeads   = searchSpace.numHeads(randi(end));

        if mod(cfg.hiddenSize, cfg.numHeads) ~= 0
            continue;
        end

        cfg.ffnSize   = searchSpace.FFN(randi(end)) * cfg.hiddenSize;
        cfg.learnRate = searchSpace.learnRate(randi(end));
        cfg.dropout   = searchSpace.dropout(randi(end));
        cfg.batchSize = searchSpace.batchSize(randi(end));

        % Unique key to avoid duplicates
        key = sprintf('%d_%d_%d_%g_%.2f_%d_%d', ...
                      cfg.hiddenSize, cfg.numHeads, cfg.ffnSize, ...
                      cfg.learnRate, cfg.dropout, cfg.batchSize);

        if ismember(key, existingKeys)
            continue;
        end

        existingKeys{end+1} = key;
        configs(k) = cfg;  % safe now
        k = k + 1;
    end
end
