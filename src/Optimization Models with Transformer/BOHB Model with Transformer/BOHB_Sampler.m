function configs = BOHB_Sampler(n)
% 
% for i = 1:n
%     configs(i).hiddenSize = randi([64 128 256]);
%     configs(i).numHeads   = randi([4 8]);
%     configs(i).ffnSize    = randi([2 4])* configs.hiddenSize;
% % FFN(randi(end))
%     configs(i).dropout    = 0.1 + rand()*0.2;
%     configs(i).learnRate  = 10^(-4 + rand()*2);
%     configs(i).batchSize  = randi([6 8]);
% end
% end

searchSpace.hiddenSize = [64 128 256];
searchSpace.numHeads   = [4 8];
searchSpace.FFN        = [2 4];
searchSpace.learnRate  = [1e-4 1e-3 1e-2];
searchSpace.dropout    = [0.2 0.3];
searchSpace.batchSize  = [6 8 12];

totalCombinations = ...
    numel(searchSpace.hiddenSize) * ...
    numel(searchSpace.numHeads) * ...
    numel(searchSpace.FFN) * ...
    numel(searchSpace.learnRate) * ...
    numel(searchSpace.dropout) * ...
    numel(searchSpace.batchSize);

fprintf("Total possible hyperparameter combinations: %d\n", totalCombinations);

configs = struct([]);   % preallocate empty struct array

for i = 1:n
    
    configs(i).hiddenSize = searchSpace.hiddenSize( ...
        randi(length(searchSpace.hiddenSize)) );
    
    configs(i).numHeads = searchSpace.numHeads( ...
        randi(length(searchSpace.numHeads)) );
    
    multiplier = searchSpace.FFN( ...
        randi(length(searchSpace.FFN)) );
    
    configs(i).ffnSize = multiplier * configs(i).hiddenSize;
    
    configs(i).learnRate = searchSpace.learnRate( ...
        randi(length(searchSpace.learnRate)) );
    
    configs(i).dropout = searchSpace.dropout( ...
        randi(length(searchSpace.dropout)) );
    
    configs(i).batchSize = searchSpace.batchSize( ...
        randi(length(searchSpace.batchSize)) );

end

end