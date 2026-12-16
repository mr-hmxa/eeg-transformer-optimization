function idx = findWorstTopModelIndex(TopModels)
    fits   = [TopModels.fitness];
    losses = [TopModels.valLoss];
    minFit = min(fits);
    % NOTE: use exact equality, NOT (fits - minFit) < tol.
    % When multiple entries are -Inf (e.g. before any successful training),
    % (-Inf) - (-Inf) = NaN, and NaN < tol is always false, which would
    % leave "cand" empty and crash the caller. Exact equality handles
    % -Inf/-Inf ties correctly since it never subtracts.
    cand = find(fits == minFit);
    if isempty(cand)
        idx = 1;   % safety net; should not happen, but never return empty
    elseif numel(cand) == 1
        idx = cand(1);
    else
        [~, rel] = max(losses(cand));   % among tied, worst = highest loss
        idx = cand(rel);
    end
end