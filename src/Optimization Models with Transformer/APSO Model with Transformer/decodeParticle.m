function params = decodeParticle(posRow, dimFields, searchSpace)
    % [FIX #3] Mixed-integer decode: continuous PSO position -> nearest
    % valid discrete hyperparameter value via rounding + clamping only.
    % No randomness introduced here.
    idxRounded = round(posRow);
    params = struct();
    for d = 1:numel(dimFields)
        name = dimFields{d};
        maxIdx = numel(searchSpace.(name));
        i = min(max(idxRounded(d), 1), maxIdx);
        if strcmp(name,'FFN')
            params.FFN_idx = i;
        else
            params.(name) = searchSpace.(name)(i);
        end
    end
    params.ffnSize = searchSpace.FFN(params.FFN_idx) * params.hiddenSize;
end
