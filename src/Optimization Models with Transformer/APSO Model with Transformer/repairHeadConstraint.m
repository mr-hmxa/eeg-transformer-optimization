%% ===================== LOCAL FUNCTIONS =====================
% NOTE: In a MATLAB script file, ALL local functions must appear together
% at the very end of the file, after every line of script code. That is
% why they are collected here instead of being placed next to where they
% are first used above.

function [hIdx, nhIdx] = repairHeadConstraint(hIdx, nhIdx, searchSpace)
    % [FIX #2] Deterministic repair. Replaces random re-sampling.
    % If (hiddenSize, numHeads) is already valid, nothing changes
    % (search trajectory preserved). Otherwise, find the NEAREST valid
    % hiddenSize for the current numHeads; if none exists, find the
    % nearest valid numHeads for the current hiddenSize instead.
    h  = searchSpace.hiddenSize(hIdx);
    nh = searchSpace.numHeads(nhIdx);

    if mod(h, nh) == 0
        return;   % already valid, no change -> trajectory preserved
    end

    % Try nearest valid hiddenSize for the current numHeads
    validH = searchSpace.hiddenSize(mod(searchSpace.hiddenSize, nh) == 0);
    if ~isempty(validH)
        [~, pos] = min(abs(validH - h));
        hIdx = find(searchSpace.hiddenSize == validH(pos), 1);
        return;
    end

    % Fallback: nearest valid numHeads for the current hiddenSize
    validNh = searchSpace.numHeads(mod(h, searchSpace.numHeads) == 0);
    if ~isempty(validNh)
        [~, pos] = min(abs(validNh - nh));
        nhIdx = find(searchSpace.numHeads == validNh(pos), 1);
        return;
    end

    % Last-resort safety net (should not trigger with this search space)
    hIdx = 1; nhIdx = 1;
end