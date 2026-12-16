function better = isBetter(fitA, lossA, fitB, lossB)
    % [FIX #5] Tie-break comparator. A candidate is "better" if its
    % fitness is strictly higher; on a tie (within floating-point
    % tolerance), the candidate with LOWER validation loss wins.
    tol = 1e-9;
    if fitA > fitB + tol
        better = true;
    elseif fitB > fitA + tol
        better = false;
    else
        better = lossA < lossB;   % tie on fitness -> lower val loss wins
    end
end
