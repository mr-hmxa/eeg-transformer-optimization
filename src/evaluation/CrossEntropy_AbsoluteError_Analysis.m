% =========================================================================
% PROJECT       : Transformer-Based EEG Seizure Detection
% SCRIPT        : CrossEntropy_AbsoluteError_Analysis.m
% CATEGORY      : Performance Evaluation and Comparative Analysis
% LANGUAGE      : MATLAB
%
% DESCRIPTION:
% This script performs comparative performance analysis of four
% optimization-based Transformer models for EEG seizure detection:
% BOHB, HBO, PSO, and APSO.
%
% The analysis evaluates predicted class probabilities against
% actual binary EEG labels using Cross-Entropy Loss and Absolute Error.
%
% ======================= ANALYSIS WORKFLOW ===============================
% 1. Load the trained models and their associated test datasets.
% 2. Generate class predictions and probability scores.
% 3. Extract actual binary classification labels.
% 4. Obtain positive-class seizure probabilities.
% 5. Apply probability clamping to avoid logarithmic numerical issues.
% 6. Calculate sample-wise Cross-Entropy Loss.
% 7. Calculate sample-wise Absolute Error.
% 8. Compute overall average Cross-Entropy Test Loss.
% 9. Compute overall Mean Absolute Error.
% 10. Compare the four optimization approaches.
% 11. Generate publication-oriented comparison graphs.
% 12. Export all generated figures as high-resolution PNG files.
%
% ======================= EVALUATED MODELS ================================
% 1. Bayesian Optimization and Hyperband (BOHB)
% 2. Hyperband Optimization (HBO)
% 3. Particle Swarm Optimization (PSO)
% 4. Adaptive Particle Swarm Optimization (APSO)
%
% ======================= EVALUATION METRICS ==============================
% Cross-Entropy Test Loss
% Absolute Error
%
% ======================= REQUIRED INPUT FILES =============================
% 1. APSO_RESULT_Model4.mat
% 2. HBO_RESULT_01.mat
% 3. PSO_RESULT_S1.mat
% 4. BOHB_RESULT_01_S1.mat
%
% ======================= OUTPUT ==========================================
% Overall Cross-Entropy Test Loss Comparison
% Per-Sample Cross-Entropy Test Loss Comparison
% Overall Absolute Error Comparison
% Per-Sample Absolute Error Comparison
%
% Figures are exported in PNG format at 600 DPI.
% Output filename pattern: Figure_*.png
%
% ======================= VISUALIZATION SETTINGS ==========================
% Font              : Times New Roman
% Figure Background : White
% Resolution        : 600 DPI
%
% =========================================================================

clc;
clear;
close all;

%% ================= LOAD MODELS =================
load("APSO_RESULT_Model4.mat");
load("HBO_RESULT_01.mat");
load("PSO_RESULT_S1.mat");
load("BOHB_RESULT_01_S1.mat");

%% ================= PAPER STYLE SETTINGS =================
set(groot,'defaultFigureColor','white');

clr_BOHB = [0 0.45 0.74];
clr_HBO  = [0.85 0.33 0.10];
clr_PSO  = [0.47 0.67 0.19];
clr_APSO = [0.49 0.18 0.56];

fontName = 'Times New Roman';
fontSize = 13;
lineW = 2;

%% =========================================================
%                     PREDICTIONS
% ==========================================================

YPred_APSO  = classify(net_APSO, XTest_APSO);
scores_APSO = predict(net_APSO, XTest_APSO);

YPred_HBO  = classify(net_HBO, XTest_HBO);
scores_HBO = predict(net_HBO, XTest_HBO);

YPred_PSO  = classify(net_PSO, XTest_PSO);
scores_PSO = predict(net_PSO, XTest_PSO);

YPred_BOHB  = classify(net_BOHB, XTest_BOHB);
scores_BOHB = predict(net_BOHB, XTest_BOHB);

%% =========================================================
%                     TRUE LABELS
% ==========================================================

YTrue_HBO  = double(categorical(YTest_HBO)) - 1;
YTrue_BOHB = double(categorical(YTest_BOHB)) - 1;
YTrue_PSO  = double(categorical(YTest_PSO)) - 1;
YTrue_APSO = double(categorical(YTest_APSO)) - 1;

%% =========================================================
%              POSITIVE CLASS PROBABILITIES
% ==========================================================

epsilon = 1e-12;

positiveScore_HBO  = double(scores_HBO(:,2));
positiveScore_BOHB = double(scores_BOHB(:,2));
positiveScore_PSO  = double(scores_PSO(:,2));
positiveScore_APSO = double(scores_APSO(:,2));

%% ================= SAFE PROBABILITY CLAMPING =================

positiveScore_HBO(positiveScore_HBO <= 0) = epsilon;
positiveScore_HBO(positiveScore_HBO >= 1) = 1-epsilon;

positiveScore_BOHB(positiveScore_BOHB <= 0) = epsilon;
positiveScore_BOHB(positiveScore_BOHB >= 1) = 1-epsilon;

positiveScore_PSO(positiveScore_PSO <= 0) = epsilon;
positiveScore_PSO(positiveScore_PSO >= 1) = 1-epsilon;

positiveScore_APSO(positiveScore_APSO <= 0) = epsilon;
positiveScore_APSO(positiveScore_APSO >= 1) = 1-epsilon;

%% =========================================================
%                  CROSS ENTROPY TEST LOSS
% ==========================================================

loss_HBO = -(YTrue_HBO .* log(positiveScore_HBO) + ...
           (1 - YTrue_HBO) .* log(1 - positiveScore_HBO));

loss_BOHB = -(YTrue_BOHB .* log(positiveScore_BOHB) + ...
            (1 - YTrue_BOHB) .* log(1 - positiveScore_BOHB));

loss_PSO = -(YTrue_PSO .* log(positiveScore_PSO) + ...
           (1 - YTrue_PSO) .* log(1 - positiveScore_PSO));

loss_APSO = -(YTrue_APSO .* log(positiveScore_APSO) + ...
            (1 - YTrue_APSO) .* log(1 - positiveScore_APSO));

%% ================= REMOVE NaN / Inf =================

loss_HBO(~isfinite(loss_HBO)) = 0;
loss_BOHB(~isfinite(loss_BOHB)) = 0;
loss_PSO(~isfinite(loss_PSO)) = 0;
loss_APSO(~isfinite(loss_APSO)) = 0;

%% =========================================================
%                   ABSOLUTE ERROR
% ==========================================================

error_HBO  = abs(positiveScore_HBO - YTrue_HBO);
error_BOHB = abs(positiveScore_BOHB - YTrue_BOHB);
error_PSO  = abs(positiveScore_PSO - YTrue_PSO);
error_APSO = abs(positiveScore_APSO - YTrue_APSO);

%% =========================================================
%            OVERALL CROSS ENTROPY TEST LOSS
% ==========================================================

testLoss_BOHB = mean(loss_BOHB);
testLoss_HBO  = mean(loss_HBO);
testLoss_PSO  = mean(loss_PSO);
testLoss_APSO = mean(loss_APSO);

%% =========================================================
%              CROSS ENTROPY TEST LOSS BAR GRAPH
% ==========================================================

figure('Color','white','Position',[100 100 700 500]);

vals = [testLoss_BOHB ...
        testLoss_HBO ...
        testLoss_PSO ...
        testLoss_APSO];

b = bar(vals,0.6,'FaceColor','flat');

b.CData(1,:) = clr_BOHB;
b.CData(2,:) = clr_HBO;
b.CData(3,:) = clr_PSO;
b.CData(4,:) = clr_APSO;

ylabel('Cross Entropy Test Loss',...
    'FontWeight','bold')

title('Cross Entropy Test Loss Comparison',...
    'FontWeight','bold')

set(gca,...
    'XTickLabel',{'BOHB','HBO','PSO','APSO'},...
    'FontName',fontName,...
    'FontSize',fontSize,...
    'LineWidth',2);

grid on
box on

%% =========================================================
%          PER SUBJECT CROSS ENTROPY TEST LOSS
% ==========================================================

figure('Color','white','Position',[100 100 850 500]);

hold on

plot(loss_BOHB,'-d',...
    'Color',clr_BOHB,...
    'LineWidth',lineW);

plot(loss_HBO,'-o',...
    'Color',clr_HBO,...
    'LineWidth',lineW);

plot(loss_PSO,'-s',...
    'Color',clr_PSO,...
    'LineWidth',lineW);

plot(loss_APSO,'-*',...
    'Color',clr_APSO,...
    'LineWidth',lineW);

grid on
box on

xlabel('Subjects','FontWeight','bold')
ylabel('Cross Entropy Test Loss','FontWeight','bold')

title('Per Subject Cross Entropy Test Loss',...
    'FontWeight','bold')

legend({'BOHB','HBO','PSO','APSO'},...
    'Location','northeast')

set(gca,...
    'FontName',fontName,...
    'FontSize',fontSize,...
    'LineWidth',2);

%% =========================================================
%               OVERALL ABSOLUTE ERROR
% ==========================================================

AE_BOHB = mean(error_BOHB);
AE_HBO  = mean(error_HBO);
AE_PSO  = mean(error_PSO);
AE_APSO = mean(error_APSO);

%% =========================================================
%                ABSOLUTE ERROR BAR GRAPH
% ==========================================================

figure('Color','white','Position',[100 100 700 500]);

vals = [AE_BOHB ...
        AE_HBO ...
        AE_PSO ...
        AE_APSO];

b = bar(vals,0.6,'FaceColor','flat');

b.CData(1,:) = clr_BOHB;
b.CData(2,:) = clr_HBO;
b.CData(3,:) = clr_PSO;
b.CData(4,:) = clr_APSO;

ylabel('Absolute Error',...
    'FontWeight','bold')

title('Absolute Error Comparison',...
    'FontWeight','bold')

set(gca,...
    'XTickLabel',{'BOHB','HBO','PSO','APSO'},...
    'FontName',fontName,...
    'FontSize',fontSize,...
    'LineWidth',2);

grid on
box on

%% =========================================================
%             PER SUBJECT ABSOLUTE ERROR
% ==========================================================

figure('Color','white','Position',[100 100 850 500]);

hold on

plot(error_BOHB,'-d',...
    'Color',clr_BOHB,...
    'LineWidth',lineW);

plot(error_HBO,'-o',...
    'Color',clr_HBO,...
    'LineWidth',lineW);

plot(error_PSO,'-s',...
    'Color',clr_PSO,...
    'LineWidth',lineW);

plot(error_APSO,'-*',...
    'Color',clr_APSO,...
    'LineWidth',lineW);

grid on
box on

xlabel('Subjects','FontWeight','bold')
ylabel('Absolute Error','FontWeight','bold')

title('Per Subject Absolute Error Comparison',...
    'FontWeight','bold')

legend({'BOHB','HBO','PSO','APSO'},...
    'Location','northeast')

set(gca,...
    'FontName',fontName,...
    'FontSize',fontSize,...
    'LineWidth',2);

%% =========================================================
%                    EXPORT FIGURES
% ==========================================================

figs = findall(0,'Type','figure');

for k = 1:length(figs)

    exportgraphics(figs(k),...
        ['Figure_' num2str(k) '.png'],...
        'Resolution',600);

end

disp('All AE and Cross Entropy Figures Exported Successfully');