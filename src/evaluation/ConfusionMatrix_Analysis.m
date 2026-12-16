% =========================================================================
% PROJECT       : Transformer-Based EEG Seizure Detection
% SCRIPT        : ConfusionMatrix_Analysis.m
% CATEGORY      : Classification Performance Evaluation
% LANGUAGE      : MATLAB
%
% DESCRIPTION:
% This script generates separate confusion matrices for four
% optimization-based Transformer models developed for binary EEG
% seizure detection.
%
% Each confusion matrix compares the actual classification labels
% with the corresponding model-predicted labels to visualize the
% classification performance of the optimized models.
%
% ======================= ANALYSIS WORKFLOW ===============================
% 1. Load trained Transformer models and associated test datasets.
% 2. Generate predictions using the classify function.
% 3. Calculate confusion matrices for all four models.
% 4. Visualize actual and predicted classification categories.
% 5. Display classification counts within each matrix cell.
% 6. Apply consistent publication-oriented visualization settings.
% 7. Generate a separate confusion matrix for each optimization method.
% 8. Export all confusion matrices as high-resolution PNG images.
%
% ======================= CLASSIFICATION CATEGORIES ========================
% Class 0 : Healthy EEG
% Class 1 : Epileptic Seizure EEG
%
% ======================= EVALUATED MODELS ================================
% 1. Bayesian Optimization and Hyperband (BOHB)
% 2. Hyperband Optimization (HBO)
% 3. Particle Swarm Optimization (PSO)
% 4. Adaptive Particle Swarm Optimization (APSO)
%
% ======================= REQUIRED INPUT FILES =============================
% 1. APSO_RESULT_Model4.mat
% 2. HBO_RESULT_01.mat
% 3. PSO_RESULT_S1.mat
% 4. BOHB_RESULT_01_S1.mat
%
% ======================= OUTPUT FIGURES ==================================
% BOHB_ConfusionMatrix.png
% HBO_ConfusionMatrix.png
% PSO_ConfusionMatrix.png
% APSO_ConfusionMatrix.png
%
% ======================= VISUALIZATION SETTINGS ==========================
% Colormap          : Parula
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

%% ================= PREDICTIONS =================
YPred_APSO = classify(net_APSO,XTest_APSO);
YPred_HBO  = classify(net_HBO,XTest_HBO);
YPred_PSO  = classify(net_PSO,XTest_PSO);
YPred_BOHB = classify(net_BOHB,XTest_BOHB);

%% ================= CONFUSION MATRICES =================
cm_APSO = confusionmat(YTest_APSO,YPred_APSO);
cm_HBO  = confusionmat(YTest_HBO,YPred_HBO);
cm_PSO  = confusionmat(YTest_PSO,YPred_PSO);
cm_BOHB = confusionmat(YTest_BOHB,YPred_BOHB);

%% =========================================================
%                       BOHB
% ==========================================================

figure('Color','white',...
       'Position',[200 150 700 600]);

imagesc(cm_BOHB);

colormap(parula);

title('BOHB Confusion Matrix',...
    'FontName','Times New Roman',...
    'FontSize',18,...
    'FontWeight','bold');

xlabel('Predicted Class',...
    'FontSize',15,...
    'FontWeight','bold');

ylabel('Actual Class',...
    'FontSize',15,...
    'FontWeight','bold');

axis square

set(gca,...
    'XTick',1:2,...
    'YTick',1:2,...
    'XTickLabel',{'Healthy','Seizure'},...
    'YTickLabel',{'Healthy','Seizure'},...
    'FontName','Times New Roman',...
    'FontSize',14,...
    'FontWeight','bold',...
    'LineWidth',1.5);

[x,y] = meshgrid(1:size(cm_BOHB,1));

textStrings = num2str(cm_BOHB(:),'%d');
textStrings = strtrim(cellstr(textStrings));

for i = 1:numel(textStrings)

    if cm_BOHB(i) > max(cm_BOHB(:))/2
        txtColor = 'white';
    else
        txtColor = 'black';
    end

    text(x(i),y(i),textStrings{i},...
        'HorizontalAlignment','center',...
        'FontSize',20,...
        'FontWeight','bold',...
        'Color',txtColor);
end

colorbar

exportgraphics(gcf,...
    'BOHB_ConfusionMatrix.png',...
    'Resolution',600);

%% =========================================================
%                         HBO
% ==========================================================

figure('Color','white',...
       'Position',[200 150 700 600]);

imagesc(cm_HBO);

colormap(parula);

title('HBO Confusion Matrix',...
    'FontName','Times New Roman',...
    'FontSize',18,...
    'FontWeight','bold');

xlabel('Predicted Class',...
    'FontSize',15,...
    'FontWeight','bold');

ylabel('Actual Class',...
    'FontSize',15,...
    'FontWeight','bold');

axis square

set(gca,...
    'XTick',1:2,...
    'YTick',1:2,...
    'XTickLabel',{'Healthy','Seizure'},...
    'YTickLabel',{'Healthy','Seizure'},...
    'FontName','Times New Roman',...
    'FontSize',14,...
    'FontWeight','bold',...
    'LineWidth',1.5);

[x,y] = meshgrid(1:size(cm_HBO,1));

textStrings = num2str(cm_HBO(:),'%d');
textStrings = strtrim(cellstr(textStrings));

for i = 1:numel(textStrings)

    if cm_HBO(i) > max(cm_HBO(:))/2
        txtColor = 'white';
    else
        txtColor = 'black';
    end

    text(x(i),y(i),textStrings{i},...
        'HorizontalAlignment','center',...
        'FontSize',20,...
        'FontWeight','bold',...
        'Color',txtColor);
end

colorbar

exportgraphics(gcf,...
    'HBO_ConfusionMatrix.png',...
    'Resolution',600);

%% =========================================================
%                         PSO
% ==========================================================

figure('Color','white',...
       'Position',[200 150 700 600]);

imagesc(cm_PSO);

colormap(parula);

title('PSO Confusion Matrix',...
    'FontName','Times New Roman',...
    'FontSize',18,...
    'FontWeight','bold');

xlabel('Predicted Class',...
    'FontSize',15,...
    'FontWeight','bold');

ylabel('Actual Class',...
    'FontSize',15,...
    'FontWeight','bold');

axis square

set(gca,...
    'XTick',1:2,...
    'YTick',1:2,...
    'XTickLabel',{'Healthy','Seizure'},...
    'YTickLabel',{'Healthy','Seizure'},...
    'FontName','Times New Roman',...
    'FontSize',14,...
    'FontWeight','bold',...
    'LineWidth',1.5);

[x,y] = meshgrid(1:size(cm_PSO,1));

textStrings = num2str(cm_PSO(:),'%d');
textStrings = strtrim(cellstr(textStrings));

for i = 1:numel(textStrings)

    if cm_PSO(i) > max(cm_PSO(:))/2
        txtColor = 'white';
    else
        txtColor = 'black';
    end

    text(x(i),y(i),textStrings{i},...
        'HorizontalAlignment','center',...
        'FontSize',20,...
        'FontWeight','bold',...
        'Color',txtColor);
end

colorbar

exportgraphics(gcf,...
    'PSO_ConfusionMatrix.png',...
    'Resolution',600);

%% =========================================================
%                        APSO
% ==========================================================

figure('Color','white',...
       'Position',[200 150 700 600]);

imagesc(cm_APSO);

colormap(parula);

title('APSO Confusion Matrix',...
    'FontName','Times New Roman',...
    'FontSize',18,...
    'FontWeight','bold');

xlabel('Predicted Class',...
    'FontSize',15,...
    'FontWeight','bold');

ylabel('Actual Class',...
    'FontSize',15,...
    'FontWeight','bold');

axis square

set(gca,...
    'XTick',1:2,...
    'YTick',1:2,...
    'XTickLabel',{'Healthy','Seizure'},...
    'YTickLabel',{'Healthy','Seizure'},...
    'FontName','Times New Roman',...
    'FontSize',14,...
    'FontWeight','bold',...
    'LineWidth',1.5);

[x,y] = meshgrid(1:size(cm_APSO,1));

textStrings = num2str(cm_APSO(:),'%d');
textStrings = strtrim(cellstr(textStrings));

for i = 1:numel(textStrings)

    if cm_APSO(i) > max(cm_APSO(:))/2
        txtColor = 'white';
    else
        txtColor = 'black';
    end

    text(x(i),y(i),textStrings{i},...
        'HorizontalAlignment','center',...
        'FontSize',20,...
        'FontWeight','bold',...
        'Color',txtColor);
end

colorbar

exportgraphics(gcf,...
    'APSO_ConfusionMatrix.png',...
    'Resolution',600);

disp('All Professional Confusion Matrices Exported Successfully');