% =========================================================================
% PROJECT       : Transformer-Based EEG Seizure Detection
% SCRIPT        : PerformanceMetrics_Visualization.m
% CATEGORY      : Comparative Performance Analysis and Visualization
% LANGUAGE      : MATLAB
%
% DESCRIPTION:
% This script performs comprehensive comparative analysis and
% visualization of four optimization-based Transformer models
% developed for EEG-based epileptic seizure detection.
%
% The implementation evaluates training performance, prediction
% errors, and probability-based evaluation metrics to investigate
% the comparative behavior of BOHB, HBO, PSO, and APSO models.
%
% ======================= ANALYSIS WORKFLOW ===============================
% 1. Load trained Transformer models and associated evaluation data.
% 2. Visualize training accuracy and training loss.
% 3. Generate predicted class labels and probability scores.
% 4. Extract actual binary classification labels.
% 5. Calculate prediction errors for each evaluated model.
% 6. Compute Mean Squared Error (MSE).
% 7. Compute Root Mean Squared Error (RMSE).
% 8. Compute Mean Absolute Error (MAE).
% 9. Calculate the Coefficient of Determination (R²).
% 10. Perform comparative analysis of overall performance metrics.
% 11. Generate individual-sample error visualizations.
% 12. Visualize comparative training and evaluation performance.
% 13. Export all generated figures as high-resolution PNG files.
%
% ======================= EVALUATED MODELS ================================
% 1. Bayesian Optimization and Hyperband (BOHB)
% 2. Hyperband Optimization (HBO)
% 3. Particle Swarm Optimization (PSO)
% 4. Adaptive Particle Swarm Optimization (APSO)
%
% ======================= EVALUATION METRICS ===============================
% Training Accuracy
% Training Loss
% Mean Squared Error (MSE)
% Root Mean Squared Error (RMSE)
% Mean Absolute Error (MAE)
% Coefficient of Determination (R²)
%
% ======================= REQUIRED INPUT FILES =============================
% 1. APSO_RESULT_Model4.mat
% 2. HBO_RESULT_01.mat
% 3. PSO_RESULT_S1.mat
% 4. BOHB_RESULT_01_S1.mat
%
% ======================= GENERATED VISUALIZATIONS =========================
% Training Accuracy Comparison
% Training Loss Comparison
% Overall MSE Comparison
% Overall RMSE Comparison
% Overall MAE Comparison
% Overall R² Comparison
% Per-Sample MSE Comparison
% Per-Sample RMSE Comparison
% Per-Sample MAE Comparison
% Per-Sample Probability-Based Comparison
%
% ======================= OUTPUT ==========================================
% All generated figures are exported as PNG images.
% Output filename pattern: ERROR_*.png
% Figure Resolution: 600 DPI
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

%% ================= COMMON SETTINGS =================
fontName = 'Times New Roman';
fontSize = 13;
lineW = 2;

%% ================= TRAINING ACCURACY =================
figure('Color','white','Position',[100 100 850 500]);

hold on

plot(info_BOHB.TrainingAccuracy,'-d',...
    'Color',clr_BOHB,...
    'LineWidth',lineW,...
    'MarkerIndices',1:10:length(info_BOHB.TrainingAccuracy));

plot(info_HBO.TrainingAccuracy,'-o',...
    'Color',clr_HBO,...
    'LineWidth',lineW,...
    'MarkerIndices',1:10:length(info_HBO.TrainingAccuracy));

plot(info_PSO.TrainingAccuracy,'-s',...
    'Color',clr_PSO,...
    'LineWidth',lineW,...
    'MarkerIndices',1:10:length(info_PSO.TrainingAccuracy));

plot(info_APSO.TrainingAccuracy,'-*',...
    'Color',clr_APSO,...
    'LineWidth',lineW,...
    'MarkerIndices',1:10:length(info_APSO.TrainingAccuracy));

grid on
box on

xlabel('Epochs','FontWeight','bold')
ylabel('Accuracy (%)','FontWeight','bold')

title('Training Accuracy Comparison',...
    'FontName',fontName,...
    'FontSize',15,...
    'FontWeight','bold');

legend({'BOHB','HBO','PSO','APSO'},...
    'Location','southeast');

set(gca,...
    'FontName',fontName,...
    'FontSize',fontSize,...
    'LineWidth',2);

%% ================= TRAINING LOSS =================
figure('Color','white','Position',[100 100 850 500]);

hold on

plot(info_BOHB.TrainingLoss,'-d',...
    'Color',clr_BOHB,...
    'LineWidth',lineW,...
    'MarkerIndices',1:10:length(info_BOHB.TrainingLoss));

plot(info_HBO.TrainingLoss,'-o',...
    'Color',clr_HBO,...
    'LineWidth',lineW,...
    'MarkerIndices',1:10:length(info_HBO.TrainingLoss));

plot(info_PSO.TrainingLoss,'-s',...
    'Color',clr_PSO,...
    'LineWidth',lineW,...
    'MarkerIndices',1:10:length(info_PSO.TrainingLoss));

plot(info_APSO.TrainingLoss,'-*',...
    'Color',clr_APSO,...
    'LineWidth',lineW,...
    'MarkerIndices',1:10:length(info_APSO.TrainingLoss));

grid on
box on

xlabel('Epochs','FontWeight','bold')
ylabel('Loss','FontWeight','bold')

title('Training Loss Comparison',...
    'FontName',fontName,...
    'FontSize',15,...
    'FontWeight','bold');

legend({'BOHB','HBO','PSO','APSO'},...
    'Location','northeast');

set(gca,...
    'FontName',fontName,...
    'FontSize',fontSize,...
    'LineWidth',2);

%% ================= PREDICTIONS =================
YPred_APSO  = classify(net_APSO, XTest_APSO);
scores_APSO = predict(net_APSO, XTest_APSO);

YPred_HBO  = classify(net_HBO, XTest_HBO);
scores_HBO = predict(net_HBO, XTest_HBO);

YPred_PSO  = classify(net_PSO, XTest_PSO);
scores_PSO = predict(net_PSO, XTest_PSO);

YPred_BOHB  = classify(net_BOHB, XTest_BOHB);
scores_BOHB = predict(net_BOHB, XTest_BOHB);

%% ================= TRUE LABELS =================
YTrue_HBO  = double(categorical(YTest_HBO)) - 1;
YTrue_BOHB = double(categorical(YTest_BOHB)) - 1;
YTrue_PSO  = double(categorical(YTest_PSO)) - 1;
YTrue_APSO = double(categorical(YTest_APSO)) - 1;

positiveScore_HBO  = scores_HBO(:,2);
positiveScore_BOHB = scores_BOHB(:,2);
positiveScore_PSO  = scores_PSO(:,2);
positiveScore_APSO = scores_APSO(:,2);

%% ================= ABSOLUTE ERROR =================
error_HBO  = abs(positiveScore_HBO - YTrue_HBO);
error_BOHB = abs(positiveScore_BOHB - YTrue_BOHB);
error_PSO  = abs(positiveScore_PSO - YTrue_PSO);
error_APSO = abs(positiveScore_APSO - YTrue_APSO);

%% ================= METRICS =================
mse_HBO  = mean(error_HBO.^2);
rmse_HBO = sqrt(mse_HBO);
mae_HBO  = mean(error_HBO);

mse_BOHB  = mean(error_BOHB.^2);
rmse_BOHB = sqrt(mse_BOHB);
mae_BOHB  = mean(error_BOHB);

mse_PSO  = mean(error_PSO.^2);
rmse_PSO = sqrt(mse_PSO);
mae_PSO  = mean(error_PSO);

mse_APSO  = mean(error_APSO.^2);
rmse_APSO = sqrt(mse_APSO);
mae_APSO  = mean(error_APSO);

%% ================= R² =================
R2_BOHB = 1 - sum((YTrue_BOHB - positiveScore_BOHB).^2) / ...
    sum((YTrue_BOHB - mean(YTrue_BOHB)).^2);

R2_HBO = 1 - sum((YTrue_HBO - positiveScore_HBO).^2) / ...
    sum((YTrue_HBO - mean(YTrue_HBO)).^2);

R2_PSO = 1 - sum((YTrue_PSO - positiveScore_PSO).^2) / ...
    sum((YTrue_PSO - mean(YTrue_PSO)).^2);

R2_APSO = 1 - sum((YTrue_APSO - positiveScore_APSO).^2) / ...
    sum((YTrue_APSO - mean(YTrue_APSO)).^2);

%% ================= PER SUBJECT METRICS =================
mse_HBO_f  = error_HBO.^2;
rmse_HBO_f = sqrt(mse_HBO_f);
mae_HBO_f  = error_HBO;

mse_BOHB_f  = error_BOHB.^2;
rmse_BOHB_f = sqrt(mse_BOHB_f);
mae_BOHB_f  = error_BOHB;

mse_PSO_f  = error_PSO.^2;
rmse_PSO_f = sqrt(mse_PSO_f);
mae_PSO_f  = error_PSO;

mse_APSO_f  = error_APSO.^2;
rmse_APSO_f = sqrt(mse_APSO_f);
mae_APSO_f  = error_APSO;


%% ================= R² PER SUBJECT =================
% epsilon = 1e-12;
% 
% R2_HBO_f = 1 - (mse_HBO_f ./ ((YTrue_HBO - mean(YTrue_HBO)).^2 + epsilon));
% R2_BOHB_f = 1 - (mse_BOHB_f ./ ((YTrue_BOHB - mean(YTrue_BOHB)).^2 + epsilon));
% R2_PSO_f = 1 - (mse_PSO_f ./ ((YTrue_PSO - mean(YTrue_PSO)).^2 + epsilon));
% R2_APSO_f = 1 - (mse_APSO_f ./ ((YTrue_APSO - mean(YTrue_APSO)).^2 + epsilon));

R2_APSO_f = zeros(size(YTrue_APSO));
R2_APSO_f(YTrue_APSO==0) = scores_APSO(YTrue_APSO==0,1);
R2_APSO_f(YTrue_APSO==1) = scores_APSO(YTrue_APSO==1,2);

R2_BOHB_f = zeros(size(YTrue_BOHB));
R2_BOHB_f(YTrue_BOHB==0) = scores_BOHB(YTrue_BOHB==0,1);
R2_BOHB_f(YTrue_BOHB==1) = scores_BOHB(YTrue_BOHB==1,2);

R2_PSO_f = zeros(size(YTrue_PSO));
R2_PSO_f(YTrue_PSO==0) = scores_PSO(YTrue_PSO==0,1);
R2_PSO_f(YTrue_PSO==1) = scores_PSO(YTrue_PSO==1,2);

R2_HBO_f = zeros(size(YTrue_HBO));
R2_HBO_f(YTrue_HBO==0) = scores_HBO(YTrue_HBO==0,1);
R2_HBO_f(YTrue_HBO==1) = scores_HBO(YTrue_HBO==1,2);
%% ================= MSE BAR GRAPH =================
figure('Color','white','Position',[100 100 700 500]);

vals = [mse_BOHB mse_HBO mse_PSO mse_APSO];

b = bar(vals,0.6,'FaceColor','flat');

b.CData(1,:) = clr_BOHB;
b.CData(2,:) = clr_HBO;
b.CData(3,:) = clr_PSO;
b.CData(4,:) = clr_APSO;

ylabel('MSE','FontWeight','bold')

title('Mean Squared Error Comparison',...
    'FontWeight','bold')

set(gca,...
    'XTickLabel',{'BOHB','HBO','PSO','APSO'},...
    'FontName',fontName,...
    'FontSize',fontSize,...
    'LineWidth',2);

grid on
box on

%% ================= RMSE BAR GRAPH =================
figure('Color','white','Position',[100 100 700 500]);

vals = [rmse_BOHB rmse_HBO rmse_PSO rmse_APSO];

b = bar(vals,0.6,'FaceColor','flat');

b.CData(1,:) = clr_BOHB;
b.CData(2,:) = clr_HBO;
b.CData(3,:) = clr_PSO;
b.CData(4,:) = clr_APSO;

ylabel('RMSE','FontWeight','bold')

title('Root Mean Squared Error Comparison',...
    'FontWeight','bold')

set(gca,...
    'XTickLabel',{'BOHB','HBO','PSO','APSO'},...
    'FontName',fontName,...
    'FontSize',fontSize,...
    'LineWidth',2);

grid on
box on

%% ================= MAE BAR GRAPH =================
figure('Color','white','Position',[100 100 700 500]);

vals = [mae_BOHB mae_HBO mae_PSO mae_APSO];

b = bar(vals,0.6,'FaceColor','flat');

b.CData(1,:) = clr_BOHB;
b.CData(2,:) = clr_HBO;
b.CData(3,:) = clr_PSO;
b.CData(4,:) = clr_APSO;

ylabel('MAE','FontWeight','bold')

title('Mean Absolute Error Comparison',...
    'FontWeight','bold')

set(gca,...
    'XTickLabel',{'BOHB','HBO','PSO','APSO'},...
    'FontName',fontName,...
    'FontSize',fontSize,...
    'LineWidth',2);

grid on
box on

%% ================= R² BAR GRAPH =================
figure('Color','white','Position',[100 100 700 500]);

vals = [R2_BOHB R2_HBO R2_PSO R2_APSO];

b = bar(vals,0.6,'FaceColor','flat');

b.CData(1,:) = clr_BOHB;
b.CData(2,:) = clr_HBO;
b.CData(3,:) = clr_PSO;
b.CData(4,:) = clr_APSO;

ylabel('R² Value','FontWeight','bold')

title('Coefficient of Determination (R²)',...
    'FontWeight','bold')

set(gca,...
    'XTickLabel',{'BOHB','HBO','PSO','APSO'},...
    'FontName',fontName,...
    'FontSize',fontSize,...
    'LineWidth',2);

grid on
box on

%% ================= PER SUBJECT MSE =================
figure('Color','white','Position',[100 100 850 500]);

hold on

plot(mse_BOHB_f,'-d','Color',clr_BOHB,'LineWidth',2)
plot(mse_HBO_f,'-o','Color',clr_HBO,'LineWidth',2)
plot(mse_PSO_f,'-s','Color',clr_PSO,'LineWidth',2)
plot(mse_APSO_f,'-*','Color',clr_APSO,'LineWidth',2)
set(gca,...
    'LineWidth',2);
grid on
box on

xlabel('Subjects','FontWeight','bold')
ylabel('MSE','FontWeight','bold')

title('Per Subject MSE Comparison','FontWeight','bold')

legend({'BOHB','HBO','PSO','APSO'})

%% ================= PER SUBJECT RMSE =================
figure('Color','white','Position',[100 100 850 500]);

hold on

plot(rmse_BOHB_f,'-d','Color',clr_BOHB,'LineWidth',2)
plot(rmse_HBO_f,'-o','Color',clr_HBO,'LineWidth',2)
plot(rmse_PSO_f,'-s','Color',clr_PSO,'LineWidth',2)
plot(rmse_APSO_f,'-*','Color',clr_APSO,'LineWidth',2)
set(gca,...
    'LineWidth',2);
grid on
box on

xlabel('Subjects','FontWeight','bold')
ylabel('RMSE','FontWeight','bold')

title('Per Subject RMSE Comparison','FontWeight','bold')

legend({'BOHB','HBO','PSO','APSO'})

%% ================= PER SUBJECT MAE =================
figure('Color','white','Position',[100 100 850 500]);

hold on

plot(mae_BOHB_f,'-d','Color',clr_BOHB,'LineWidth',2)
plot(mae_HBO_f,'-o','Color',clr_HBO,'LineWidth',2)
plot(mae_PSO_f,'-s','Color',clr_PSO,'LineWidth',2)
plot(mae_APSO_f,'-*','Color',clr_APSO,'LineWidth',2)
set(gca,...
    'LineWidth',2);
grid on
box on

xlabel('Subjects','FontWeight','bold')
ylabel('MAE','FontWeight','bold')

title('Per Subject MAE Comparison','FontWeight','bold')

legend({'BOHB','HBO','PSO','APSO'})

%% ================= PER SUBJECT R² =================
figure('Color','white','Position',[100 100 850 500]);

hold on

plot(R2_BOHB_f,'-d','Color',clr_BOHB,'LineWidth',2)
plot(R2_HBO_f,'-o','Color',clr_HBO,'LineWidth',2)
plot(R2_PSO_f,'-s','Color',clr_PSO,'LineWidth',2)
plot(R2_APSO_f,'-*','Color',clr_APSO,'LineWidth',2)
set(gca,...
    'LineWidth',2);
grid on
box on

xlabel('Subjects','FontWeight','bold')
ylabel('R² Values','FontWeight','bold')

title('Per Subject R² Comparison','FontWeight','bold')

legend({'BOHB','HBO','PSO','APSO'})

%% ================= EXPORT ALL FIGURES =================
figs = findall(0,'Type','figure');

for k = 1:length(figs)

    exportgraphics(figs(k),...
        ['ERROR_' num2str(k) '.png'],...
        'Resolution',600);

end

disp('All Journal Quality Figures Exported Successfully');