% plantilla_base.m
% Archivo base del equipo. Ya deja cargados los datos oficiales, normalizados
% y divididos exactamente igual para los cuatro integrantes.
%
% COMO USAR ESTA PLANTILLA:
%   1. Guarda una copia con el nombre de tu ejercicio (ej: ex1_knn.m).
%   2. Si haces KNN, Naive Bayes o MLP, deja formato = 'plano'.
%      Si haces la CNN, cambia la primera linea a formato = 'imagen'.
%   3. Escribe tu codigo unicamente en la zona indicada en el centro.
%   4. Al terminar tu modelo ganador, guarda sus predicciones sobre X_test
%      en la variable y_pred_test (al final del archivo) y pulsa Run.

clear; clc; close all;

% --- 1. CARGA OFICIAL DE DATOS (NO MODIFICAR SALVO 'plano' / 'imagen') ---
formato = 'imagen'; % Usa 'plano' para KNN, Bayes y MLP | Usa 'imagen' para CNN

if isfolder('utils'), addpath('utils'); else, addpath(fullfile('..','utils')); end % cargar_datos.m y evaluar.m estan en utils/ 
[X_train, y_train, X_val, y_val, X_test, y_test, class_names] = cargar_datos(formato);

% Ya tienes disponibles estas variables listas para usar:
%   - Si formato = 'plano':  X_train [8400x3072], X_val [1800x3072], X_test [1800x3072] (double en [0,1])
%   - Si formato = 'imagen': X_train [32x32x3x8400], X_val [32x32x3x1800], X_test [32x32x3x1800] (single en [0,1])
%   - Etiquetas: y_train [8400x1], y_val [1800x1], y_test [1800x1] (numeros del 1 al 6)
%   - Nombres de clase: class_names {'airplane','automobile','bird','cat','deer','dog'}
%
% AVISO PARA MLP Y CNN: Si conviertes etiquetas a categorical, usa categorical(y_train)
% tal cual (sin poner nombres de texto), porque evaluar.m exige categorias '1' a '6'.


% =========================================================================
% --- 2. ESCRIBE AQUI TU EJERCICIO (ENTRENAMIENTO Y PRUEBAS EN VAL) ---
% Regla importante: entrena con X_train/y_train y elige hiperparametros
% mirando solo X_val/y_val. No uses X_test hasta el bloque 3 final.

%comprobamos dimensiones
disp('Dimensiones X_train:');
disp(size(X_train));
disp('Dimensiones X_val:');
disp(size(X_val));
disp('Dimensiones Y_train:');
disp(size(y_train));
disp('Tipo de dato X_train');
disp(class(X_train));
disp('Valor minimo X_train');
disp(min(X_train(:)));
disp('Valor máximo X_train');
disp(max(X_train(:)));
disp('Valores únicos y_train');
disp(unique(y_train));
disp('Categorías');
disp(unique(class_names));





%% Preparacion de etiquetas

Y_train_cat = categorical(y_train(:));
Y_val_cat = categorical(y_val(:));
Y_test_cat = categorical(y_test(:));

%% Declaramos capas de la red neuronal
filterSize = 3;
numFilters = 16;
poolSize= [2,2];
stride=2;
probability=0.5;
learningRate=0.001;
optimizer = 'adam';
maxEpochs = 150;
miniBatchSize = 64;
validationFrequency = floor(size(X_train,4)/miniBatchSize);
ValidationPatience=15;
learnRateSchedule = 'piecewise';
learnRateDropPeriod = 30 ;
learnRateDropFactor = 0.5;
rng(43);
layers = [
    %primer bloque
    imageInputLayer(size(X_train, 1:3), 'Normalization', 'none')
    convolution2dLayer(filterSize, numFilters,'Padding','same','Stride',1);
    batchNormalizationLayer();
    reluLayer;
    maxPooling2dLayer(poolSize, 'Stride', stride)
    %segundo bloque
    convolution2dLayer(filterSize, numFilters*2,'Padding','same','Stride',1);
    batchNormalizationLayer();
    reluLayer;
    maxPooling2dLayer(poolSize, 'Stride', stride)
    % Tercer bloque
    convolution2dLayer(filterSize,numFilters*4, 'Padding', 'same', 'Stride', 1)
    batchNormalizationLayer()
    reluLayer()
    maxPooling2dLayer(poolSize, 'Stride', stride)
    % cuarto bloque
    convolution2dLayer(filterSize,numFilters*8, 'Padding', 'same', 'Stride', 1)
    batchNormalizationLayer()
    reluLayer()
    maxPooling2dLayer(poolSize, 'Stride', stride)
    %regularización
    dropoutLayer(probability)
    % Clasificacion
    fullyConnectedLayer(numel(class_names));
    softmaxLayer();
    classificationLayer()
    ];
analyzeNetwork(layers, TargetUsage="trainNetwork");
options=trainingOptions(optimizer, ...
    'InitialLearnRate' , learningRate, ...
    'MaxEpochs' ,maxEpochs, ...
    'MiniBatchSize', miniBatchSize, ...
    'Shuffle','every-epoch', ... 
    'ValidationData', {X_val, Y_val_cat},...
    'ValidationFrequency',validationFrequency,...
    'ValidationPatience', ValidationPatience, ...
    'OutputNetwork', 'best-validation', ...
    'Plots', 'training-progress',...
    'Verbose', true, ...
    'LearnRateSchedule', learnRateSchedule, ...
    'LearnRateDropPeriod', learnRateDropPeriod, ...
    'LearnRateDropFactor', learnRateDropFactor); 


%% Data Augmentation

augmenter = imageDataAugmenter( ...
    'RandXReflection', true, ...
    'RandXTranslation', [-3 3],...
    'RandYTranslation', [-3 3],...
    'RandRotation', [-10 10],...
    'FillValue', 0.5);

augTrain=augmentedImageDatastore([32 32], X_train, Y_train_cat, 'DataAugmentation', augmenter);

%% Entrenamiento de la CNN

rng(43);

tic;

[net, info] = trainNetwork(augTrain, layers, options);

trainingTime = toc;

disp('Tiempo de entrenamiento en segundos:');
disp(trainingTime);

save('cnn_modelo3_43.mat', 'net', 'info', ...
    'trainingTime', 'options', 'layers', 'augmenter');


%% Evaluacion sobre Validation

[y_pred_val, scores_val] = classify(net, X_val);

accuracy_val = mean(y_pred_val == Y_val_cat) * 100;

disp('Accuracy de validacion (%):');
disp(accuracy_val);

%% Graficas de entrenamiento

iteraciones = 1:numel(info.TrainingLoss);

% Iteraciones en las que se ha realizado la validacion
idx_val = find(~isnan(info.ValidationLoss));

figure;

% Grafica de Accuracy
subplot(2,1,1);
plot(iteraciones, info.TrainingAccuracy);
hold on;
plot(idx_val, info.ValidationAccuracy(idx_val), ...
    'r-o', 'LineWidth', 1.5);
xlabel('Iteraciones');
ylabel('Accuracy (%)');
title('Evolucion de la Accuracy');
legend('Training', 'Validation');
grid on;

% Grafica de Loss
subplot(2,1,2);
plot(iteraciones, info.TrainingLoss);
hold on;
plot(idx_val, info.ValidationLoss(idx_val), ...
    'r-o', 'LineWidth', 1.5);
xlabel('Iteraciones');
ylabel('Loss');
title('Evolucion de la Loss');
legend('Training', 'Validation');
grid on;

saveas(gcf, 'curvas_CNN3_43.png');

%% Matriz de confusion sobre Validation

[y_pred_val, scores_val] = classify(net, X_val);

figure;

cm = confusionchart(Y_val_cat, y_pred_val);

cm.Title = 'Matriz de confusion - CNN 3_43';
cm.RowSummary = 'row-normalized';
cm.ColumnSummary = 'column-normalized';
saveas(cm, 'confusionchart_CNN3_43.png');

%% CNN1 una capa
%% CNN2 dos capas
%% CNN3 tres capas
%% CNN4 tres capas sin data augmentation
%% CNN5 tres capas ,recuperamos data augmentation y bajamos probability a 0.25
%% CNN6 tres capas ,recuperamos data augmentation y bajamos probability a 0.6
%% CNN7 tres capas ,recuperamos data augmentation  y aumentamos los filtros a 24
%% CNN8 tres capas ,recuperamos data augmentation  aumentamos los filtros a 24 reducimos el ratio de aprendizaje a 0.0005
%% CNN7_seed 43 recuperamos valores y hacemos entrenamiento estabilidad
%% CNN7_seed 44 recuperamos valores y hacemos entrenamiento estabilidad
%% CNN3_seed 43 recuperamos valores y hacemos entrenamiento estabilidad



%%% Resultados del entrenamiento



totalIterations = numel(info.TrainingLoss);
totalEpochs = ceil(totalIterations / validationFrequency);

bestIteration = info.OutputNetworkIteration;
bestEpoch = ceil(bestIteration / validationFrequency);

disp('Iteraciones realizadas:');
disp(totalIterations);

disp('Epocas realizadas:');
disp(totalEpochs);

disp('Mejor iteracion:');
disp(bestIteration);

disp('Mejor epoca:');
disp(bestEpoch);

disp('Loss de validacion del modelo devuelto:');
disp(info.FinalValidationLoss);

disp('Accuracy de validacion (%):');
disp(info.FinalValidationAccuracy);

disp('Tiempo de entrenamiento (segundos):');
disp(trainingTime);

% =========================================================================
%%

% --- 3. EVALUACION FINAL SOBRE TEST ---

S = load('cnn_modelo7.mat');
net_final = S.net;

tic;

[y_pred_test, scores_test] = classify(net_final, X_test);

inferenceTime = toc;

y_pred_test = str2double(string(y_pred_test));

assert(~isempty(y_pred_test), ...
    'No se han generado predicciones.');

evaluar(y_test, y_pred_test, scores_test, class_names);

disp('Tiempo de inferencia (segundos):');
disp(inferenceTime);

