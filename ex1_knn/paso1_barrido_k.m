% paso1_barrido_k.m
% Paso 1 — Ejercicio 1 (KNN): Preprocesado, modelo base (k=5) y barrido de k
% en el espacio original (3072 caracteristicas RGB) sobre Train y Validation.

clear; clc; close all;

% Configurar rutas para guardar graficas en Ejercicio1_kNN y usar archivos de Scripts
carpeta_ej = fileparts(mfilename('fullpath'));
if isempty(carpeta_ej)
    carpeta_ej = pwd;
end
carpeta_base = fileparts(carpeta_ej);
if exist(fullfile(carpeta_base, 'cargar_datos.m'), 'file')
    addpath(carpeta_base);
end

% 1. Carga oficial de datos (formato 'plano': 3072 caracteristicas RGB en [0, 1])
[X_train, y_train, X_val, y_val, ~, ~, ~] = cargar_datos('plano');

% 2. Barrido de k en espacio original (incluye el modelo base k = 5)
k_valores  = [1, 3, 5, 7, 9, 15, 25];
n_k        = numel(k_valores);
acc_train  = zeros(1, n_k);
acc_val    = zeros(1, n_k);
tiempo_val = zeros(1, n_k);

fprintf('=== PASO 1: BARRIDO DE k EN ESPACIO ORIGINAL (3072 DIMS) ===\n');
fprintf('%-6s %-16s %-16s %-16s\n', 'k', 'Acc_Train (%)', 'Acc_Val (%)', 'Tiempo Val (s)');
fprintf('%s\n', repmat('-', 1, 56));

for i = 1:n_k
    k = k_valores(i);
    mdl = fitcknn(X_train, y_train, 'NumNeighbors', k);

    acc_train(i) = mean(predict(mdl, X_train) == y_train);

    t0 = tic;
    pred_val = predict(mdl, X_val);
    tiempo_val(i) = toc(t0);
    acc_val(i) = mean(pred_val == y_val);

    fprintf('%-6d %-15.2f%% %-15.2f%% %-16.3f\n', ...
        k, acc_train(i)*100, acc_val(i)*100, tiempo_val(i));
end

% 3. Grafica comparativa Train vs Validation (Tarea 4)
figure('Color', 'w', 'Position', [100 100 740 450]);
plot(k_valores, acc_train * 100, '-o', 'LineWidth', 1.8, 'MarkerSize', 7); hold on;
plot(k_valores, acc_val   * 100, '-s', 'LineWidth', 1.8, 'MarkerSize', 7);
grid on;
xticks(k_valores);
xlabel('Numero de vecinos (k)');
ylabel('Accuracy (%)');
title('KNN (3072 caracteristicas): Accuracy en Train vs Validation');
legend('Train', 'Validation', 'Location', 'best');

exportgraphics(gcf, fullfile(carpeta_ej, 'knn_barrido_k.png'), 'Resolution', 300);
fprintf('\nGrafica guardada en: %s\n', fullfile(carpeta_ej, 'knn_barrido_k.png'));
