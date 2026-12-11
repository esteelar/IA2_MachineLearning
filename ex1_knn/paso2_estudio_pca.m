% paso2_estudio_pca.m
% Paso 2 — Ejercicio 1 (KNN): Reduccion de dimensionalidad con PCA (50 comp.)
% ajustada exclusivamente sobre X_train y evaluada en Validation.

clear; clc; close all;

% Configurar rutas de forma segura (incluso si se ejecuta desde buffer temporal)
carpeta_ej = fileparts(mfilename('fullpath'));
if isempty(carpeta_ej) || contains(carpeta_ej, 'Temp')
    if isfolder(fullfile(pwd, 'Ejercicio1_kNN'))
        carpeta_ej = fullfile(pwd, 'Ejercicio1_kNN');
    else
        carpeta_ej = pwd;
    end
end
carpeta_base = fileparts(carpeta_ej);
if exist(fullfile(carpeta_base, 'cargar_datos.m'), 'file')
    addpath(carpeta_base);
end

% 1. Carga oficial de datos ('plano': 3072 caracteristicas RGB en [0, 1])
[X_train, y_train, X_val, y_val, ~, ~, ~] = cargar_datos('plano');

% 2. Ajuste de PCA exclusivamente sobre X_train (sin fuga de datos)
t_pca = tic;
[coeff, scoreTrain, ~, ~, explained, mu] = pca(X_train, ...
    'NumComponents', 50, 'Algorithm', 'eig');
scoreVal = (X_val - mu) * coeff;
tiempo_pca_ajuste = toc(t_pca);

fprintf('=== PASO 2: ESTUDIO DE PCA (50 COMPONENTES) EN VALIDATION ===\n');
fprintf('Varianza explicada por 50 componentes: %.2f%% (ajuste + proyeccion: %.2f s)\n\n', ...
    sum(explained(1:50)), tiempo_pca_ajuste);

% 3. Comparacion Sin PCA (3072 dims) vs Con PCA (50 dims) en Validation
k_valores    = [1, 3, 5, 7, 9, 15, 25];
n_k          = numel(k_valores);
acc_val_sin  = zeros(1, n_k);
acc_val_con  = zeros(1, n_k);
t_val_sin    = zeros(1, n_k);
t_val_con    = zeros(1, n_k);

fprintf('%-6s %-17s %-17s %-15s %-15s %-15s\n', ...
    'k', 'Val Sin PCA (%)', 'Val Con PCA (%)', 'Mejora (pp)', 'T_SinPCA (s)', 'T_ConPCA (s)');
fprintf('%s\n', repmat('-', 1, 88));

for i = 1:n_k
    k = k_valores(i);

    mdl_sin = fitcknn(X_train, y_train, 'NumNeighbors', k);
    t0 = tic;
    pred_sin = predict(mdl_sin, X_val);
    t_val_sin(i) = toc(t0);
    acc_val_sin(i) = mean(pred_sin == y_val);

    mdl_con = fitcknn(scoreTrain, y_train, 'NumNeighbors', k);
    t0 = tic;
    pred_con = predict(mdl_con, scoreVal);
    t_val_con(i) = toc(t0);
    acc_val_con(i) = mean(pred_con == y_val);

    fprintf('%-6d %-16.2f%% %-16.2f%% %+13.2f pp %-15.3f %-15.3f\n', ...
        k, acc_val_sin(i)*100, acc_val_con(i)*100, ...
        (acc_val_con(i) - acc_val_sin(i))*100, t_val_sin(i), t_val_con(i));
end

% 4. Grafica comparativa Sin PCA vs Con PCA en Validation
figure('Color', 'w', 'Position', [120 120 740 450]);
plot(k_valores, acc_val_sin * 100, '-s', 'LineWidth', 1.8, 'MarkerSize', 7); hold on;
plot(k_valores, acc_val_con * 100, '-^', 'LineWidth', 1.8, 'MarkerSize', 7);
grid on;
xticks(k_valores);
xlabel('Numero de vecinos (k)');
ylabel('Accuracy en Validation (%)');
title('KNN: Efecto de PCA (50 comp.) en Validation');
legend('Sin PCA (3072 dims)', 'Con PCA (50 dims)', 'Location', 'best');

ruta_fig = fullfile(carpeta_ej, 'knn_pca_comparacion.png');
exportgraphics(gcf, ruta_fig, 'Resolution', 300);
fprintf('\nGrafica guardada en: %s\n', ruta_fig);
