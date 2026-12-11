% paso3_evaluacion_test.m
% Paso 3 — Ejercicio 1 (KNN): Evaluacion final unica sobre Test con la
% configuracion congelada en Validation (k = 7, PCA = 50 componentes).

clear; clc; close all;

% Configurar rutas de carpeta de trabajo y carpeta de scripts comunes
carpeta_ej = fileparts(mfilename('fullpath'));
if isempty(carpeta_ej) || contains(carpeta_ej, 'Temp')
    if isfolder(fullfile(pwd, 'Ejercicio1_kNN'))
        carpeta_ej = fullfile(pwd, 'Ejercicio1_kNN');
    else
        carpeta_ej = pwd;
    end
end
carpeta_padre = fileparts(carpeta_ej);
if exist(fullfile(carpeta_padre, 'cargar_datos.m'), 'file')
    addpath(carpeta_padre);
elseif exist(fullfile(carpeta_padre, 'Scripts', 'cargar_datos.m'), 'file')
    addpath(fullfile(carpeta_padre, 'Scripts'));
end

archivo_log = fullfile(carpeta_ej, 'resultados_test_knn.txt');
if exist(archivo_log, 'file')
    delete(archivo_log);
end
diary(archivo_log);

% --- 1. CARGA OFICIAL DE DATOS ---
formato = 'plano';
[X_train, y_train, X_val, y_val, X_test, y_test, class_names] = cargar_datos(formato);

% --- 2. MODELO GANADOR CONGELADO EN VALIDATION (k = 7, PCA = 50) ---
k_mejor  = 7;
usar_pca = true;

% Ajuste PCA exclusivamente sobre X_train y proyeccion de Val y Test
t_pca = tic;
[coeff, scoreTrain, ~, ~, ~, mu] = pca(X_train, 'NumComponents', 50, 'Algorithm', 'eig');
scoreVal  = (X_val  - mu) * coeff;
scoreTest = (X_test - mu) * coeff;
tiempo_pca = toc(t_pca);

% Variante Sin PCA (para la tabla comparativa Val vs Test de la Tarea 5)
t0 = tic;
mdl_sin_pca = fitcknn(X_train, y_train, 'NumNeighbors', k_mejor);
acc_val_sin = mean(predict(mdl_sin_pca, X_val) == y_val);
[pred_test_sin, scores_test_sin] = predict(mdl_sin_pca, X_test);
tiempo_test_sin = toc(t0);
acc_test_sin = mean(pred_test_sin == y_test);

% Variante Con PCA 50 comp. (modelo ganador seleccionado en Validation)
t0 = tic;
mdl_con_pca = fitcknn(scoreTrain, y_train, 'NumNeighbors', k_mejor);
acc_val_con = mean(predict(mdl_con_pca, scoreVal) == y_val);
[pred_test_con, scores_test_con] = predict(mdl_con_pca, scoreTest);
tiempo_test_con = toc(t0);
acc_test_con = mean(pred_test_con == y_test);

fprintf('=== TABLA COMPARATIVA FINAL (TAREA 5: k = %d) ===\n', k_mejor);
fprintf('%-22s %-14s %-14s %-16s\n', 'Variante', 'Acc_Val (%)', 'Acc_Test (%)', 'Tiempo Test (s)');
fprintf('%s\n', repmat('-', 1, 68));
fprintf('%-22s %-13.2f%% %-13.2f%% %-16.3f\n', ...
    'Sin PCA (3072 dims)', acc_val_sin*100, acc_test_sin*100, tiempo_test_sin);
fprintf('%-22s %-13.2f%% %-13.2f%% %-16.3f (PCA: %.2f s)\n', ...
    'Con PCA (50 dims)',   acc_val_con*100, acc_test_con*100, tiempo_test_con, tiempo_pca);

% --- 3. EVALUACION FINAL UNICA SOBRE TEST CON evaluar.m ---
if usar_pca
    y_pred_test = pred_test_con;
    scores_test = scores_test_con;
else
    y_pred_test = pred_test_sin;
    scores_test = scores_test_sin;
end

assert(~isempty(y_pred_test), 'y_pred_test vacio.');

fprintf('\n=== EVALUACION OFICIAL EN TEST: KNN (k = %d, PCA = 50) ===\n', k_mejor);
evaluar(y_test, y_pred_test, scores_test, class_names);

ruta_cm = fullfile(carpeta_ej, 'knn_matriz_confusion.png');
exportgraphics(gcf, ruta_cm, 'Resolution', 300);
fprintf('\nMatriz de confusion guardada en: %s\n', ruta_cm);

diary off;
