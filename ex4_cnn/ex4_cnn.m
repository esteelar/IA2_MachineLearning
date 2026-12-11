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

if isfolder('utils'), addpath('utils'); else, addpath(fullfile('..','utils')); end % cargar_datos.m y evaluar.m estan en utils/ (ejecutar desde la raiz del repo)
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



% =========================================================================


% --- 3. EVALUACION FINAL SOBRE TEST (EJECUTAR UNA SOLA VEZ AL FINAL) ---
% Sustituye [] por el vector [1800x1] de predicciones de tu modelo ganador sobre X_test:
y_pred_test = [];
scores_test = []; % Opcional: matriz de probabilidades/scores de predict (o dejar [])

assert(~isempty(y_pred_test), ...
    'Plantilla conectada correctamente. Ahora escribe tu ejercicio en el bloque 2 y rellena y_pred_test.');

evaluar(y_test, y_pred_test, scores_test, class_names);