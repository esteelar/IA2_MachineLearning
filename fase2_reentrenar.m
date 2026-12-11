% fase2_reentrenar.m
% FASE 2 - Reentrenamiento de los 4 modelos finales con las 12.000 imagenes.
%
% Normas:
%   - Ejecutar con la raiz del repo como carpeta actual, DESPUES de cerrar la Fase 1.
%   - Los hiperparametros se escriben aqui ya fijados, con un comentario que
%     diga de que tabla/figura de la memoria salen. Aqui NO se elige nada.
%   - Si el modelo usa PCA, mu y coeff se recalculan sobre las 12.000 imagenes
%     (mismo numero de componentes: 50).
%   - MLP y CNN: sin validacion, MaxEpochs fijo = epoca elegida en la Fase 1.
%   - Cada integrante edita SOLO su bloque (%% KNN, %% Naive Bayes, ...).
%   - Los modelos se guardan en modelos/ (no se sube a GitHub) y los usa
%     fase3_predecir.m.
 
clear; clc; close all;

addpath('utils');
addpath('ex1_knn', 'ex2_bayes', 'ex3_mlp', 'ex4_cnn'); % funciones de los ejercicios
if ~isfolder('modelos'), mkdir('modelos'); end

% --- Las 12.000 imagenes, con la misma normalizacion que en la Fase 1 ---
[Xa, ya, Xb, yb, Xc, yc] = cargar_datos('plano');
X_plano = [Xa; Xb; Xc];           % [12000 x 3072]
y_todo  = [ya; yb; yc];           % [12000 x 1]

[Xa, ~, Xb, ~, Xc] = cargar_datos('imagen');
X_imagen = cat(4, Xa, Xb, Xc);    % [32 x 32 x 3 x 12000]
clear Xa Xb Xc ya yb yc