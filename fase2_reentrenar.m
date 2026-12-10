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
