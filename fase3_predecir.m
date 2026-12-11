% fase3_predecir.m
% FASE 3 - Prediccion sobre el test final (data/cifar_test.mat) y
% generacion de resultados.mat (30 % de la nota).
%
% Normas:
%   - cifar_test.mat se publica 24 h antes del examen. NUNCA se usa para
%     entrenar ni para elegir nada.
%   - Se preprocesa exactamente igual que en cargar_datos.m.
%   - Si un modelo usa PCA, se aplica con el mu y coeff guardados en la Fase 2.
%   - Las predicciones deben ser vectores columna de enteros 1..6, en el
%     orden original de las imagenes.
 
clear; clc; close all;

addpath('utils');
addpath('ex1_knn', 'ex2_bayes', 'ex3_mlp', 'ex4_cnn'); % funciones de los ejercicios