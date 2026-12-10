function [X_train, y_train, X_val, y_val, X_test, y_test, class_names] = cargar_datos(formato)
% CARGAR_DATOS Carga cifar_subset.mat y particion.mat desde la carpeta del proyecto.
%   formato: 'plano'  -> double [N x 3072] en [0, 1] (para KNN, Bayes y MLP)
%            'imagen' -> single [32 x 32 x 3 x N] en [0, 1] (para CNN)

if nargin < 1
    formato = 'plano';
end

carpeta = fileparts(mfilename('fullpath'));
raiz = fileparts(carpeta); % raiz del repositorio
addpath(carpeta); % Hace accesible evaluar.m (tambien en utils/) desde cualquier directorio

ruta_datos = fullfile(raiz, 'data', 'cifar_subset.mat');
ruta_part  = fullfile(raiz, 'data', 'particion.mat');

assert(isfile(ruta_datos), 'Falta data/cifar_subset.mat en el repositorio.');
assert(isfile(ruta_part),  'Falta data/particion.mat en el repositorio.');

d = load(ruta_datos, 'X_train', 'y_train', 'class_names');
load(ruta_part, 'idx_train', 'idx_val', 'idx_test');

% Verificacion automatica de que todos usan el particion.mat oficial
assert(sum(idx_test(1:100)) == 613793, ...
    'ERROR: No estas usando el particion.mat oficial del equipo (checksum incorrecto).');

y_all = d.y_train(:);
class_names = d.class_names;

switch lower(formato)
    case 'plano'
        X_norm  = double(reshape(d.X_train, size(d.X_train, 1), [])) / 255;
        X_train = X_norm(idx_train, :);
        X_val   = X_norm(idx_val, :);
        X_test  = X_norm(idx_test, :);

    case 'imagen'
        X_norm  = single(permute(d.X_train, [2 3 4 1])) / 255;
        X_train = X_norm(:, :, :, idx_train);
        X_val   = X_norm(:, :, :, idx_val);
        X_test  = X_norm(:, :, :, idx_test);

    otherwise
        error('Formato no reconocido: usa ''plano'' o ''imagen''.');
end

y_train = y_all(idx_train);
y_val   = y_all(idx_val);
y_test  = y_all(idx_test);
end