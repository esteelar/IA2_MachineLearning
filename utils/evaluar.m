function resultados = evaluar(yTrue, yPred, scores, classNames)
% EVALUAR  Evaluacion completa de un clasificador multiclase.
%
%   evaluar(yTrue, yPred, scores, classNames)
%
%   Calcula e imprime accuracy, precision/recall/F1 por clase y
%   macro-promediadas, y dibuja la matriz de
%   confusion. Ver docs/metrics.md para las definiciones.
%
%   Entradas:
%     yTrue      - etiquetas verdaderas (numericas 1..C o categorical con nombres 1..C)
%     yPred      - etiquetas predichas  (numericas 1..C o categorical con nombres 1..C)
%     scores     - argumento conservado por compatibilidad; no se utiliza.
%                  Puede pasarse [].
%     classNames - cell array con los C nombres de clase
%
%   Salida (opcional):
%     resultados - struct con los campos accuracy, precision, recall, f1,
%                  las versiones macro y la matriz de confusion.
%
%   Ejemplo:
%     [preds, scores] = predict(modelo, Xtest);
%     evaluar(y_test, preds, scores, class_names);

    yTrue = aIndice(yTrue);
    yPred = aIndice(yPred);
    nClases = numel(classNames);

    if isempty(yTrue) || numel(yTrue) ~= numel(yPred)
        error('evaluar: las etiquetas deben tener igual longitud no nula.');
    end
    v = [yTrue; yPred];
    if any(~isfinite(v) | v ~= fix(v) | v < 1 | v > nClases)
        error('evaluar: las etiquetas deben ser enteros entre 1 y %d.', nClases);
    end
    accuracy = mean(yTrue == yPred);

    C = confusionmat(yTrue, yPred, 'Order', 1:nClases);
    precision = zeros(nClases, 1);
    recall    = zeros(nClases, 1);
    f1        = zeros(nClases, 1);

    for c = 1:nClases
        TP = C(c, c);
        FP = sum(C(:, c)) - TP;
        FN = sum(C(c, :)) - TP;
        precision(c) = TP / max(TP + FP, eps);
        recall(c)    = TP / max(TP + FN, eps);
        f1(c) = 2 * precision(c) * recall(c) / max(precision(c) + recall(c), eps);

    end

    fprintf('\nAccuracy global: %.4f\n', accuracy);
    fprintf('Macro precision/recall/F1: %.3f / %.3f / %.3f\n', ...
        mean(precision), mean(recall), mean(f1));
    fprintf('\n');

    fprintf('%-12s %-10s %-10s %-10s %-8s\n', ...
        'Clase', 'Precision', 'Recall', 'F1', 'Soporte');
    for c = 1:nClases
        fprintf('%-12s %-10.3f %-10.3f %-10.3f %-8d\n', ...
            classNames{c}, precision(c), recall(c), f1(c), sum(C(c, :)));
    end

    figure;
    confusionchart(C, classNames, 'RowSummary', 'row-normalized');
    title(sprintf('Matriz de confusion (accuracy = %.3f)', accuracy));

    if nargout > 0
        resultados = struct( ...
            'accuracy', accuracy, ...
            'precision', precision, 'recall', recall, 'f1', f1, ...
            'macroPrecision', mean(precision), ...
            'macroRecall', mean(recall), ...
            'macroF1', mean(f1), ...
            'confusion', C);
    end
end

function v = aIndice(y)
    % Las categorias deben llamarse '1', '2', ..., 'C'.
    if ~isvector(y) || ~(isnumeric(y) || iscategorical(y)) || ~isreal(y)
        error('evaluar: se requiere un vector de etiquetas numericas o categorical.');
    end
    if iscategorical(y)
        v = str2double(string(y(:)));
    else
        v = double(y(:));
    end
end
