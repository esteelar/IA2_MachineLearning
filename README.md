# Trabajo 2 — IA Aplicada: clasificación de imágenes CIFAR-10 (6 clases)

Cuatro clasificadores (KNN, Naive Bayes, MLP y CNN) en MATLAB sobre un subconjunto de CIFAR-10 con 6 clases y 12.000 imágenes etiquetadas.

## Equipo

| Ejercicio | Método | Script | Responsable |
|---|---|---|---|
| — | Partición y paquete base | `utils/cargar_datos.m`, `utils/plantilla_base.m`, `data/particion.mat` | Dani |
| 1 | K-Nearest Neighbors | `ex1_knn.m` | Dani |
| 2 | Naive Bayes Gaussiano | `ex2_bayes.m` | Jaime |
| 3 | Perceptrón multicapa (MLP) | `ex3_mlp.m` | Estel |
| 4 | Red convolucional (CNN) | `ex4_cnn.m` | Ander |

## Estructura

```text
├── README.md
├── .gitignore
├── fase2_reentrenar.m        reentrena los 4 modelos con las 12.000 imágenes
├── fase3_predecir.m          predice sobre cifar_test.mat y genera resultados.mat
├── Trabajo 2.docx            decisiones metodológicas y normas del equipo
│
├── data/
│   ├── cifar_subset.mat      dataset (12000×32×32×3 uint8)
│   ├── particion.mat         índices oficiales Train/Val/Test (semilla 42)
│   └── cifar_test.mat        test final sin etiquetas (se publica 24 h antes del examen)
│
├── utils/
│   ├── cargar_datos.m        carga, normaliza a [0, 1] y parte los datos
│   ├── evaluar.m             métricas y matriz de confusión (proporcionado por el profesorado)
│   └── plantilla_base.m      plantilla común: copiar dentro de la carpeta de cada ejercicio
│
├── ex1_knn/                  (misma estructura, prefijo ex1_)
│   └── resultados/           figuras .png, salida de consola .txt, tablas .csv
├── ex2_bayes/                (misma estructura, prefijo ex2_)
│   └── resultados/           figuras .png, salida de consola .txt, tablas .csv
├── ex3_mlp/                  (misma estructura, prefijo ex3_)
│   └── resultados/           figuras .png, salida de consola .txt, tablas .csv
└── ex4_cnn/                  (misma estructura, prefijo ex4_)
    └── resultados/           figuras .png, salida de consola .txt, tablas .csv
```

## Requisitos

- MATLAB **R2023b o posterior** (`trainnet`, `minibatchpredict` y `scores2label` existen desde R2023b).
- Toolboxes: **Statistics and Machine Learning** (los 4 ejercicios, incluido `evaluar.m`) y **Deep Learning** (ejercicios 3 y 4). Parallel Computing es opcional, solo para usar GPU.
- Para comprobarlo en la ventana de comandos (todos deben devolver un valor distinto de 0):
  ```matlab
  exist('fitcknn','file'), exist('fitcnb','file'), exist('pca','file')
  exist('trainnet','file'), exist('minibatchpredict','file'), exist('scores2label','file')
  ```

## Cómo ejecutar

1. Clona el repo y abre en MATLAB la carpeta correcta como carpeta actual: **la carpeta del ejercicio** (por ejemplo, `ex3_mlp/`) para trabajar en un ejercicio, **`utils/`** para comprobar la plantilla, o **la raíz** para las Fases 2 y 3. Los scripts buscan `utils/` y `data/` con rutas relativas y no funcionan desde otra carpeta.
2. Ejecuta `utils/plantilla_base.m`. Si todo está bien, se para con el mensaje *"Plantilla conectada correctamente…"*. Si en cambio sale el error de checksum, no estás usando el `particion.mat` oficial.
3. Orden del trabajo:

| Fase | Qué se hace | Scripts | Para qué |
|---|---|---|---|
| 1 | Selección de modelos en Validation y evaluación **una sola vez** en Test (70/15/15) | `ex1_knn.m` … `ex4_cnn.m` | Memoria (70 %) |
| 2 | Reentrenamiento con las 12.000 imágenes con los hiperparámetros ya fijados (escritos directamente en el script) | `fase2_reentrenar.m` | — |
| 3 | Predicción sobre `cifar_test.mat` | `fase3_predecir.m` → `resultados.mat` | Entrega (30 %) |

## Normas del equipo

Están resumidas aquí. El detalle y la justificación están en `Trabajo 2.docx`.

- **No se tocan** `utils/cargar_datos.m`, `utils/evaluar.m`, `utils/plantilla_base.m`, `data/particion.mat` ni `data/cifar_subset.mat`. Si hace falta cambiar algo de ellos, se decide en equipo y se hace en un commit aparte.
- Cada ejercicio tiene su carpeta `exN_*/`, todas las funciones del ejercicio van en esa misma carpeta, son una **copia de `utils/plantilla_base.m`**, y su nombre empieza por el número del ejercicio (`ex1_`, `ex2_`, `ex3_`, `ex4_`; por ejemplo, `ex3_entrenar.m`): las Fases 2 y 3 añaden las cuatro carpetas al path, y dos funciones con el mismo nombre chocarían. Usa `formato = 'plano'` para KNN, Bayes y MLP, y `'imagen'` para la CNN. Tu código va solo en el bloque 2, y `evaluar.m` se llama una sola vez, al final, sobre Test.
- Los hiperparámetros se eligen **solo con Validation**. Para elegir se mira la accuracy. Precision, Recall y F1 sirven para analizar los errores.
- Una diferencia de menos de ~2 pp cuenta como empate, y en caso de empate gana el modelo más simple. En MLP y CNN, las configuraciones finalistas se repiten con las semillas 42, 43 y 44.
- El **PCA se ajusta solo sobre `X_train`**, y Validation y Test se proyectan con `mu` y `coeff`.
- Las etiquetas categóricas se crean con `categorical(y, 1:6)`, porque `evaluar.m` exige categorías `'1'`…`'6'`.
- Antes de empezar a desarrollar cualquier script o consultar soporte externo, parte siempre de la estructura del repositorio, `Trabajo 2.docx` (protocolo metodológico y decisiones previas), el enunciado del ejercicio y `utils/plantilla_base.m`.

## Qué subir de cada ejercicio

- La carpeta `exN_*/` con los scripts. Todo tiene que ejecutarse sin errores con esa carpeta como carpeta actual.
- En `exN_*/resultados/`: la tabla y las gráficas de validación, la salida de consola de `evaluar.m`, la matriz de confusión en `.png` y los tiempos de entrenamiento e inferencia.
- La configuración congelada del modelo final, incluido `MaxEpochs` en MLP y CNN, añadida en tu bloque de `fase2_reentrenar.m` con un comentario que indique de qué tabla o figura de la memoria sale cada valor.

## Entrega final (`resultados.mat`)

Contiene `emails` (un cell array con los correos institucionales) y los vectores `preds_knn`, `preds_bayes`, `preds_mlp` y `preds_cnn`. Cada uno es un vector columna de enteros del 1 al 6, en el orden original de `cifar_test.mat`. Antes de entregarlo, comprobad que están todos los correos y que están bien escritos.
