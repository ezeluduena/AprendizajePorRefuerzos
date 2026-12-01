# Comandos para reproducir el TP

Todos los comandos se ejecutan **desde `2026/tp`**, salvo la creación del entorno. Cada sección dice si corre en CPU o necesita GPU. Los resultados van a `outputs/`.

| Paso | Qué produce | Hardware |
|---|---|---|
| 1. Entorno | `.venv` | — |
| 2. Tests | Verificación del protocolo y de los modelos | CPU, segundos |
| 3. Líneas base | Tabla del protocolo en test y en validación | CPU, minutos |
| 4. Exploración y análisis local | `01_eda.ipynb`, `02_analisis_local.ipynb` | CPU, minutos |
| 5. DT e IQL (búsqueda, 3 semillas, validación) | Checkpoints y CSV de validación | GPU |
| 6. Experimentos adicionales | γ, return conditioning, curvas por paso | GPU |
| 7. Test final (una sola vez) | Tablas de test | GPU |
| 8. Consolidación | Tablas y figuras del reporte | CPU |

## 1. Entorno

Con Python 3.12, desde la raíz del repositorio:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r 2026/tp/requirements.txt
python -m pip install jupyter nbconvert ipykernel    # para ejecutar los notebooks desde la terminal
cd 2026/tp
```

Para registrar las versiones usadas (va a la bitácora):

```bash
python -c "import torch, numpy, pandas; print(torch.__version__, numpy.__version__, pandas.__version__, torch.cuda.is_available())"
nvidia-smi --query-gpu=name,driver_version --format=csv    # sólo en la máquina con GPU
```

Versiones usadas en las corridas de GPU: torch 2.15.0+cu132, NVIDIA A30.

## 2. Tests

```bash
python -m pytest protocolo/tests          # protocolo: sesiones, métricas, particiones, logs
python -m pytest tests                    # DT, IQL y evaluador batcheado
python -m pytest protocolo/tests tests    # todo junto (42 tests)
```

Tests clave para el reporte:

```bash
python -m pytest tests/test_dt.py::test_prediction_at_t_ignores_current_and_future_tokens   # no fuga del DT
python -m pytest tests/test_iql.py::test_td_target_terminal_and_gamma_zero                  # terminal en IQL
python -m pytest tests/test_iql.py::test_gradient_isolation                                 # cada pérdida, su red
python -m pytest tests/test_evaluacion.py                                                   # evaluate_fast = protocolo oficial
```

## 3. Líneas base con el protocolo

Cada comando evalúa `random`, `popularity`, `item_mean`, `group_mean` y `group_posterior` con 3 semillas, warm-up 0 y 5, y grupo visible y oculto. Escribe `sesiones.csv`, `resumen.csv` y `resumen_por_grupo.csv` en la carpeta de `--output`.

**Test** (deben coincidir con la tabla de `protocolo/PROTOCOLO.md`):

```bash
python -m protocolo.evaluar --dataset netflix --output outputs/baselines_netflix
python -m protocolo.evaluar --dataset netflix --logs mixto --output outputs/baselines_netflix_mixto
python -m protocolo.evaluar --dataset netflix --logs experto --output outputs/baselines_netflix_experto   # opcional
```

Con `--logs mixto` o `experto`, las líneas base se ajustan con esos logs y se agrega el sistema anterior con ε = 0 como referencia. La primera vez se generan los logs y se guardan en `outputs/logs/` (menos de un minuto).

**Validación** (catálogo restringido a los ítems de cada usuario; no comparable con test):

```bash
python -m protocolo.evaluar --dataset netflix --split val --output outputs/baselines_netflix_val
python -m protocolo.evaluar --dataset netflix --split val --logs mixto --output outputs/baselines_netflix_mixto_val
```

Otras opciones: `--warmup 0 5`, `--seeds 0 1 2`, `--horizon 20` (son los valores por defecto).

## 4. Exploración y análisis local (CPU)

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_analisis_local.ipynb
```

`02_analisis_local.ipynb` necesita las carpetas `outputs/baselines_netflix` y `outputs/baselines_netflix_mixto` del paso 3. Escribe en `outputs/analisis_local/` la verificación de líneas base, la cobertura de los logs, el sesgo de `item_mean` y las curvas por paso de las líneas base.

## 5. Entrenamiento y validación de DT e IQL (GPU)

Cada notebook hace la búsqueda de hiperparámetros, entrena 3 semillas con la configuración elegida y evalúa en validación contra las líneas base ajustadas con los mismos logs. Dejar `RUN_TEST = False`: el test se corre una sola vez en el paso 7.

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 03_dt_gpu.ipynb          # DT, logs random
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 04_dt_gpu_mixto.ipynb    # DT, logs mixto
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 05_IQL_gpu.ipynb         # IQL, logs random
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 06_IQL_gpu_mixto.ipynb   # IQL, logs mixto
```

Salidas: `outputs/dt_gpu_<logs>/` (`hpo/`, `final_gd0.0/seed<k>/`, `final_gd0.3/seed<k>/`, `dt_val_barrido.csv`, `comparacion_val.csv`) e `outputs/iql_gpu_<logs>/` (`hpo/`, `grid/`, `final/seed<k>/`, `iql_val_sesiones.csv`). Cada checkpoint tiene `config.json` e `historial.csv` al lado.

Para correrlos en segundo plano y que no se corten si se cierra la sesión:

```bash
nohup jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 03_dt_gpu.ipynb > logs_dt_gpu.txt 2>&1 &
```

**Prueba rápida** antes de una corrida larga: cambiar `SMOKE = False` por `SMOKE = True` en la primera celda de código. Usa pocos usuarios y pocos batches, y escribe en `outputs/<modelo>_gpu_smoke/`.

**Reentrenar sólo las configuraciones finales, sin búsqueda** (alternativa reproducible):

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 09_entrenar_finales.ipynb
```

Escribe en `outputs/final_local/`. Con AMP en GPU, reentrenar puede dar números levemente distintos (del orden del desvío entre semillas). El test se evalúa con los checkpoints del paso 5, que son los que tienen resultados de validación.

**Entrenar un DT suelto desde la terminal:**

```bash
python -m modelos.entrenamiento --dataset netflix --seed 0 --epochs 40 --batch-size 1024 --lr 0.00097 \
    --d-model 128 --n-heads 4 --n-layers 3 --dropout 0.2 --group-dropout 0.0 --amp --output outputs/dt_cli/seed0
python -m modelos.entrenamiento --dataset netflix --max-batches 3 --epochs 1 --device cpu --output outputs/dt_cli_smoke   # prueba en CPU
```

## 6. Experimentos adicionales en validación (GPU)

`07_experimentos_gpu.ipynb` usa los checkpoints del paso 5 y los CSV de `outputs/analisis_local/`. Cada sección se activa con su bandera en la primera celda de código:

| Bandera | Sección | ¿Entrena? |
|---|---|---|
| `RUN_GAMMA` | IQL con γ = 0 y γ = 0,9, 3 semillas cada uno | Sí (12 entrenamientos cortos) |
| `RUN_RC` | Return conditioning ampliado y relativo al grupo | No |
| `RUN_STEPS` | Rating por paso de DT, IQL π e IQL máximo de Q | No |
| `RUN_TEST` | Test final (paso 7) | No |

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 07_experimentos_gpu.ipynb
```

Salidas en `outputs/experimentos_gpu/`. Con `SMOKE = True` escribe en `outputs/experimentos_gpu_smoke/`.

## 7. Test final (una sola vez, GPU)

Antes, confirmar en `DECISIONES.md` que las configuraciones están congeladas. Después:

```bash
sed -i 's/RUN_TEST = False/RUN_TEST = True/' 07_experimentos_gpu.ipynb
sed -i 's/RUN_GAMMA = True/RUN_GAMMA = False/; s/RUN_STEPS = True/RUN_STEPS = False/' 07_experimentos_gpu.ipynb   # si ya se corrieron
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 07_experimentos_gpu.ipynb
```

Dejar `RUN_RC = True` para que también corra el return conditioning en test. Evalúa los 1.600 usuarios de test con los 3 checkpoints de cada modelo, 3 semillas de evaluación y las 4 condiciones, junto con las líneas base ajustadas con los mismos logs. Escribe:

- `outputs/dt_gpu_<logs>/eval/test/` y `outputs/iql_gpu_<logs>/eval/test/`: `sesiones.csv`, `resumen.csv` y `resumen_por_grupo.csv`, que lee `08_comparacion.ipynb`;
- `outputs/experimentos_gpu/test_dispersion_semillas_<logs>.csv`: media y desvío entre semillas en test;
- `outputs/experimentos_gpu/dt_rc_*_test.csv`: return conditioning en test.

El test se corre sólo desde `07_experimentos_gpu.ipynb`. Dejar `RUN_TEST = False` en `03_dt_gpu.ipynb`, `04_dt_gpu_mixto.ipynb` e `05_IQL_gpu.ipynb`, `06_IQL_gpu_mixto.ipynb` para no evaluar test dos veces.

## 8. Consolidación (CPU)

Con `outputs/` completo (si los modelos se entrenaron en otra máquina, copiar esa carpeta):

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 08_comparacion.ipynb
```

Escribe en `outputs/comparacion/` las tablas de validación y de test, la dispersión entre semillas, los resultados por grupo y las figuras de return conditioning y de calidad de logs. Con esos archivos se completan los huecos **[TEST]** y **[GPU]** de `REPORTE.md`.

## Orden completo

```bash
# CPU
python -m pytest protocolo/tests tests
python -m protocolo.evaluar --dataset netflix --output outputs/baselines_netflix
python -m protocolo.evaluar --dataset netflix --logs mixto --output outputs/baselines_netflix_mixto
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_eda.ipynb 02_analisis_local.ipynb

# GPU
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 03_dt_gpu.ipynb 04_dt_gpu_mixto.ipynb 05_IQL_gpu.ipynb 06_IQL_gpu_mixto.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 07_experimentos_gpu.ipynb   # validación (RUN_TEST = False)
sed -i 's/RUN_TEST = False/RUN_TEST = True/; s/RUN_GAMMA = True/RUN_GAMMA = False/; s/RUN_STEPS = True/RUN_STEPS = False/' 07_experimentos_gpu.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 07_experimentos_gpu.ipynb   # test, una sola vez

# CPU
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 08_comparacion.ipynb
```
