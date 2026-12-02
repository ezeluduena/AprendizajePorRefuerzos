# TP 2026 — Decision Transformer e IQL para recomendaciones

DiploDatos 2026 · Aprendizaje por Refuerzos · Dataset: Netflix (752 ítems, 8 grupos de usuarios).

Entrenamos dos métodos de aprendizaje por refuerzo offline, **Decision Transformer (DT)** e **Implicit Q-Learning (IQL)**, sólo con el historial de un sistema de recomendación, y los comparamos con líneas base bajo el protocolo común del curso: sesiones simuladas de 20 recomendaciones, con grupo visible, grupo oculto y warm-up de 5 ítems. Además estudiamos el condicionamiento por retorno del DT y qué cambia cuando los logs vienen de un sistema anterior mejor que el azar.

## Dónde está cada cosa

| Qué | Dónde |
|---|---|
| **Reporte** (problema, protocolo, modelos, resultados, comparación DT/IQL, límites) | [`docs/REPORTE.md`](docs/REPORTE.md) |
| **Bitácora** (recorrido, decisiones, verificaciones, uso de IA) | [`docs/DECISIONES.md`](docs/DECISIONES.md) |
| Notebooks ejecutados, numerados en orden de ejecución | `01_eda.ipynb` … `09_entrenar_finales.ipynb` |
| Implementación de DT e IQL, entrenamiento y evaluador batcheado | [`modelos/`](modelos/) |
| Tests propios (no fuga del DT, terminal y aislamiento de gradientes en IQL, equivalencia del evaluador) | [`tests/`](tests/) |
| Protocolo común del curso: datos, simulador, líneas base, logs, métricas | [`protocolo/`](protocolo/) |
| Resultados: tablas, figuras, configuraciones, curvas y checkpoints | [`outputs/`](outputs/) |
| Datos provistos por el curso | [`data/`](data/) |
| Enunciado del curso | [`CONSIGNA.md`](CONSIGNA.md), [`GUIA.md`](GUIA.md), [`RUBRICA.md`](RUBRICA.md) |

## Notebooks

| Notebook | Qué hace | Consigna | Hardware |
|---|---|---|---|
| `01_eda.ipynb` | Exploración de datos: política de registro, grupos y episodios | §1 | CPU |
| `02_analisis_local.ipynb` | Líneas base contra el protocolo, cobertura de logs `mixto`, sesgo de `item_mean` | §3, §5 | CPU |
| `03_dt_gpu.ipynb` | DT con logs originales: búsqueda, selección en validación, 3 semillas | §2.1, §2.3 | GPU |
| `04_dt_gpu_mixto.ipynb` | Igual que 03, con logs `mixto` | §2.1, §5 | GPU |
| `05_IQL_gpu.ipynb` | IQL con logs originales: arquitectura, grilla τ, β, γ, 3 semillas | §2.2, §2.3 | GPU |
| `06_IQL_gpu_mixto.ipynb` | Igual que 05, con logs `mixto` | §2.2, §5 | GPU |
| `07_experimentos_gpu.ipynb` | γ = 0 frente a γ = 0,9, return conditioning, adaptación por paso y **test final** | §2.2, §3, §4 | GPU |
| `08_comparacion.ipynb` | Tablas y figuras del reporte | §3, §4, §5 | CPU |
| `09_entrenar_finales.ipynb` | Reentrena sólo las configuraciones finales, sin búsqueda (opcional) | §2.3 | GPU |

Los notebooks 03–04 y 05–06 tienen el mismo código; sólo cambia `LOGS = "random"` por `LOGS = "mixto"`.

## Cómo reproducir

### 1. Entorno

Con Python 3.12, desde la raíz del repositorio:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r 2026/tp/requirements.txt
python -m pip install jupyter nbconvert ipykernel
cd 2026/tp
```

Todo lo que sigue se ejecuta desde `2026/tp`. Las corridas de GPU se hicieron con torch 2.15.0+cu132 en una NVIDIA A30, con precisión mixta bf16.

### 2. Tests

```bash
python -m pytest protocolo/tests tests
```

### 3. Líneas base (CPU)

```bash
python -m protocolo.evaluar --dataset netflix --output outputs/baselines_netflix
python -m protocolo.evaluar --dataset netflix --logs mixto --output outputs/baselines_netflix_mixto
```

La primera vez con `--logs mixto` se generan los logs del sistema anterior y se guardan en `outputs/logs/`.

### 4. Notebooks

```bash
run() { jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$@"; }

run 01_eda.ipynb 02_analisis_local.ipynb                                       # CPU
run 03_dt_gpu.ipynb 04_dt_gpu_mixto.ipynb 05_IQL_gpu.ipynb 06_IQL_gpu_mixto.ipynb  # GPU: búsqueda y 3 semillas
run 07_experimentos_gpu.ipynb                                                   # GPU: experimentos y test final
run 08_comparacion.ipynb                                                        # CPU: tablas y figuras
```

- **Test se evalúa una sola vez**, desde `07_experimentos_gpu.ipynb` (`RUN_TEST = True`). En 03–06, `RUN_TEST = False`. Todas las decisiones se tomaron antes, en validación.
- **Prueba rápida:** con `SMOKE = True` en la primera celda de código, cada notebook de GPU corre de punta a punta con pocos usuarios y pocos batches, y escribe en una carpeta `*_smoke/`.
- **Sólo las configuraciones finales:** `run 09_entrenar_finales.ipynb` reentrena DT e IQL sin búsqueda. Con precisión mixta en GPU los resultados pueden moverse en el orden del desvío entre semillas.

### Artefactos de los modelos finales

Cada semilla (0, 1 y 2) guarda `config.json`, `historial.csv` (curvas completas) y el checkpoint:

- DT: `outputs/dt_gpu_<logs>/final_gd0.0/seed<k>/modelo.pt`
- IQL: `outputs/iql_gpu_<logs>/final/seed<k>/modelo_iql.pt`

con `<logs>` igual a `random` o `mixto`.
