# Decisiones de selección y bitácora

Bitácora del TP: decisiones tomadas **antes de evaluar en test**, verificaciones realizadas y uso de IA.

## 1. Configuraciones congeladas

### 1.1 Decision Transformer

- **Variante primaria:** `group_dropout = 0,0`, retorno pedido **97**, para logs `random` y `mixto`.
- **Regla de selección (fijada antes de mirar los resultados):** para cada variante de `group_dropout` (0,0 y 0,3) se toma su mejor retorno pedido dentro del soporte de train ({65, 81, 89, 97}). Gana la variante con mayor normalizado medio sobre las 4 condiciones (warm-up 0/5 × grupo visible/oculto), en validación (400 usuarios, 3 semillas de entrenamiento × 3 de evaluación).
- **Limitación declarada:** con `group_dropout = 0` el token "grupo desconocido" no se entrena. En las condiciones con grupo oculto, el modelo recibe un embedding que sólo fue inicializado (std 0,02) y achicado por el weight decay. Se reporta gd = 0,3 como comparación en esas condiciones. En validación, gd = 0,0 rinde mejor también con grupo oculto (0,550 contra 0,536 con logs `random`).
- **Retorno 97:** es el máximo de los episodios de train con logs originales (p99 = 89). Está dentro del soporte, pero en el borde. El barrido muestra que el DT obtiene casi exactamente el retorno pedido en cada grupo, hasta el techo de ese grupo; por encima de 97 (110 y 125) el resultado no cambia: no extrapola, satura. Pedir 97 equivale a pedir lo máximo alcanzable en cada grupo.
- **Checkpoint:** dentro de cada corrida, `train_dt` conserva la época de menor cross-entropy de validación (IQL usa la última época). La configuración y el retorno pedido se eligieron con el protocolo; la época, por pérdida. Se declara como diferencia de criterio.

**Decisión (2026-11-30):** se mantiene gd = 0 como primario en todas las condiciones y se justifica en el reporte, con gd = 0,3 como comparación.

### 1.2 IQL

| Logs | Arquitectura | τ | β | γ |
|---|---|---:|---:|---:|
| `random` | d_model 128, 4 cabezas, 2 capas, dropout 0, lr 5,38e-4, wd 0,1, batch 512, 10 épocas, `group_dropout` 0,3 | 0,7 | 3 | 0,9 |
| `mixto` | igual | 0,9 | 3 | 0,0 |

- **Regla de selección:** búsqueda aleatoria de arquitectura (8 trials, τ = 0,9, β = 3, γ = 0,9) y luego grilla τ ∈ {0,7; 0,9}, β ∈ {3; 10}, γ ∈ {0; 0,9}. El score es el **mínimo** entre el normalizado de π y el del máximo de Q, promediado sobre warm-up 0 visible y oculto, para no sacrificar una de las dos políticas.
- **Limitación declarada:** la grilla entrena una semilla por configuración. La comparación γ = 0 frente a γ = 0,9 se repite con 3 semillas en `07_experimentos_gpu.ipynb`, sección 1.
- **Checkpoint:** el de la última época. En IQL las pérdidas de Q y π pueden subir mientras la política mejora, así que no se elige por pérdida.
- **Detalle de implementación:** un solo AdamW para Q, V y π, con recorte de gradiente por norma conjunta. Cada pérdida llega sólo a su red (lo verifica `tests/test_iql.py::test_gradient_isolation`), pero el recorte acopla la escala de los tres gradientes. La guía sugiere un optimizador por red: queda como diferencia declarada.
- **Recompensa:** centrada (r − 3) / 2. Cambia la escala de Q, V y de las ventajas, y por lo tanto el efecto de β.

### 1.3 Checkpoints y usuarios de validación

- **Checkpoints finales:** los de `outputs/dt_gpu_<logs>/final_gd0.0/seed{0,1,2}/` y `outputs/iql_gpu_<logs>/final/seed{0,1,2}/`, que son los que tienen resultados en validación. `09_entrenar_finales.ipynb` queda como receta de reproducción: reentrenar con AMP en GPU puede dar números levemente distintos, del orden del desvío entre semillas.
- **Usuarios de validación:** la búsqueda usa 50 usuarios por grupo (semilla 0) y la evaluación final otros 50 por grupo (semilla 1). Son sorteos independientes entre los 200 de cada grupo, así que comparten alrededor del 25 %.
- **Test:** se evalúa una sola vez, con `07_experimentos_gpu.ipynb` (`RUN_TEST = True`), después de cerrar estas decisiones.

## 2. Verificaciones realizadas

| Fecha | Verificación | Resultado |
|---|---|---|
| 2026-11-30 | Tests de `protocolo/tests` y `tests/` | 42 pasan (39 originales + 3 nuevos) |
| 2026-11-30 | Líneas base en test contra la tabla de `protocolo/PROTOCOLO.md` (logs `random` y `mixto`) | Coinciden, diferencia máxima 0,005 (`02_analisis_local.ipynb`) |
| 2026-11-30 | `evaluate_steps` reproduce el retorno del protocolo oficial | Test `test_steps_sum_to_official_return` |
| 2026-11-30 | `DTGroupTargetPolicy` coincide con `DTPolicy` cuando se le pide el mismo retorno | Test `test_group_target_policy_uses_group_target_and_matches_batch` |
| 2026-11-30 | `07_experimentos_gpu.ipynb` corre de punta a punta en modo `SMOKE`, con checkpoints de pesos aleatorios **sin entrenar** (sólo para validar el flujo) | Sin errores. Los números de esa corrida no significan nada |
| previo | Test de no fuga del DT, alineación de estados de IQL, terminal y aislamiento de gradientes | `tests/test_dt.py`, `tests/test_iql.py` |
| previo | `evaluate_fast` equivale al protocolo oficial | `tests/test_evaluacion.py` |

## 3. Código agregado para el análisis

- `modelos/dt.py`: `DTPolicy.target_for(group)` (el retorno pedido puede depender del grupo, sin cambiar el comportamiento por defecto), `DTGroupTargetPolicy` y `group_return_percentiles`.
- `modelos/evaluacion.py`: `evaluate_steps`, el rating de cada paso de la sesión con las mismas semillas que el protocolo.
- `02_analisis_local.ipynb` (ejecutado en CPU): líneas base contra el protocolo, cobertura de los logs `mixto`, sesgo de selección de `item_mean` y adaptación por paso de las líneas base.
- `07_experimentos_gpu.ipynb` (ejecutado en GPU; resultados en `outputs/experimentos_gpu/`): γ con 3 semillas, return conditioning ampliado y relativo al grupo, adaptación por paso de los modelos, y test final.

## 4. Uso de IA

Se usó un asistente de IA (Claude) para revisar el código contra la consigna, proponer el plan y escribir `02_analisis_local.ipynb`, `07_experimentos_gpu.ipynb` y los cambios de la sección 3. Lo que se verificó está en la sección 2.
