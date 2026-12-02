# Bitácora del TP

Registro de lo realizado para resolver el TP: el recorrido de trabajo, las decisiones de modelado y de selección (tomadas **antes de evaluar en test**), las verificaciones, las diferencias declaradas respecto de la guía y el uso de IA. Dataset: Netflix (752 ítems, 8 grupos).

## 1. Recorrido del trabajo

| Fechas | Etapa | Resultado |
|---|---|---|
| 19/11 | Exploración de datos | `01_eda.ipynb`: semántica de los campos, política de registro, diferencias entre grupos, episodios y retorno pendiente |
| 20/11 – 22/11 | Implementación del DT | `modelos/dt.py`, `modelos/entrenamiento.py`, `tests/test_dt.py` |
| 23/11 | Búsqueda de hiperparámetros del DT en GPU; implementación de IQL; generación de logs `mixto` | `03_dt_gpu.ipynb`, `modelos/iql.py`, `05_IQL_gpu.ipynb`, `tests/test_iql.py` |
| 23/11 | Evaluador batcheado y entrenamiento con precisión mixta (bf16) | `modelos/evaluacion.py`, `tests/test_evaluacion.py` |
| 24/11 | Elección de la variante primaria del DT en validación | Regla de la sección 3.3 |
| 26/11 | Corridas finales (3 semillas) con logs `random` y `mixto`; primera comparación | `03`–`06`, `08_comparacion.ipynb` |
| 27/11 | Recarga de checkpoints y receta de reentrenamiento | `09_entrenar_finales.ipynb` |
| 30/11 | Análisis en CPU, congelamiento de configuraciones, experimentos adicionales en validación | `02_analisis_local.ipynb`, `07_experimentos_gpu.ipynb` |
| 01/12 | Evaluación en test (una sola vez), consolidación y reporte | `07_experimentos_gpu.ipynb`, `08_comparacion.ipynb`, `REPORTE.md` |

## 2. Datos y formulación

- **Lo que mostró la exploración** (`01_eda.ipynb`) y condicionó el resto:
  - la política de registro es uniforme: el rating no cambia con la posición (Spearman −0,003) y la frecuencia de un ítem no se relaciona con su calidad (Pearson −0,04);
  - el rating depende sólo de (grupo, ítem): las medias de train correlacionan 0,997 con μ del generador, sin efectos de orden;
  - los grupos son distintos pero no opuestos (correlaciones entre grupos de 0,33 a 0,81), con ítems de nicho.
- **Particiones:** `split_by_user` (90 % / 10 % de los usuarios de train, estratificado por grupo, semilla 0). Ningún rating de validación llega a entrenamiento. Test sólo se usa al final.
- **Episodios:** tramos consecutivos de 20 pasos (`make_episodes`), 73.827 en train. El retorno pendiente R̂_t se calcula dentro del episodio, para que su escala (26 a 97, mediana 65) coincida con la de una sesión evaluada.
- **MDP:** estado = grupo (o "desconocido"), ítems mostrados con sus ratings y paso t; acción = ítem no mostrado; recompensa = rating revelado; horizonte 20, último paso terminal; se evalúa la suma sin descontar.
- **Evaluación:** protocolo común con sesiones simuladas (no ranking estático ni "siguiente ID"). Los archivos `groups/*.csv` sólo se usaron para analizar, nunca en una política.

## 3. Decision Transformer

### 3.1 Implementación

- Tres tokens por paso, intercalados: R̂_t, s_t, a_t. El estado s_t suma el embedding del grupo (o "desconocido") y el rating del paso anterior.
- Transformer pre-norm con máscara causal. Las logits de a_t se leen de la salida del token s_t, que no ve a_t ni el futuro, y se calculan contra la tabla de embeddings de ítems (pesos compartidos).
- Los ítems ya mostrados se enmascaran en la pérdida y en la política.
- Al recomendar: R̂_t = retorno pedido − ratings ya revelados, incluidos los del warm-up.

### 3.2 Búsqueda de hiperparámetros

- Búsqueda aleatoria de 12 configuraciones por tipo de logs (`d_model`, capas, cabezas, dropout, lr, weight decay, `group_dropout`, batch, épocas).
- Cada configuración se puntuó **con el protocolo** en validación (50 usuarios por grupo, 2 semillas de evaluación, warm-up 0, grupo visible y oculto, mejor retorno pedido dentro del soporte), no con la pérdida. La cross-entropy de validación quedó en ~6,58 frente a log 752 = 6,62 y no ordenaba las configuraciones.

| Logs | Configuración elegida |
|---|---|
| `random` | d_model 128, 4 cabezas, 3 capas, dropout 0,2, lr 9,66e-4, weight decay 0,01, batch 1024, 40 épocas |
| `mixto` | d_model 128, 8 cabezas, 3 capas, dropout 0, lr 4,56e-4, weight decay 0,01, batch 1024, 20 épocas |

### 3.3 Variante primaria y retorno pedido

- **Regla (fijada antes de ver los resultados):** con la configuración elegida se entrenaron dos variantes, `group_dropout` 0,0 y 0,3, con 3 semillas cada una. Para cada variante se toma su mejor retorno pedido dentro del soporte de train ({65, 81, 89, 97}) y gana la de mayor normalizado medio sobre las 4 condiciones (warm-up 0/5 × grupo visible/oculto), en validación (400 usuarios, 3 semillas de entrenamiento × 3 de evaluación).
- **Resultado:** gana `group_dropout = 0,0` con retorno pedido **97** en los dos tipos de logs, también con grupo oculto (normalizado en validación, warm-up 0):

| Logs | Variante | Grupo oculto | Grupo visible |
|---|---|---:|---:|
| `random` | gd = 0,0 | **0,550** | **0,588** |
| `random` | gd = 0,3 | 0,536 | 0,564 |
| `mixto` | gd = 0,0 | **0,558** | **0,632** |
| `mixto` | gd = 0,3 | 0,549 | 0,628 |

- **Retorno 97:** es el máximo de los episodios de train con logs originales (p99 = 89): dentro del soporte, en el borde. El barrido muestra que el DT obtiene casi exactamente el retorno pedido en cada grupo, hasta el techo de ese grupo; 110 y 125 dan lo mismo que 97 (no extrapola, satura). Pedir 97 equivale a pedir lo máximo alcanzable en cada grupo.

## 4. IQL

### 4.1 Implementación

- Tres redes (Q, V, π), cada una con su propio codificador transformer causal sobre los pares (ítem, rating) previos, más grupo y posición. El codificador devuelve T + 1 estados, porque el objetivo de Q en t usa V(s_{t+1}).
- V por regresión de expectil sobre Q̄ de la acción registrada; Q por TD con r + γ V(s'), sin V(s') en el último paso; π por AWR con pesos exp(β(Q̄ − V)) truncados en 100.
- Red objetivo Q̄ con promedio de Polyak (λ = 0,005 por paso). Recompensa centrada (r − 3) / 2.
- Cada pérdida actualiza sólo su red. `group_dropout = 0,3` en todas las corridas, para que el token "desconocido" se entrene.
- Checkpoint de la última época: en IQL las pérdidas de Q y π pueden subir mientras la política mejora.

### 4.2 Selección

- **Etapa 1:** búsqueda aleatoria de arquitectura (8 configuraciones por tipo de logs) con τ = 0,9, β = 3, γ = 0,9 fijos.
- **Etapa 2:** grilla τ ∈ {0,7; 0,9}, β ∈ {3; 10}, γ ∈ {0; 0,9} sobre la mejor arquitectura, una semilla por configuración.
- **Criterio:** el **mínimo** entre el normalizado de π y el del máximo de Q, promediado sobre warm-up 0 visible y oculto, para no elegir una configuración que sacrifique una de las dos políticas.

| Logs | Arquitectura | τ | β | γ |
|---|---|---:|---:|---:|
| `random` | d_model 128, 4 cabezas, 2 capas, dropout 0, lr 5,38e-4, weight decay 0,1, batch 512, 10 épocas | 0,7 | 3 | 0,9 |
| `mixto` | igual | 0,9 | 3 | 0,0 |

### 4.3 Peso de AWR

En la última época el peso medio es 1,21 a 1,22 (`random`) y 0,74 a 0,75 (`mixto`), sin pesos truncados, con dispersión mínima entre semillas. π es behavior cloning con una reponderación suave, lo que es coherente con que rinda casi igual que el máximo de Q.

## 5. Evaluación

- **Protocolo común:** sesiones de 20 recomendaciones sin repetición; métrica principal, retorno normalizado entre azar (0) y oráculo (1); secundarias, hit rate y NDCG@10 del primer paso; condiciones de grupo visible, grupo oculto y warm-up de 5.
- **Validación:** búsqueda con 50 usuarios por grupo (semilla 0); evaluación de las configuraciones finales con otros 50 por grupo (semilla 1). Son sorteos independientes entre los 200 de cada grupo y comparten alrededor del 25 %. El catálogo de cada sesión se restringe a los ítems que el usuario valoró, así que sus números no se comparan con los de test.
- **Test:** una sola vez, desde `07_experimentos_gpu.ipynb` (`RUN_TEST = True`), después de congelar todas las configuraciones; 1.600 usuarios, 3 semillas de entrenamiento × 3 de evaluación, 4 condiciones. En `03`–`06`, `RUN_TEST = False`.
- **Líneas base:** `random`, `popularity`, `item_mean`, `group_mean` y `group_posterior`, ajustadas con los mismos logs que cada modelo. Con `mixto` se agrega el sistema anterior con ε = 0.
- **Incertidumbre:** se reporta por separado el desvío entre las 3 semillas de entrenamiento y el IC 95 % por usuario del protocolo. Una diferencia menor que el desvío entre semillas no se considera mejora.

## 6. Experimentos adicionales (validación, `07_experimentos_gpu.ipynb`)

- **γ = 0 frente a γ = 0,9 en IQL, con 3 semillas por valor:**
  - con logs `random`, γ = 0,9 mejora a π sólo con grupo oculto: +0,029 sin warm-up y +0,014 con warm-up, por encima de la dispersión entre semillas;
  - con grupo visible la diferencia en π es nula o levemente negativa (−0,002 a −0,004);
  - en el máximo de Q, γ = 0,9 no mejora: empeora levemente con grupo visible (−0,005 a −0,007 con `random`) y en todas las condiciones con `mixto` (−0,010 a −0,013);
  - con `mixto`, en π, no hay diferencias que superen la dispersión.
- **Return conditioning:** barrido de retornos pedidos (percentiles 10 a 99 de train, máximo y dos valores de extrapolación), agregado y por grupo, en validación y en test. Variante con retorno pedido relativo a cada grupo (percentil del propio grupo): empeora con `random` y no mejora lo suficiente con `mixto`, así que no se adoptó.
- **Adaptación por paso:** rating medio en cada paso de la sesión para DT, IQL π, IQL máximo de Q y las líneas base, para ver si los modelos usan el feedback para identificar el grupo con grupo oculto.
- **Calidad de los logs:** modelos y líneas base entrenados con logs `random` y `mixto`. `02_analisis_local.ipynb` cuantifica la cobertura de ítems (Gini 0,01 → 0,34, mínimo de 807 apariciones por ítem con `mixto`), la correlación entre apariciones y calidad (−0,02 → 0,83) y el sesgo de selección de `item_mean`.

## 7. Verificaciones

| Verificación | Cómo | Resultado |
|---|---|---|
| Tests del protocolo y de los modelos | `python -m pytest protocolo/tests tests` | 42 pasan |
| No fuga del DT: alterar a_t y el futuro no cambia las logits del paso t | `tests/test_dt.py::test_prediction_at_t_ignores_current_and_future_tokens` | Pasa |
| El DT usa el R̂ y el estado actuales | `test_prediction_uses_current_rtg`, `test_prediction_uses_current_state` | Pasan |
| Estados de IQL: s_t no ve el paso t ni el futuro | `tests/test_iql.py::test_state_does_not_see_current_or_future` | Pasa |
| Último paso terminal y γ = 0 | `test_td_target_terminal_and_gamma_zero` | Pasa |
| Cada pérdida de IQL actualiza sólo su red | `test_gradient_isolation` | Pasa |
| Expectil y red objetivo | `test_expectile_values`, `test_polyak_target` | Pasan |
| El evaluador batcheado equivale al protocolo oficial | `tests/test_evaluacion.py` | Pasa |
| El rating por paso suma el retorno oficial | `test_steps_sum_to_official_return` | Pasa |
| Las líneas base reproducen la tabla de `protocolo/PROTOCOLO.md` (logs `random` y `mixto`) | `02_analisis_local.ipynb` | Diferencia máxima 0,005 |
| `07_experimentos_gpu.ipynb` corre de punta a punta | Modo `SMOKE`, con pesos sin entrenar, antes de la corrida real | Sin errores |

## 8. Diferencias declaradas y limitaciones

- **DT, grupo oculto:** con `group_dropout = 0` el token "desconocido" no se entrena. Con grupo oculto el modelo recibe un embedding que sólo fue inicializado (std 0,02) y achicado por el weight decay. Aun así rindió mejor que gd = 0,3 en validación (sección 3.3), y gd = 0,3 se reporta como comparación.
- **DT, checkpoint:** dentro de cada corrida, `train_dt` conserva la época de menor cross-entropy de validación, mientras que IQL usa la última. La configuración y el retorno pedido se eligieron con el protocolo; la época, por pérdida.
- **Asimetría entre modelos:** el DT final usa `group_dropout = 0` e IQL usa 0,3. Influye en la comparación con grupo oculto.
- **IQL, optimizador:** un solo AdamW para Q, V y π, con recorte de gradiente por norma conjunta. Cada pérdida llega sólo a su red, pero el recorte acopla la escala de los tres gradientes. La guía sugiere un optimizador por red.
- **IQL, recompensa centrada** (r − 3) / 2: cambia la escala de Q, V y las ventajas, y por lo tanto el efecto de β.
- **Búsqueda acotada:** 12 configuraciones del DT y 8 + 8 de IQL por tipo de logs; la grilla de IQL usa una semilla por configuración (la comparación de γ se repitió con 3).
- **Determinismo:** el entrenamiento con precisión mixta en GPU no es exactamente determinístico. Reentrenar puede mover los resultados en el orden del desvío entre semillas.
- **Un solo dataset** (Netflix), sintético y sin efectos de orden.

## 9. Reproducibilidad

- **Entorno:** Python 3.12, `requirements.txt` (torch, numpy, pandas, matplotlib, pytest). Corridas de GPU con torch 2.15.0+cu132 en una NVIDIA A30, precisión mixta bf16.
- **Semillas:** entrenamiento 0, 1 y 2 para cada modelo final; evaluación 0, 1 y 2; partición train/validación con semilla 0.
- **Artefactos por semilla:** `config.json`, `historial.csv` (curvas completas, sin recortes) y checkpoint, en `outputs/dt_gpu_<logs>/final_gd0.0/seed<k>/` y `outputs/iql_gpu_<logs>/final/seed<k>/`.
- **Orden de ejecución:** notebooks `01` a `08`, desde `2026/tp`. `09_entrenar_finales.ipynb` reentrena sólo las configuraciones finales, sin búsqueda.

## 10. Uso de IA

Se usó un asistente de IA (Claude) para:

- revisar el código contra la consigna y proponer el plan de experimentos;
- escribir `02_analisis_local.ipynb`, `07_experimentos_gpu.ipynb` y el código de apoyo para el análisis: `DTPolicy.target_for`, `DTGroupTargetPolicy` y `group_return_percentiles` en `modelos/dt.py`, y `evaluate_steps` en `modelos/evaluacion.py`;
- redactar `REPORTE.md`, porque expresar los resultados con la formalidad y la precisión técnica necesarias resultó complejo;
- revisar la entrega: contrastar las cifras del reporte con los CSV de `outputs/`, corregir afirmaciones, ordenar y numerar los notebooks y limpiar notas de trabajo.

Lo que se verificó está en la sección 7. Las cifras del reporte se contrastaron con los archivos de `outputs/`.
