# Decision Transformer e IQL para recomendaciones offline

DiploDatos 2026 · Aprendizaje por Refuerzos · Dataset: Netflix (752 ítems, 8 grupos).

## Mapa de la entrega

Los notebooks están numerados en orden de ejecución, desde `2026/tp`. La bitácora (decisiones, verificaciones y uso de IA) está en `DECISIONES.md`.

| Notebook | Qué hace | Consigna | Salidas |
|---|---|---|---|
| `01_eda.ipynb` | Exploración de datos: política de registro, grupos y episodios | §1 | — |
| `02_analisis_local.ipynb` | Líneas base contra el protocolo, cobertura de logs `mixto`, sesgo de `item_mean` (CPU) | §3, §5 | `outputs/analisis_local/` |
| `03_dt_gpu.ipynb` | DT con logs originales: búsqueda, selección en validación, 3 semillas | §2.1, §2.3 | `outputs/dt_gpu_random/` |
| `04_dt_gpu_mixto.ipynb` | Igual que 03, con logs `mixto` | §2.1, §5 | `outputs/dt_gpu_mixto/` |
| `05_IQL_gpu.ipynb` | IQL con logs originales: arquitectura, grilla τ, β, γ, 3 semillas | §2.2, §2.3 | `outputs/iql_gpu_random/` |
| `06_IQL_gpu_mixto.ipynb` | Igual que 05, con logs `mixto` | §2.2, §5 | `outputs/iql_gpu_mixto/` |
| `07_experimentos_gpu.ipynb` | γ = 0 frente a γ = 0,9 con 3 semillas, return conditioning, adaptación por paso y test final | §2.2, §3, §4 | `outputs/experimentos_gpu/` |
| `08_comparacion.ipynb` | Tablas y figuras de este reporte | §3, §4, §5 | `outputs/comparacion/` |
| `09_entrenar_finales.ipynb` | Receta para reentrenar las configuraciones finales (opcional) | §2.3 | — |

Los notebooks 03–04 y 05–06 tienen el mismo código; sólo cambia `LOGS = "random"` por `LOGS = "mixto"`.

## Resumen

Comparamos dos algoritmos RL offline, un Decision Transformer (DT) e Implicit Q-Learning (IQL) para recomendar 20 ítems por sesión a partir de logs dados, sin interactuar con usuarios. Con logs uniformes, IQL personaliza cuando el grupo del usuario es visible (0,715 a 0,719 de retorno normalizado en test, contra 0,689 del mejor ranking global) y el DT no (0,681). Con grupo oculto ningún modelo alcanza al ranking global. Con logs de un sistema de recomendación previo, el DT es el que más mejora (+0,046) y pasa a ser competitivo. El DT obtiene casi exactamente el retorno que se le pide, hasta el techo de cada grupo. Ningún modelo supera a las líneas base por grupo, que son casi la política óptima para este generador.

## 1. Problema, datos y MDP

El objetivo es aprender una política de recomendación sólo con logs (RL offline). El **DT** predice la acción condicionada al retorno deseado. **IQL** estima V y Q sin evaluar acciones fuera de los datos y extrae la política por regresión ponderada por ventaja.

**Datos.** Son sintéticos: cada usuario pertenece a uno de 8 grupos y su rating se sortea alrededor de μ[grupo, ítem]. Train tiene 16.000 usuarios (25 a 200 ítems cada uno). Test 1.600 usuarios nuevos con rating para todo el catálogo. La partición train/validación es por usuario (90/10, estratificada por grupo). La exploración mostró tres hechos que condicionan todo lo demás:

1. La política de registro es uniforme: el rating no cambia con la posición (Spearman −0,003) y la frecuencia de un ítem no se relaciona con su calidad (Pearson −0,04). Una trayectoria buena es suerte, no estrategia.
2. El rating depende sólo de (grupo, ítem): las medias de train correlacionan 0,997 con μ y no hay efectos de orden ni saturación. Conocer el grupo es conocer casi todo.
3. Los grupos poseen una amplia diferencia: rating medio de 2,12 (en grupo 7) a 4,16 (en grupo 4), con ítems de nicho.

**MDP.** El estado s_t es el grupo, en caso de conocerse, sino es "desconocido", los ítems mostrados con sus ratings y el paso t. La acción es un ítem no mostrado. La recompensa es su rating, revelado después de mostrarlo. El horizonte es de 20 pasos y el último es terminal. Se evalúa la suma sin descontar. Las trayectorias de train se cortan en episodios de 20 pasos (73.827) y el retorno pendiente R̂_t se calcula dentro del episodio, para que su escala (26 a 97, mediana 65) coincida con la de una sesión evaluada.

## 2. Protocolo

Se usa el protocolo común: 20 recomendaciones sin repetición por usuario; la política puntúa los ítems, el protocolo enmascara los ya mostrados y elige el máximo.

- **Métrica principal:** retorno normalizado, (retorno − azar)/(oráculo − azar); 0 es azar y 1 el óptimo. Secundarias: hit rate (rating ≥ 4) y NDCG@10.
- **Condiciones:** grupo visible, grupo oculto (cold-start) y warm-up de 5 ítems al azar (w5; las métricas cuentan los 15 pasos de la política).
- **Incertidumbre:** el IC 95 % por usuario mide la variabilidad de evaluación; el desvío entre 3 semillas de entrenamiento, la del entrenamiento. Una diferencia menor que ese desvío no cuenta como mejora.
- **Selección:** todo hiperparámetro, retorno pedido, τ, β y γ se eligió en validación (400 usuarios, catálogo restringido a sus ~112 ítems valorados). Test (catálogo completo, 3 semillas de entrenamiento × 3 de evaluación) se corrió una sola vez. Los números de validación y test no se comparan entre sí.
- **Líneas base:** `random`; `popularity` (más mostrados); `item_mean` (mejor ranking global); `group_mean` (media del grupo visible); `group_posterior` (infiere el grupo con los ratings, bayesiano). Las dos últimas son casi la política óptima de este generador y funcionan como techo práctico. Reproducen la tabla del protocolo en test con diferencia máxima de 0,005.

## 3. Modelos

**DT.** Tres tokens por paso (R̂_t, s_t, a_t) intercalados; s_t suma el embedding del grupo y el rating previo. Tres capas transformer pre-norm con máscara causal. Las logits de a_t salen **de la salida del token s_t** (que ve R̂_≤t, s_≤t, a_<t, pero no a_t), multiplicada por la tabla de embeddings de ítems. Un test (`check_no_leak`) verifica que alterar a_t y todo lo posterior no cambia las logits del paso t. Los ítems ya mostrados se enmascaran en la pérdida y en la política. Al evaluar, R̂_t = objetivo − ratings revelados (incluido el warm-up). Se eligió entre 12 configuraciones **con el protocolo**, no con la pérdida: la cross-entropy de validación (6,58 contra log 752 = 6,62) no ordenaba las configuraciones. Final: d_model 128, 4 cabezas, 3 capas, dropout 0,2, retorno pedido 97 (máximo de train). Dentro de cada corrida, `train_dt` conserva la época de menor cross-entropy de validación, mientras que IQL usa la última época: la configuración se eligió con el protocolo, pero la época del checkpoint del DT se eligió por pérdida. Es una diferencia de criterio declarada.

**Grupo oculto.** Se comparó entrenar sin dropout de grupo (gd = 0) contra ocultarlo en el 30 % de los episodios (gd = 0,3). La regla fijada de antemano (mejor promedio sobre las 4 condiciones) eligió **gd = 0**, que gana también con grupo oculto (0,550 contra 0,536 en validación). Con gd = 0 el token "desconocido" no se entrena y queda cerca de cero, lo que deja al modelo en un promedio entre grupos; gd = 0,3 quita señal al 30 % de los ejemplos y empeora también con grupo visible (0,564 contra 0,588).

**IQL.** Con u = Q̄(s, a) − V(s):

- V por regresión de expectil: L_V = E[|τ − 1(u < 0)| u²].
- Q por TD: L_Q = E[(r + γ(1 − terminal) V(s') − Q)²].
- π por AWR: L_π = E[min(e^{βu}, 100) · (−log π(a|s))].
- Red objetivo Polyak (0,995).

Cada pérdida actualiza sólo su red, lo que se verifica con un test. Cada red tiene su codificador transformer causal sobre (ítem, rating) previos, más grupo y posición. La recompensa se centra en (r − 3)/2. Selección: 8 arquitecturas y grilla τ ∈ {0,7; 0,9}, β ∈ {3; 10}, γ ∈ {0; 0,9}, con criterio min(normalizado de π, normalizado de máx Q). Resultado: `random` τ = 0,7, β = 3, γ = 0,9; `mixto` τ = 0,9, β = 3, γ = 0.

**Peso de AWR.** Peso medio exp(βu) y fracción truncada en la última época (10), por semilla (`outputs/iql_gpu_<logs>/final/seed{0,1,2}/historial.csv`):

| Logs | τ, β, γ | Peso medio (época 10) | Truncado (época 10) | Peso medio (época 1) |
|---|---|---:|---:|---:|
| `mixto` (3 semillas) | 0,9; 3; 0 | 0,744 a 0,745 | 0 % | 0,95 a 1,22 |
| `random` (3 semillas) | 0,7; 3; 0,9 | 1,214 a 1,217 | 0 % | 2,14 a 2,28 |

No se trunca ningún peso y la dispersión entre semillas es mínima. Con τ = 0,9, V se ubica cerca del techo de Q entre las acciones registradas, así que la mayoría de las ventajas son negativas y el peso medio queda debajo de 1. Con τ = 0,7, V queda más abajo y el peso medio supera a 1. En los dos casos los pesos están cerca de 1 frente a β = 3: π es behavior cloning con una reponderación suave. Eso es coherente con que π rinda casi igual que el máximo de Q y con que también imite la distribución de los logs.

**γ = 0 frente a γ > 0** (validación, 3 semillas). Con logs `random`, γ = 0,9 mejora a π **sólo con grupo oculto**: +0,029 sin warm-up y +0,014 con warm-up, entre 7 y 10 veces el desvío entre semillas. Con grupo visible la diferencia es nula. Con `mixto`, o en el máximo de Q, no hay efecto. La explicación es que, con γ = 0, Q predice el rating inmediato (bandit contextual). Como el rating no depende de la historia, el único valor futuro de mostrar un ítem es **informativo**: revela algo del grupo. Ese valor sólo existe si el grupo es desconocido.

**π frente al máximo de Q.** Rinden casi igual porque no hay acciones fuera del soporte. Con logs uniformes cada ítem aparece unas 2.000 veces. Con `mixto` la cobertura se concentra (Gini 0,01 → 0,34), pero el ítem menos visto aparece 807 veces.

## 4. Resultados en test

**Tabla 1.** Normalizado en test, logs `random`. ± indica el desvío entre semillas; el IC 95 % por usuario es ±0,004 a ±0,005.

| Política | w0 oculto | w0 visible | w5 oculto | w5 visible |
|---|---:|---:|---:|---:|
| `random` | 0,003 | −0,002 | 0,000 | −0,001 |
| `popularity` | −0,058 | −0,058 | −0,117 | −0,117 |
| `item_mean` | 0,689 | 0,689 | 0,705 | 0,705 |
| `group_mean` | 0,689 | **0,742** | 0,705 | **0,749** |
| `group_posterior` | **0,707** | **0,742** | **0,729** | **0,749** |
| DT | 0,666 ± 0,012 | 0,681 ± 0,011 | 0,685 ± 0,008 | 0,699 ± 0,008 |
| IQL π | 0,634 ± 0,007 | 0,715 ± 0,002 | 0,689 ± 0,003 | 0,725 ± 0,003 |
| IQL máx Q | 0,639 ± 0,005 | 0,719 ± 0,003 | 0,691 ± 0,003 | 0,729 ± 0,001 |

- **Con grupo visible, sólo IQL personaliza.** Supera a `item_mean` por unas 10 veces el desvío entre semillas y queda a 0,02 a 0,03 de `group_mean`. El DT queda por debajo de `item_mean`. Hit rate (w0 visible): `group_mean` 0,918, IQL 0,907, `item_mean` 0,894, DT 0,889.
- **Con grupo oculto ningún modelo alcanza a `item_mean`.** El DT (0,666) se defiende mejor que IQL (0,634 a 0,639). El primer ranking sin información es peor que el global: el hit rate de π es 0,845 contra 0,894.
- **El warm-up achica la brecha** con grupo oculto (0,685 a 0,691 contra 0,705): con algo de historial los modelos sí usan la información.
- **Ninguno infiere el grupo durante la sesión.** En validación, con grupo oculto, `group_posterior` le saca a `item_mean` 0,04 de rating medio en los pasos 0–9 y 0,10 en los pasos 10–19. DT e IQL arrancan 0,05 por debajo y en la segunda mitad apenas lo alcanzan (π +0,026, coherente con el efecto de γ).
- El orden coincide con validación, salvo el DT visible, que en validación quedaba apenas sobre `item_mean`.

No superar a `group_mean` y a `group_posterior` es lo esperable. Esas líneas base calculan la política codiciosa óptima con 1,6 M interacciones y, en el caso del posterior, con el modelo gaussiano correcto. Los modelos tienen que aprenderla desde episodios ruidosos, con objetivos (imitar, imitar ponderado) que no son exactamente "elegir el máximo de μ".

## 5. Return conditioning

Con el DT primario y todo lo demás fijo, se varía el retorno pedido (percentiles 10 a 99 de los episodios de train, el máximo y dos valores de extrapolación) y se mide el obtenido (w0, 3 semillas).

**Tabla 2.** Retorno pedido frente a obtenido en test, logs `random`.

| Pedido | 46 | 57 | 65 | 73 | 81 | 89 | **97** | 110 | 125 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Obtenido (visible) | 47,9 | 57,4 | 65,0 | 72,9 | 80,1 | 85,9 | **88,2** | 88,3 | 88,3 |
| Normalizado (visible) | −0,606 | −0,340 | −0,108 | 0,140 | 0,378 | 0,585 | **0,681** | 0,688 | 0,687 |
| Normalizado (oculto) | −0,564 | −0,322 | −0,094 | 0,156 | 0,391 | 0,582 | **0,666** | 0,672 | 0,676 |

**Tabla 3.** Retorno obtenido por grupo en test (logs `random`, grupo visible).

| Pedido | g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 46 | 47,3 | 46,1 | 46,1 | 46,1 | **59,2** | 46,2 | 45,9 | 46,2 |
| 65 | 64,8 | 65,0 | 65,0 | 65,1 | 65,4 | 65,0 | 64,8 | 65,3 |
| 81 | 80,6 | 80,9 | 81,0 | 80,4 | 80,7 | 80,9 | 80,9 | **75,1** |
| 97 | 93,5 | 91,2 | 86,6 | 84,4 | 94,7 | 89,0 | 90,8 | 75,4 |
| 125 | 94,2 | 91,4 | 86,2 | 84,6 | 95,3 | 88,8 | 90,6 | 75,3 |

- **El DT obtiene casi exactamente lo que pide, en cada grupo, hasta el techo del grupo.** Pedir 65 da 64,8 a 65,4 en los 8 grupos. El techo es de ~75 en el grupo 7, ~84 en el 3 y ~95 en el 4. También hay un piso: el grupo 4 no baja de ~59. La curva agregada, que "se aplana" desde el p75, es el promedio de 8 diagonales cortadas a distinta altura.
- **Pedir poco da recomendaciones peores que el azar** (normalizado −0,61): el modelo aprendió qué ítems aparecen en las sesiones malas. El control funciona en las dos direcciones.
- **No extrapola:** 110 y 125 dan lo mismo que 97. Lo óptimo es pedir el retorno más alto visto; con `mixto`, 95, 97 y 99 empatan (0,722 a 0,727 visible).
- **Retorno relativo al grupo.** Pedirle a cada grupo un percentil de sus propios episodios empeora mucho con `random` (p99 del grupo: 0,405 contra 0,588 en validación). Con logs uniformes, ese percentil refleja sesiones al azar y está por debajo de lo alcanzable, y el DT lo cumple. Como pedir por encima del techo no cuesta nada, conviene pedir alto para todos. Con `mixto` el p99 del grupo mejora apenas (0,643 contra 0,632) y no se adoptó.

## 6. Calidad de los logs

Los logs `mixto` vienen de un sistema anterior que conoce el grupo, muestrea con softmax(media del grupo / 0,25) y explora con ε ∈ {0; 0,25; 0,5; 1} por sesión. El retorno medio por episodio sube de 64,3 a 74,6. Modelos y líneas base se reentrenaron con estos logs.

**Tabla 4.** Normalizado en test, logs `mixto`, y Δ = `mixto` − `random`.

| Política | w0 oculto | w0 visible | w5 oculto | w5 visible | Δ w0 oculto | Δ w0 visible |
|---|---:|---:|---:|---:|---:|---:|
| `popularity` | 0,688 | 0,688 | 0,704 | 0,704 | +0,746 | +0,746 |
| `item_mean` | 0,672 | 0,672 | 0,695 | 0,695 | −0,017 | −0,017 |
| `group_mean` | 0,672 | **0,741** | 0,695 | **0,750** | −0,017 | −0,001 |
| `group_posterior` | **0,705** | **0,741** | **0,727** | **0,750** | −0,002 | −0,001 |
| Sistema anterior (ε = 0) | 0,543 | 0,593 | 0,545 | 0,595 | | |
| DT | 0,685 | 0,727 | 0,699 | 0,740 | +0,019 | **+0,046** |
| IQL π | 0,665 | 0,734 | 0,698 | 0,744 | **+0,031** | +0,019 |
| IQL máx Q | 0,671 | 0,736 | 0,697 | 0,745 | +0,032 | +0,017 |

El desvío entre semillas de los modelos es ≤ 0,004 y el IC 95 % por usuario, ±0,004 a ±0,006.

- **`popularity` hereda el conocimiento del sistema anterior.** La correlación entre apariciones y calidad pasa de −0,02 a 0,83.
- **`item_mean` empeora por sesgo de selección.** Cada ítem se mostró sobre todo a los grupos que lo valoran, así que su media observada sobrestima la poblacional (+0,14, más en ítems de nicho). Condicionar por grupo elimina ese sesgo: `group_mean` y `group_posterior` no cambian.
- **Los dos modelos superan al sistema que generó sus datos** (0,727 a 0,736 contra 0,593 visible): aprenden qué ítems funcionan sin heredar la temperatura ni la exploración.
- **El DT tiene muy buena performance.** Con logs uniformes las sesiones buenas son suerte; con `mixto`, las de ε = 0 son una estrategia, y pedir un retorno alto selecciona justo esas. Con grupo oculto pasa a ser el mejor modelo (0,685): supera a `item_mean` (0,672) y empata con `popularity` (0,688, diferencia dentro del IC), aunque sigue debajo de `group_posterior`.
- **IQL gana menos con grupo visible** porque ya estimaba el valor de todos los ítems con logs uniformes. Gana más con grupo oculto, consistente con que π también imita la distribución de los logs, que ahora favorece ítems buenos.

## 7. Comparación razonada DT frente a IQL

| | DT | IQL |
|---|---|---|
| Qué aprende | P(acción \| retorno pedido, historia) | V, Q y una π que favorece acciones mejores que el promedio |
| Mejora sobre los logs | Sólo si hay trayectorias mejores que seleccionar por retorno | Sí, estado por estado, combinando trozos de trayectorias |
| Logs uniformes | Debajo de `item_mean` con grupo visible; mejor que IQL con grupo oculto | Personaliza con grupo visible; peor con grupo oculto |
| Logs informados | Gran mejora (+0,046 visible) | Mejora menor (+0,019 visible, +0,031 oculto) |
| Riesgo | Pedir un retorno fuera del soporte (acá no extrapola, se satura) | Extrapolación del máximo de Q (acá no aparece: cobertura completa) |

La diferencia de fondo es "imitar las sesiones que salieron bien" frente a "elegir en cada estado la acción mejor que el promedio". Con registro uniforme, una trayectoria de retorno alto contiene sobre todo información sobre **qué ítems son buenos para el grupo**, no sobre una secuencia. IQL la extrae directamente con Q; el DT, de forma indirecta y ruidosa. Cuando los logs vienen de una política informada, la sesión buena sí codifica una estrategia, y el DT alcanza a IQL. Ninguno aprende lo que hace `group_posterior`: usar unos pocos ratings sobre ítems discriminantes para identificar el grupo. Ese patrón está diluido en logs aleatorios, y ninguna de las pérdidas lo premia explícitamente.

## 8. Límites

- **Datos sintéticos sin efectos de orden.** El valor de la secuencia es sólo informativo. Con saturación o abandono, γ > 0 y el modelado secuencial tendrían más para aprender.
- **Validación con catálogo restringido.** Sirve para comparar configuraciones, no para estimar el rendimiento de test.
- **Búsqueda acotada.** Se probaron 12 configuraciones del DT y 8 + 8 de IQL; la grilla de IQL usa una semilla por configuración.
- **Un solo dataset** (Netflix). El entrenamiento con AMP en GPU no es exactamente determinístico: reentrenar puede mover los resultados en el orden del desvío entre semillas.
## Referencias

- Chen, L. et al. (2021). *Decision Transformer: Reinforcement Learning via Sequence Modeling.* NeurIPS.
- Kostrikov, I., Nair, A. y Levine, S. (2022). *Offline Reinforcement Learning with Implicit Q-Learning.* ICLR.
- Peng, X. B. et al. (2019). *Advantage-Weighted Regression.* arXiv:1910.00177.
