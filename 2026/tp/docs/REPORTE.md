# Decision Transformer e IQL para recomendaciones: reporte

DiploDatos 2026 · Aprendizaje por Refuerzos · Dataset: Netflix (752 ítems, 8 grupos)

> **Estado del borrador.** Todos los números son de **validación** (400 usuarios, 50 por grupo; 3 semillas de entrenamiento × 3 de evaluación), salvo las líneas base de test de la sección 3.4. Los lugares marcados con **[TEST]** se completan después de correr `experimentos_gpu.ipynb` con `RUN_TEST=True`, y los marcados con **[GPU]**, con las secciones 1 a 3 de ese notebook. Los números de validación no se comparan con los de test, porque el catálogo de validación está restringido a los ítems de cada usuario.

## 1. Problema y datos

El objetivo es recomendar ítems en sesiones de 20 pasos y aprender la política sólo a partir de logs: aprendizaje por refuerzo offline. Se comparan dos enfoques. El **Decision Transformer** (DT; Chen et al., 2021) trata el problema como predicción de secuencias condicionada por el retorno. **Implicit Q-Learning** (IQL; Kostrikov et al., 2022) estima funciones de valor sin evaluar acciones fuera de los datos.

**Los datos son sintéticos.** Cada usuario pertenece a uno de 8 grupos, y su rating de un ítem se sortea alrededor de una media μ[grupo, ítem]. Train tiene 16.000 usuarios con entre 25 y 200 ítems valorados, en el orden registrado. Test tiene 1.600 usuarios nuevos con un rating para cada ítem del catálogo, guardados en el orden de los IDs (no es un orden de consumo). La partición train/validación es **por usuario** (90/10, estratificada por grupo): ninguna valoración de un usuario de validación llega a entrenamiento.

La exploración (`eda.ipynb`) establece tres hechos que condicionan todo el trabajo:

1. **La política de registro es uniforme.** El rating medio no cambia con la posición en la trayectoria (Spearman −0,003), y la frecuencia de un ítem no se correlaciona con su calidad (Pearson −0,04). Una trayectoria de retorno alto no refleja una estrategia, sino que mostró por azar ítems buenos para ese usuario.
2. **El rating sólo depende del grupo y del ítem.** Las medias por grupo e ítem de train correlacionan 0,997 con μ, y no hay efectos de orden, saturación ni novedad. **Conocer el grupo es conocer casi todo lo que se puede saber del usuario.**
3. **Los grupos difieren mucho.** El rating medio va de 2,12 (grupo 7) a 4,16 (grupo 4), y la correlación entre las medias por ítem de dos grupos va de 0,33 a 0,81. Hay ítems "de nicho": por ejemplo, el ítem 573 tiene media 4,5 en el grupo 4 y menos de 2,5 en todos los demás.

## 2. Formulación como MDP

| Elemento | Definición |
|---|---|
| Estado s_t | Lo observado hasta t: el grupo (o "desconocido" si está oculto), los ítems mostrados con sus ratings revelados y el paso t |
| Acción a_t | Un ítem del catálogo que todavía no se mostró en la sesión |
| Recompensa r_t | El rating que el usuario da a a_t, revelado recién después de mostrarlo |
| Transición | Se agrega (a_t, r_t) al historial; el rating no depende de la historia |
| Horizonte | 20 pasos; el último es terminal |
| Descuento | Se evalúa la suma sin descontar; IQL se entrena con γ ∈ {0; 0,9} |

**Episodios y retorno pendiente.** Cada trayectoria de train se corta en tramos consecutivos de 20 pasos (`make_episodes`; 73.827 episodios). El retorno pendiente R̂_t = r_t + … + r_19 se calcula **dentro del episodio**. Así su escala (26 a 97 en train, mediana 65) coincide con la de una sesión evaluada. Si se calculara sobre toda la trayectoria de un usuario (hasta 200 ítems), el DT vería en entrenamiento valores de R̂ que nunca se le piden al evaluar.

**Qué información de estado usa cada modelo.**

- **DT:** por paso, tres tokens: R̂_t, s_t y a_t. El token s_t suma el embedding del grupo (o "desconocido") y el rating del paso anterior. El ítem anterior no va en s_t porque ya está en la secuencia como token a_{t−1}. La atención causal le da acceso a toda la historia (R̂_≤t, s_≤t, a_<t).
- **IQL:** un codificador transformer causal sobre los pares (ítem, rating) previos, más el embedding del grupo y la posición t. Devuelve T + 1 estados, h_0 … h_20, porque el objetivo TD del paso t usa V(s_{t+1}). V, Q y π tienen cada uno su propio codificador.

Ninguno de los dos estados incluye r_t: ese rating se revela recién después de mostrar a_t.

## 3. Protocolo de evaluación

Se usa el protocolo común (`protocolo/`). Una sesión simula 20 recomendaciones sin repetición sobre un usuario de evaluación, y cada rating se revela sólo cuando se muestra el ítem. La política devuelve un puntaje por ítem, y el protocolo enmascara los ya mostrados y elige el máximo.

- **Métrica principal:** el retorno normalizado, (retorno − azar) / (oráculo − azar), donde el azar es 20 veces el rating medio del usuario y el oráculo es la suma de sus 20 mejores ratings. 0 es el azar y 1 el óptimo. **Secundarias:** hit rate (fracción con rating ≥ 4) y NDCG@10 del primer paso (ranking estático).
- **Condiciones:** grupo visible; grupo oculto (cold-start estricto); y warm-up de 5 ítems al azar con sus ratings revelados, que no es cold-start. Con warm-up, las métricas cuentan los 15 pasos que decide la política.
- **Incertidumbre:** se separan dos fuentes. El **IC 95 % por usuario** (`summarize` promedia primero las semillas de cada usuario) mide la variabilidad de la evaluación. El **desvío entre 3 semillas de entrenamiento** mide la del entrenamiento. Una diferencia menor que ese desvío no se cuenta como mejora.
- **Selección:** toda elección de hiperparámetros, retorno pedido, τ, β y γ se hizo en validación. Test se usa una sola vez (ver `DECISIONES.md`).

### 3.1 Líneas base

| Línea base | Qué hace | Para qué sirve |
|---|---|---|
| `random` | Elige al azar | Es el 0 de la métrica |
| `popularity` | Ordena por apariciones en los logs | Pregunta si alcanza con mostrar lo más mostrado |
| `item_mean` | Ordena por rating medio en train | El mejor ranking igual para todos; si un modelo no la supera, no personaliza |
| `group_mean` | Rating medio del grupo, si es visible | Personalización por segmento |
| `group_posterior` | Infiere el grupo con los ratings observados (bayesiano) | Adaptación explícita durante la sesión |

`group_mean` y `group_posterior` son prácticamente la política óptima para este generador: recomiendan el ítem de mayor media esperada para el grupo conocido o inferido. Funcionan como techo práctico de lo que se puede aprender de los logs.

**Verificación.** Las líneas base reproducen en test la tabla del protocolo, con diferencia máxima de 0,005 (`analisis_local.ipynb`): `item_mean` 0,689; `group_mean` 0,742 visible; `group_posterior` 0,707 oculto; `popularity` −0,058.

## 4. Decision Transformer

**Arquitectura.** Los tokens de cada paso se intercalan como R̂_0, s_0, a_0, R̂_1, … R̂ se escala dividiéndolo por 100 y se proyecta con una capa lineal. Los ítems tienen una tabla de embeddings. A cada token se le suman un embedding del paso t (compartido por los tres tokens del paso) y uno del tipo de token. Le siguen 3 capas transformer pre-norm con máscara causal (3T × 3T). Las logits salen de **la salida del token s_t**, multiplicada por la tabla de embeddings de ítems (pesos compartidos).

**Alineación y no fuga.** a_t se predice desde s_t, que por la máscara causal ve R̂_≤t, s_≤t y a_<t, pero no a_t. Si se predijera desde el token a_t, el modelo vería la respuesta. El test `check_no_leak` lo verifica: altera a_t, todos los ítems posteriores, R̂_{>t} y los estados posteriores, y comprueba que las logits del paso t no cambian. En la pérdida y en la política, los ítems ya mostrados en el episodio se enmascaran con −∞ (`seen_before_mask`), porque nunca pueden ser el target.

**Política.** Se fija un retorno objetivo, y en cada paso R̂_t = objetivo − suma de los ratings revelados, incluidos los del warm-up. En la posición de a_t se pone un relleno que s_t no ve.

**Entrenamiento y selección.** AdamW con OneCycle y recorte de gradiente; checkpoint con la menor cross-entropy en validación. Se hizo una búsqueda aleatoria de 12 configuraciones, evaluadas **con el protocolo** y no con la pérdida. La cross-entropy de validación queda en 6,58, apenas debajo de log(752) = 6,62, y no ordena las configuraciones como el normalizado (`dt_gpu.ipynb`, figura de HPO). Configuración final: d_model 128, 4 cabezas, 3 capas, dropout 0,2, lr 9,7e-4, 40 épocas, batch 1.024.

**Grupo oculto y `group_dropout`.** Se compararon dos variantes: sin dropout de grupo (gd = 0) y reemplazando el grupo por "desconocido" en el 30 % de los episodios (gd = 0,3). La regla fijada de antemano elige la de mejor normalizado medio sobre las 4 condiciones, y ganó **gd = 0**. Con gd = 0, el token "desconocido" no se entrena: con grupo oculto el modelo recibe un embedding cercano a cero, sólo inicializado y achicado por el weight decay. Aun así, gd = 0 rinde mejor que gd = 0,3 también con grupo oculto (0,550 frente a 0,536). Una interpretación es que un embedding casi nulo deja al modelo en un "promedio" entre grupos, parecido a `item_mean`, mientras que gd = 0,3 le quita la señal de grupo al 30 % de los ejemplos y empeora el aprendizaje en general: también rinde peor con grupo visible (0,564 frente a 0,588). Se reporta gd = 0,3 como comparación.

| DT, logs `random` (val) | w0 oculto | w0 visible | w5 oculto | w5 visible |
|---|---:|---:|---:|---:|
| gd = 0 (primario), R̂ = 97 | 0,550 ± 0,005 | 0,588 ± 0,007 | 0,569 ± 0,000 | 0,597 ± 0,007 |
| gd = 0,3, R̂ = 97 | 0,536 ± 0,005 | 0,564 ± 0,007 | 0,555 ± 0,001 | 0,577 ± 0,010 |

(± = desvío entre semillas de entrenamiento)

## 5. IQL

**Componentes.** Con a la acción registrada, Q̄ la red objetivo y u = Q̄(s, a) − V(s):

- **V(s)** por regresión de expectil: L_V = E[|τ − 1(u < 0)| u²]. Con τ > 0,5, V se corre hacia los valores altos de Q **entre las acciones registradas**.
- **Q(s, a)** por diferencias temporales: L_Q = E[(r + γ (1 − terminal) V(s') − Q(s, a))²]. El último paso del episodio es terminal y su objetivo es sólo r. V(s') entra sin gradiente.
- **π(a | s)** por regresión ponderada por ventaja (AWR): L_π = E[min(exp(β u), 100) · (−log π(a | s))], con los ítems ya mostrados enmascarados y los pesos calculados sin gradiente.
- **Red objetivo:** Q̄ ← 0,995 Q̄ + 0,005 Q después de cada paso. Evita que V y Q se persigan mutuamente.

Cada pérdida actualiza sólo su red (`test_gradient_isolation`). Se usa un solo AdamW y el recorte de gradiente es por norma conjunta, lo que acopla la escala de los tres gradientes aunque no los mezcle. La guía sugiere un optimizador por red: queda como diferencia declarada.

**Recompensa.** Se usa centrada, (r − 3) / 2. No cambia qué acción es mejor, pero sí la escala de Q, V y las ventajas, y por lo tanto el efecto de β. **[GPU]** Completar con el peso medio de AWR y la fracción de pesos truncados de la última época (`outputs/iql_gpu_<logs>/final/seed<k>/historial.csv`, columnas `w_medio` y `w_truncado`). Si el peso medio queda cerca de 1, π está cerca de behavior cloning; si muchos pesos se truncan, β es grande para la escala de las ventajas.

**Selección.** Búsqueda de arquitectura (8 configuraciones) y luego una grilla τ ∈ {0,7; 0,9}, β ∈ {3; 10}, γ ∈ {0; 0,9}. El criterio fue el **mínimo** entre el normalizado de π y el del máximo de Q, para no elegir una configuración que sacrifique una de las dos políticas. Resultado: logs `random`, τ = 0,7, β = 3, γ = 0,9; logs `mixto`, τ = 0,9, β = 3, γ = 0. Las pérdidas de π y Q no se usaron para elegir: la pérdida de π de validación va de 4,3 a 56,6 entre configuraciones sin relación con el normalizado (con β = 10 la pérdida ponderada se infla).

### 5.1 γ = 0 frente a γ > 0

En la grilla (una semilla por configuración, promediando τ y β):

| Logs `random` | π | máximo de Q |
|---|---:|---:|
| γ = 0 | 0,588 | 0,609 |
| γ = 0,9 | 0,596 | 0,597 |

Las diferencias son de alrededor de 0,01, del mismo orden que el IC por usuario (±0,012), y con `mixto` el ganador fue γ = 0. **[GPU]** La comparación con 3 semillas por γ está en `experimentos_gpu.ipynb`, sección 1.

**Interpretación esperada.** Con γ = 0, Q(s, a) predice el rating inmediato y el problema es un bandit contextual. Como el rating no depende de la historia, el único valor futuro de una recomendación es **informativo**: revela algo del grupo y permite elegir mejor después. Ese valor existe sobre todo con grupo oculto. Si γ > 0 aporta, tendría que notarse con grupo oculto y no con grupo visible. Si no aporta, es coherente con un estado que ya resume bien al usuario, o con un codificador que no aprende a explotar esa información (sección 7.3).

### 5.2 π frente al máximo de Q

| IQL, logs `random` (val) | w0 oculto | w0 visible | w5 oculto | w5 visible |
|---|---:|---:|---:|---:|
| π (AWR) | 0,564 ± 0,002 | 0,643 ± 0,005 | 0,587 ± 0,001 | 0,651 ± 0,004 |
| máximo de Q | 0,554 ± 0,002 | 0,647 ± 0,002 | 0,584 ± 0,005 | 0,655 ± 0,004 |

Recomendar con el máximo de Q es justo lo que IQL evita al entrenar: un máximo sobre todo el catálogo puede elegir ítems poco vistos con Q sobreestimada (error de extrapolación). Acá las dos políticas rinden casi igual porque **no hay acciones fuera del soporte**. Con logs uniformes cada ítem aparece unas 2.000 veces. Con `mixto` el log se concentra (Gini 0,01 → 0,34), pero el ítem menos mostrado sigue apareciendo 807 veces (`analisis_local.ipynb`). La única señal de diferencia es con `mixto` y grupo oculto: el NDCG@10 de Q (0,818) cae frente al de π (0,845). Hay un detalle más: π se entrena por clasificación de la acción registrada, así que también aprende la distribución de los logs. Con logs uniformes eso no le aporta nada y es la razón de que no supere al máximo de Q.

## 6. Resultados

### 6.1 Logs originales (`random`)

| Política (val, normalizado) | w0 oculto | w0 visible | w5 oculto | w5 visible |
|---|---:|---:|---:|---:|
| `random` | 0,009 | 0,005 | −0,006 | −0,005 |
| `popularity` | −0,028 | −0,028 | −0,020 | −0,020 |
| `item_mean` | 0,565 | 0,565 | 0,580 | 0,580 |
| `group_mean` | 0,565 | 0,656 | 0,580 | 0,666 |
| `group_posterior` | **0,617** | **0,656** | **0,640** | **0,666** |
| DT (gd = 0, R̂ = 97) | 0,550 | 0,588 | 0,569 | 0,597 |
| IQL π | 0,564 | 0,643 | 0,587 | 0,651 |
| IQL máximo de Q | 0,554 | 0,647 | 0,584 | 0,655 |

IC 95 % por usuario: alrededor de ±0,012. Desvío entre semillas: 0,000 a 0,007 (secciones 4 y 5.2). Hit rate y NDCG@10 en `outputs/comparacion/`.

**[TEST]** Tabla equivalente en test, con media ± desvío entre semillas e IC por usuario (`comparacion.ipynb`).

**Lectura.**

- **Con grupo visible**, IQL personaliza: 0,643 a 0,647, contra 0,565 de `item_mean`, muy por encima de la dispersión. Queda a 0,01 de `group_mean`. El DT personaliza poco: 0,588, apenas por encima de `item_mean`.
- **Con grupo oculto**, ningún modelo supera a `item_mean` de forma clara (DT 0,550, IQL 0,554 a 0,564, contra 0,565), y los dos quedan lejos de `group_posterior` (0,617). **Ninguno aprende a inferir el grupo con el feedback** como lo hace la línea base bayesiana. **[GPU]** Las curvas por paso (`experimentos_gpu.ipynb`, sección 3) muestran si las curvas de los modelos quedan planas como la de `item_mean`.
- **Con warm-up 5** todo sube un poco respecto de warm-up 0, porque los 5 ratings iniciales informan sobre el usuario. El orden entre políticas se mantiene.

### 6.2 Ningún modelo supera a `group_mean` ni a `group_posterior`

Es el resultado esperable para este generador, y no indica un problema de implementación. Esas líneas base calculan directamente la política óptima codiciosa: estiman μ por grupo con 1,6 millones de interacciones y, en el caso del posterior, usan el modelo gaussiano correcto. DT e IQL tienen que **aprender** esa estructura desde episodios de 20 pasos con ruido, y el objetivo con el que se entrenan no es exactamente "recomendar el máximo de μ". El DT imita acciones de los logs y π imita acciones ponderadas.

## 7. Return conditioning

**Experimento.** Con el DT primario y todas las demás condiciones fijas, se varía el retorno pedido y se mide el obtenido.

| Retorno pedido (val, logs `random`) | 65 | 81 | 89 | 97 (máximo de train) | 110 | 125 |
|---|---:|---:|---:|---:|---:|---:|
| Normalizado medio (4 condiciones) | −0,074 | 0,404 | 0,542 | 0,576 | 0,575 | 0,574 |

Con `mixto` (máximo de train 99): 65 → 0,000; 81 → 0,463; 89 → 0,585; 97 → 0,602; 110 → 0,596; 125 → 0,590.

**[GPU]** Barrido ampliado con los percentiles 10 a 99 de train, IC en los gráficos, resultados por grupo y retorno pedido relativo a cada grupo (`experimentos_gpu.ipynb`, sección 2). **[TEST]** El mismo barrido en test.

**Interpretación.**

- **El condicionamiento funciona como control.** Pedirle 65, la mediana de train, lleva al modelo a imitar sesiones típicas, y obtiene lo mismo que el azar. Pedir más lleva a mejores sesiones. El modelo responde a la condición.
- **Hay saturación por arriba.** Entre 97 y 125 no hay diferencia. Con logs uniformes, las sesiones de retorno alto son las que por azar mostraron ítems buenos para ese grupo. Lo que el DT aprende de ellas es "qué ítems aparecen en sesiones buenas", que se parece a un ranking por calidad media. Más allá del soporte no hay más información que extraer, y el modelo no extrapola: se queda en lo que vio para los retornos más altos.
- **El mejor retorno pedido es el máximo de train.** 97 está dentro del soporte, pero en el borde (p99 = 89). En la práctica, la elección es "pedir lo más alto que se vio".
- **Grupos.** Un mismo retorno pedido significa cosas distintas según el grupo. Para el grupo 7 (rating medio 2,1), un retorno de 97 está muy por encima de lo que logró cualquier episodio de ese grupo: es extrapolación aunque esté dentro del soporte global. **[GPU]** Se prueba pedir a cada grupo un percentil de sus propios episodios.

## 8. Calidad de los logs

Los logs `mixto` provienen de un "sistema anterior" que conoce el grupo y muestrea con softmax(media del grupo / 0,25), con exploración ε ∈ {0; 0,25; 0,5; 1} por sesión. Usa los mismos ratings reales, y el retorno medio por episodio sube de 64,3 a 74,6. Los dos modelos se reentrenaron con estos logs, y las líneas base se reajustaron con **los mismos logs**.

| Política (val, normalizado, logs `mixto`) | w0 oculto | w0 visible | w5 oculto | w5 visible |
|---|---:|---:|---:|---:|
| `popularity` | 0,559 | 0,559 | 0,574 | 0,574 |
| `item_mean` | 0,553 | 0,553 | 0,566 | 0,566 |
| `group_mean` | 0,553 | 0,653 | 0,566 | 0,664 |
| `group_posterior` | 0,618 | 0,653 | 0,639 | 0,664 |
| Sistema anterior (ε = 0) | 0,491 | 0,581 | 0,490 | 0,579 |
| DT (gd = 0, R̂ = 97) | 0,558 | 0,632 | 0,575 | 0,643 |
| IQL π | 0,558 | 0,648 | 0,583 | 0,658 |
| IQL máximo de Q | 0,566 | 0,651 | 0,588 | 0,659 |

**[TEST]** Tabla en test.

**Líneas base.** En test (`analisis_local.ipynb`):

- **`popularity` pasa de −0,058 a 0,688.** Con logs uniformes, la cantidad de apariciones es ruido. Con `mixto`, "lo más mostrado" es "lo que el sistema anterior creía bueno": la correlación entre apariciones y calidad media pasa de −0,02 a 0,83. `popularity` hereda el conocimiento del sistema anterior.
- **`item_mean` baja de 0,689 a 0,672 por sesgo de selección.** Cada ítem se mostró sobre todo a los grupos que lo valoran, así que su promedio observado sobrestima la media poblacional (+0,14 en promedio). El sesgo es mayor en los ítems de nicho: correlación 0,75 con el desvío de μ entre grupos. Esos ítems suben en el ranking para todos los usuarios.
- **`group_mean` y `group_posterior` casi no cambian** (0,742 → 0,741; 0,707 → 0,705): al condicionar por grupo, el sesgo de selección entre grupos desaparece.

**Modelos.**

- **Los dos superan al sistema que generó sus datos** (0,58 visible contra 0,63 a 0,65). El sistema anterior muestrea con temperatura y explora. Los modelos aprenden qué ítems funcionan sin heredar esa aleatoriedad.
- **El DT es el que más gana** con logs mejores (visible: 0,588 → 0,632). Con logs uniformes, las sesiones buenas son suerte y no hay una estrategia que imitar. Con `mixto` sí la hay: las sesiones con ε = 0 son las del sistema anterior explotando, y condicionar por un retorno alto selecciona justo esas.
- **IQL casi no cambia** (visible: 0,643 → 0,648). Estima el valor de cada acción por regresión, así que con logs uniformes ya tenía datos suficientes de todos los ítems. Un log mejor le cambia la distribución de los datos, pero no le agrega información sobre qué ítems son buenos.
- **Con grupo oculto** nada cambia en lo esencial: ni con logs mejores aprenden a inferir el grupo.

## 9. Comparación razonada DT frente a IQL

| | DT | IQL |
|---|---|---|
| Qué aprende | P(acción \| retorno pedido, historia): imita lo que había en los datos cuando se obtuvo cierto retorno | Valores V y Q, y una política que favorece acciones mejores que el promedio en cada estado |
| Mejora sobre el comportamiento | Sólo si los datos contienen trayectorias mejores que se puedan seleccionar por retorno | Sí, a nivel de cada estado, combinando trozos de trayectorias distintas |
| Con logs uniformes | Débil: el retorno alto es suerte, y el condicionamiento satura | Personaliza bien con grupo visible |
| Con logs mejores | Mejora claramente | Casi igual |
| Riesgo principal | Extrapolar el retorno pedido; el resultado depende del soporte | Error de extrapolación del máximo de Q (acá no aparece porque la cobertura es completa) |

La diferencia de fondo es "imitar las sesiones que salieron bien" frente a "elegir en cada estado la acción mejor que el promedio" (pregunta 2 de la guía). Con una política de registro uniforme, una trayectoria de retorno alto contiene sobre todo información sobre **qué ítems son buenos para el grupo**, no sobre una secuencia (pregunta 1). IQL la extrae directamente estimando Q, y el DT la extrae de forma indirecta y ruidosa. Cuando los logs vienen de una política informada, la sesión buena sí codifica una estrategia, y el DT se acerca a IQL.

Ninguno de los dos aprende lo que hace `group_posterior` (pregunta 5). Para lograrlo, el modelo tendría que aprender que unos pocos ratings sobre ítems "discriminantes" identifican el grupo, y aprovecharlo en los pasos siguientes. En los datos ese patrón está, pero diluido: los ítems de los logs son aleatorios y no se eligieron para discriminar. Además, ni la pérdida del DT ni la de π premian explícitamente esa inferencia.

## 10. Límites

- **Datos sintéticos sin efectos de orden.** Con ratings que sólo dependen de (grupo, ítem), el valor de la secuencia es sólo informativo. Con saturación por género o abandono tras ratings bajos (pregunta 4 de la guía), γ > 0 y la modelización secuencial tendrían mucho más para aprender.
- **Validación con catálogo restringido.** Los números de validación no son comparables con los de test. Sólo sirven para comparar configuraciones entre sí.
- **Búsqueda acotada.** Se probaron 12 configuraciones del DT y 8 + 8 de IQL, y la grilla de IQL tiene una semilla por configuración.
- **Un solo dataset.** Netflix. En Goodreads el test tiene ratings continuos, y los resultados no se comparan entre datasets.
- **Reproducibilidad.** El entrenamiento con AMP en GPU no es exactamente determinístico. Reentrenar puede mover los resultados en el orden del desvío entre semillas.

## Reproducción

Desde `2026/tp`, con el entorno de `requirements.txt` (usado: torch 2.15.0+cu132, GPU NVIDIA A30):

1. `python -m pytest protocolo/tests tests`
2. `eda.ipynb` y `analisis_local.ipynb` (CPU).
3. `dt_gpu.ipynb`, `dt_gpu_mixto.ipynb`, `IQL_gpu.ipynb` e `IQL_gpu_mixto.ipynb` (GPU): búsqueda, 3 semillas y validación.
4. `experimentos_gpu.ipynb` (GPU): γ, return conditioning, curvas por paso y, una vez, test.
5. `comparacion.ipynb`: tablas y figuras finales.

Los comandos exactos de cada paso están en `COMANDOS.md`. Las decisiones de selección, las verificaciones y el uso de IA están en `DECISIONES.md`.

## Referencias

- Chen et al. (2021). *Decision Transformer: Reinforcement Learning via Sequence Modeling.* NeurIPS.
- Kostrikov, Nair y Levine (2022). *Offline Reinforcement Learning with Implicit Q-Learning.* ICLR.
- Peng et al. (2019). *Advantage-Weighted Regression.*
- Li et al. (2011). *Unbiased Offline Evaluation of Contextual-Bandit-based News Article Recommendation Algorithms.* WSDM.
