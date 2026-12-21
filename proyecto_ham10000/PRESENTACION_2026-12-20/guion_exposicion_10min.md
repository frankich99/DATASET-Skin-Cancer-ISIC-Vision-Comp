# Guion de Exposición Oral (10:00 minutos) — Grupo N. 9 (5 Modelos)

**Título:** Evaluación Comparativa de Cinco Arquitecturas (CNN y ViT) — HAM10000  
**Institución:** Universidad Nacional de San Antonio Abad del Cusco (UNSAAC) · FIEEIM · E. P. de Ingeniería Informática y de Sistemas  
**Asignatura:** Visión por Computador (2026-II) · **Fecha:** 20 de diciembre de 2026  
**Docente:** Mg. Hans Harley Ccacyahuillca Bejar  
**Material de apoyo:** `presentacion_grupo09_2026-12-20.tex` (11 diapositivas, 5 modelos / 40 evaluaciones)

---

## Distribución equitativa (3 min 20 s por integrante)

| Bloque | Integrante | Código | Diapositivas | Tramo | Objetivo de tiempo |
|---|---|---|---|---|---|
| **1** | Choquenaira Quispe, Noe Franklin | 133962 | Diapositivas 1 – 4 | `0:00 – 3:20` | 411 palabras (~3:03 habla + 17 s pausas) |
| **2** | Porroa Sivana, Yeni Ruth | 120893 | Diapositivas 5 – 8 | `3:20 – 6:40` | 418 palabras (~3:06 habla + 14 s pausas) |
| **3** | Colque Galindo, Jean Franco | 193109 | Diapositivas 9 – 11 | `6:40 – 10:00` | 405 palabras (~3:00 habla + 20 s pausas) |

> **Cadencia:** ~135 palabras por minuto (**1 234 palabras habladas**, ~9 min 08 s de voz + ~52 s de pausas y relevos = **10:00 min exactos**). Confirmar con ensayo cronometrado.

---

## Bloque 1: Choquenaira Quispe, Noe Franklin (`0:00 – 3:20`)

### Diapositiva 1 — Portada (`0:00 – 0:25`, 25 s)
> *«Buenos días, Mg. Hans Harley Ccacyahuillca Bejar y compañeros. Somos el Grupo N. 9: Yeni Ruth Porroa, Jean Franco Colque y quien les habla, Noe Choquenaira. Hoy presentamos la evaluación comparativa actualizada de cinco arquitecturas —tres CNN clásicas, ConvNeXt-Tiny y Vision Transformer— sobre el conjunto dermatoscópico HAM10000 en una GPU NVIDIA GTX 1650.»*

### Diapositiva 2 — HAM10000, 7 clases y desbalance extremo (`0:25 – 1:15`, 50 s)
> *«HAM10000 reúne 10 015 imágenes de 7 470 lesiones únicas en siete categorías diagnósticas. A la izquierda vemos lo difícil de la tarea: lesiones malignas como melanoma (`mel`) comparten bordes y pigmentos con nevos benignos (`nv`) y queratosis (`bkl`).*
>
> *A la derecha aparece el problema central: un desbalance de 58.3 a 1. El nevo concentra el 66.95% de las fotos, frente al 1.15% de dermatofibroma (`df`). Si un modelo predijera siempre `nv`, tendría 66.87% de exactitud sin servir clínicamente. Además, varias fotos pertenecen a la misma lesión. Por eso agrupamos por `lesion_id` y priorizamos Macro F1, Macro Precisión, Balanced Accuracy, Recall de melanoma y AUC OVR.»*

### Diapositiva 3 — Auditoría SHA-256 y partición fija sin fuga (`1:15 – 2:10`, 55 s)
> *«Antes de entrenar consolidamos las carpetas originales `part_1` y `part_2`, bajando de 5.20 a 2.71 gigabytes al eliminar copias redundantes sin alterar los JPEG reales. Con huellas SHA-256 hallamos dos pares binariamente idénticos en `nv` (`HAM_0002300` y `HAM_0001895`) y los mantuvimos juntos; además, en miniaturas de 16 por 12 registramos cero casi-duplicados entre lesiones distintas con RMSE menor a 4.5.*
>
> *Con `StratifiedGroupKFold` de 20 pliegues y semilla 42 fijamos 7 009 imágenes de entrenamiento, 1 503 de validación y 1 503 de prueba, con cero fugas y huella `split_sha256` única para los cinco modelos. Descartamos miniaturas previas y leímos cada JPEG original respetando orientación EXIF, aplicando letterbox isotrópico a 224 por 224, normalización ImageNet y aumento determinista por época —volteos, rotación de 30 grados, brillo y contraste— únicamente en entrenamiento.»*

### Diapositiva 4 — Selección de 2 nuevos modelos desde Unidad III (`2:10 – 3:20`, 70 s)
> *«Esta diapositiva responde directamente a la indicación del ingeniero de incorporar dos modelos de la Unidad III. Revisando las diapositivas del curso, en la página 92 de `13_Transformers`, Mery y colaboradores reportan el ranking sobre HAM10000: primero ViT con 0.8429 y segundo ConvNeXt con 0.8190, reforzado por el laboratorio 11 con Vision Transformer.*
>
> *Es clave aclarar que el test de Mery es balanceado de 210 imágenes, no comparable en bruto con nuestro test desbalanceado de 1 503; nos sirve como criterio riguroso para elegir qué familias contrastar. Descartamos YOLOv8 porque faltan cajas delimitadoras, U-Net porque no hay máscaras píxel a píxel, y f-AnoGAN o Stable Diffusion porque no clasifican directamente en las siete categorías. Con esto, cedo la palabra a Yeni Porroa.»*

---

## Bloque 2: Porroa Sivana, Yeni Ruth (`3:20 – 6:40`)

### Diapositiva 5 — Cinco arquitecturas comparadas (`3:20 – 4:05`, 45 s)
> *«Gracias, Noe. Mantuvimos pesos `IMAGENET1K_V1` y cambiamos únicamente la capa lineal final a siete salidas. A las tres CNN previas —ResNet-18 con 11.18 millones de parámetros, EfficientNet-B0 con 4.02 millones y MobileNetV3-Small con 1.53 millones, todas con BatchNorm— sumamos ConvNeXt-Tiny de 27.83 millones y ViT-B/16 de 85.80 millones.*
>
> *La diferencia clave es el sesgo inductivo y la normalización: ConvNeXt usa convoluciones depthwise 7 por 7 y ViT autoatención global sobre parches de 16 por 16; ambos emplean LayerNorm sin estadísticas acumuladas de lote.»*

### Diapositiva 6 — Protocolo homogéneo y entrenamiento en GTX 1650 (`4:05 – 5:00`, 55 s)
> *«Todos entrenaron bajo el mismo protocolo en GTX 1650 de 4 gigabytes: FP32, lote 8, semilla 42, dos épocas solo de cabeza y hasta 18 de ajuste fino con AdamW, decaimiento coseno y entropía cruzada ponderada calculada únicamente en entrenamiento. El mejor checkpoint por Val Macro F1 se congela antes de tocar test.*
>
> *En validación lideraron ViT-B/16 con 0.7710 y ConvNeXt-Tiny con 0.7643. Por transparencia, el equipo se suspendió en las épocas 2 y 3 de ConvNeXt y en la 17 de ViT; por eso reportamos mediana activa de ajuste fino: 518.6 segundos por época en ConvNeXt y 603.9 en ViT. Además, en ViT `val_loss` subió de 0.498 en la época 6 a 1.136 al final, mientras el Macro F1 seguía creciendo: un patrón típico de logits sobreconfiados.»*

### Diapositiva 7 — Desempeño global en test limpio (`5:00 – 5:50`, 50 s)
> *«Ya en las 1 503 imágenes limpias de test, el salto es claro frente al baseline mayoritario de 0.1145 en Macro F1. ViT-B/16 queda primero en Macro F1 con 0.7758, exactitud de 84.83% y Macro Precisión de 0.7930. ConvNeXt-Tiny es segundo con 0.7609, pero lidera en Balanced Accuracy con 0.7699, Recall de melanoma con 0.6726 y AUC OVR con 0.9717.*
>
> *El bootstrap pareado de 10 000 réplicas sobre 1 118 grupos confirma que ambos superan significativamente a ResNet-18 —más 0.0972 y más 0.0823— y que entre ViT y ConvNeXt existe un empate estadístico, con delta de 0.0149 e intervalo de menos 0.0317 a más 0.0639.»*

### Diapositiva 8 — Curvas ROC y matrices de confusión (`5:50 – 6:40`, 50 s)
> *«Las curvas ROC muestran una excelente separación global, todas arriba de 0.94 de AUC. Pero al abrir la clase melanoma de 168 casos aparecen perfiles opuestos con el umbral estándar. ViT-B/16 es conservador: alta precisión de 0.719 y solo 32 falsos positivos, pero Recall de 0.488 dejando 86 melanomas sin detectar; además logra precisión y AUC perfectos de 1.00 en `vasc`.*
>
> *ConvNeXt-Tiny es más sensible: detecta 113 melanomas —31 más que ViT— con Recall de 0.673 y acierto perfecto de 17 sobre 17 en `df`, aunque con 122 falsos positivos. Por eso el umbral importa en clínica. Doy pase a Jean Franco.»*

---

## Bloque 3: Colque Galindo, Jean Franco (`6:40 – 10:00`)

### Diapositiva 9 — Robustez a ruido/desenfoque y mitigación espacial (`6:40 – 7:45`, 65 s)
> *«Gracias, Yeni. Evaluamos los cinco modelos congelados bajo ruido gaussiano de desviación 0.02 y 0.05 y desenfoque de radio 1 y 2 en test, completando 40 evaluaciones reales. Aquí emerge el hallazgo más llamativo: frente a ruido severo `noise_005`, EfficientNet-B0 colapsa a 0.1201 de Macro F1 y cero por ciento de Recall en melanoma, prediciendo casi siempre `nv`. En cambio, ViT-B/16 sostiene 0.6400 —apenas cae 0.136 desde limpio— conservando 0.530 de Recall en melanoma.*
>
> *ConvNeXt-Tiny resiste en 0.4692 y lidera bajo desenfoque fuerte `blur_2` con 0.5734. Al prefiltrar `noise_005` sin reentrenar, el filtro gaussiano rescata fuertemente a las cuatro CNN —subiendo entre 0.125 y 0.332 puntos, y la mediana entre 0.059 y 0.318— mientras que en ViT la mejora es apenas de 0.013 a 0.019 porque ya absorbe gran parte del ruido.»*

### Diapositiva 10 — Eficiencia GPU: latencia `forward()`, VRAM y tamaño (`7:45 – 8:50`, 65 s)
> *«En despliegue práctico, el número de parámetros engaña. Medimos exclusivamente el paso `forward()` en GPU con `batch=1` en FP32, sin lectura de disco ni filtrado CPU; estas observaciones de velocidad son hipótesis sin perfilado Nsight. ResNet-18 es la más rápida con 7.22 milisegundos gracias a convoluciones densas 3 por 3 muy optimizadas en cuDNN.*
>
> *ConvNeXt-Tiny registra 17.76 milisegundos, es decir, 1.58 veces más rápida que ViT-B/16 que tarda 28.00 milisegundos; además consume 39% menos VRAM (1 251 frente a 2 042 MiB) y su checkpoint `best.pt` pesa tres veces menos: 318.7 frente a 982.1 MiB, incluyendo estados del optimizador AdamW. Por su parte, MobileNetV3-Small minimiza VRAM en 211.8 MiB y tamaño en 17.7 MiB, pero es 3.1 veces más lenta que ResNet-18 por posible fragmentación de micro-kernels.»*

### Diapositiva 11 — Limitaciones, conclusiones y veredicto final (`8:50 – 10:00`, 70 s)
> *«Cerramos con cuatro limitaciones honestas: el CSV oficial no incluye `patient_id`, no hay validación externa ni estratificación por tono de piel, las clases `df` y `vasc` tienen pocos casos en test bajo semilla única 42, y el `val_loss` creciente en ViT exige recalibrar probabilidades mediante temperatura antes de cualquier uso clínico.*
>
> *En conclusión, logramos una comparación reproducible con cero fugas —cinco modelos y 40 evaluaciones reales— donde las arquitecturas modernas de Unidad III superan significativamente a las CNN clásicas en Macro F1. Nuestro veredicto no corona un único ganador absoluto, sino tres según la prioridad de ingeniería: ViT-B/16 lidera en desempeño global y resistencia extrema al ruido; ConvNeXt-Tiny ofrece el mejor equilibrio clínico y de eficiencia —empate estadístico, mayor Balanced Accuracy, AUC OVR y Recall de melanoma, 1.58 veces más rápido que ViT—; y ResNet-18 gana en latencia pura. Muchas gracias; quedamos atentos a sus preguntas.»*

---

## Banco de 6 preguntas frecuentes y respuestas de precisión

### 1. ¿Por qué usaron Macro F1 y no Accuracy como métrica principal?
- **Respuesta:** En HAM10000 la clase `nv` es el **66.95%** (razón **58.3:1** frente a `df`). Una regla trivial que siempre predice `nv` obtiene **0.6687** de Accuracy y apenas **0.1145** de Macro F1. En Macro F1 las 7 clases pesan igual ($\frac{1}{7}$), forzando a detectar las lesiones malignas y minoritarias. Además aplicamos entropía cruzada ponderada calculada solo sobre `train` ($w_{\mathrm{df}}=12.52$, $w_{\mathrm{vasc}}=10.01$, $w_{\mathrm{mel}}=1.29$, $w_{\mathrm{nv}}=0.21$).

### 2. ¿Por qué agregaron ViT-B/16 y ConvNeXt-Tiny en lugar de YOLOv8, U-Net o modelos generativos de la Unidad III?
- **Respuesta:** Porque el problema es clasificación multiclase con etiqueta global. `13_Transformers.pptx.pdf` (p. 92, **Mery et al., 2022**) posiciona a **ViT #1 (0.8429)** y **ConvNeXt #2 (0.8190)** en HAM10000 (aclarando que su test es **balanceado $n=210$**, no comparable directamente con nuestro test desbalanceado $n=1\,503$), reforzado por el laboratorio 11 de ViT. En cambio, **YOLOv8 detección** necesita cajas (*bounding boxes*), **U-Net** requiere máscaras píxel a píxel ausentes en HAM10000, y **f-AnoGAN / Stable Diffusion** no son clasificadores directos de 7 clases.

### 3. ¿No es señal de sobreajuste grave que `val_loss` en ViT-B/16 suba de 0.498 a 1.136?
- **Respuesta:** Es **sobreajuste de calibración (sobreconfianza de logits)**, no necesariamente degradación de la frontera de decisión. Entre la época 6 y la 17, `train_ce` cae hasta ~`0.015` (y `0.008` en la 20), lo que empuja los logits hacia extremos; así, un solo error penaliza mucho más la entropía cruzada (`val_loss`: 0.498 $\to$ 1.136). Sin embargo, la métrica discreta de clasificación (**Val Macro F1**) mejora hasta **0.7710** en la época 17 y se confirma en `test` (**0.7758**, Macro Prec. **0.7930**). En producción habría que aplicar *temperature scaling* en validación para calibrar probabilidades.

### 4. ¿Cómo interpretan el trade-off de melanoma entre ViT-B/16 y ConvNeXt-Tiny, y cómo lo mejorarían?
- **Respuesta:** Con `argmax` estándar sobre probabilidades ponderadas, **ViT-B/16** es conservador (**P=0.719, R=0.488, FP=32, FN=86**), mientras **ConvNeXt-Tiny** es más sensible (**P=0.481, R=0.673, FP=122, FN=55**, y mejor AUC `mel` **0.922** vs. `0.912`). Como el costo de un falso negativo de melanoma es mayor que el de una derivación extra, no basta mirar `argmax`: el paso siguiente sería **ajustar el umbral de `mel` en `val`** (p. ej. fijar Recall $\ge 0.80$) sobre probabilidades calibradas y re-evaluar ViT vs. ConvNeXt en el mismo punto operativo.

### 5. ¿Por qué ViT-B/16 resiste tanto el ruido gaussiano `noise_005` mientras EfficientNet-B0 colapsa?
- **Respuesta:** Es una hipótesis estructural sin ablación causal directa: **ViT-B/16** proyecta parches $16\times 16$ con una convolución lineal grande (promediando localmente ruido gaussiano de alta frecuencia y media cero), usa **LayerNorm** (inmune al desvío de estadísticas acumuladas de *BatchNorm*) y combina información global vía autoatención. En contraste, **EfficientNet-B0** combina convoluciones pequeñas/depthwise, atención SE sensible a activaciones globales y *BatchNorm* fijado con estadísticas de imágenes limpias, lo que coincide con su colapso (`0.1201`, Recall `mel` `0.000`). **ConvNeXt-Tiny** (kernels $7\times 7$ + LayerNorm) queda en un punto intermedio (`0.4692`).

### 6. ¿Por qué ResNet-18 es más rápida en GPU que MobileNetV3-Small, y cuál es la mayor limitación del split?
- **Respuesta:** En `forward()` GPU (`batch=1`, FP32, sin E/S), **ResNet-18** tarda **7.22 ms** frente a **17.76 ms** de ConvNeXt-Tiny, **22.40 ms** de MobileNetV3-Small y **28.00 ms** de ViT-B/16. Como hipótesis sin perfilado Nsight, las convoluciones densas $3\times 3$ de ResNet-18 aprovechan mejor los kernels de cuDNN, mientras MobileNetV3-Small fragmenta la ejecución en micro-operaciones *depthwise*/SE/h-swish (compensando en VRAM: **211.8 MiB**). Respecto al split, aseguramos **0 fugas por `lesion_id` y SHA-256**, pero `HAM10000_metadata.csv` **carece de `patient_id`**, por lo que dos lesiones distintas del mismo paciente podrían caer en particiones diferentes.
