# Grupo 9 — Evaluación Comparativa de Cinco Arquitecturas (CNN y ViT) para Clasificación de Lesiones Cutáneas Pigmentadas mediante Dermatoscopia (HAM10000)

**Universidad Nacional de San Antonio Abad del Cusco — Visión por Computador (2026-II)**  
**Docente:** Mg. Hans Harley Ccacyahuillca Bejar

| Integrante | Código |
|---|---|
| Choquenaira Quispe, Noe Franklin | 133962 |
| Porroa Sivana, Yeni Ruth | 120893 |
| Colque Galindo, Jean Franco | 193109 |

## Objetivo y estado real

Evaluación comparativa de **cinco arquitecturas (cuatro CNN y un Vision Transformer)** con transfer learning (`IMAGENET1K_V1`) para la clasificación de siete categorías de lesiones cutáneas pigmentadas mediante dermatoscopia (HAM10000): **ResNet-18**, **EfficientNet-B0**, **MobileNetV3-Small**, **ConvNeXt-Tiny** y **ViT-B/16**. Se evalúan Macro F1, exactitud balanceada, sensibilidad y precisión de melanoma (`mel`), AUC OVR, robustez ante degradaciones y mitigación espacial, así como latencia `forward()` y VRAM pico en hardware común.

**Estado actual: Completado (Fases 1–9, ampliado de 3 CNN a 5 arquitecturas CNN + ViT).** Se ejecutaron íntegramente la auditoría real (2 pares SHA-256 en `nv`, verificación de sesión con 0 pares casi-idénticos $\mathrm{RMSE}<4.5$ entre lesiones sin artefacto independiente persistido y 0 fugas en el split `StratifiedGroupKFold(20)`), los cinco entrenamientos en la GPU local (**Acer Nitro AN515-45, NVIDIA GTX 1650 4 GiB, driver 621.01, PyTorch 2.11.0+cu128, FP32, batch 8, num_workers 4, seed 42**), las **40 evaluaciones** sobre `val` y `test` limpio/perturbado (5 modelos $\times$ 8: 5 `val` + 35 `test`, incluyendo mitigación `median_3` y `gaussian_1` sobre `noise_005`), la verificación con **25 pruebas automáticas** (13 pipeline + 2 integración + 10 runtime) + 4 de descarga, y los entregables documentales y de exposición (`PRESENTACION_2026-12-20/` para la versión actual de 5 arquitecturas, conservando `presentacion/` como versión previa de 3 CNN).

El despliegue interactivo (web o móvil) quedó explícitamente excluido del alcance del proyecto por indicación docente.

## Resumen de resultados reales (GTX 1650, seed 42)

### Entrenamiento y eficiencia

| Arquitectura | Familia | Parámetros | Épocas (Mejor) | Mediana activa FT (s/ép.) | Prom. reloj (s/ép.) | VRAM pico | Mejor Val Macro F1 |
|---|---|---:|:---:|---:|---:|---:|---:|
| **ResNet-18** | CNN | 11 180 103 (11.18M) | 16 (ép. 11) | **121.8** | **127.5** | 434.2 MiB | 0.6927 |
| **EfficientNet-B0** | CNN | 4 016 515 (4.02M) | 20 (ép. 19) | 198.5 | 188.6 | 805.7 MiB | 0.7059 |
| **MobileNetV3-Small** | CNN | 1 525 031 (1.53M) | 19 (ép. 14) | 159.6 | 156.3 | **211.8 MiB** | 0.6213 |
| **ConvNeXt-Tiny** | CNN moderna | 27 825 511 (27.83M) | 16 (ép. 11) | 518.6\* | 2 087.2\* | 1 250.8 MiB | 0.7643 |
| **ViT-B/16** | ViT | 85 804 039 (85.80M) | 20 (ép. 17) | 603.9\* | 1 017.0\* | 2 042.2 MiB | **0.7710** |

> \* **Aclaración sobre tiempos con suspensión del equipo:** el promedio de reloj (`training_seconds / completed_epochs`) incluye pausas por suspensión de Windows en las épocas **2 y 3** de `convnext_tiny` (`33 395.0 s` totales) y en la época **17** de `vit_b_16` (`20 340.3 s` totales). Para comparar velocidad real de entrenamiento se reporta la **mediana activa de ajuste fino (FT) sin suspensión**: **`518.6 s/ép.`** en `convnext_tiny` (cabeza: `170.2 s/ép.`) y **`603.9 s/ép.`** en `vit_b_16` (cabeza: `398.7 s/ép.`), frente a `121.8 s/ép.` en `resnet18` (cabeza: `268.0 s/ép.`), `198.5 s/ép.` en `efficientnet_b0` (cabeza: `116.0 s/ép.`) y `159.6 s/ép.` en `mobilenet_v3_small` (cabeza: `127.9 s/ép.`).  
> *Dinámica de calibración en `val` (`history.csv`):* `resnet18` (`min val_loss = 0.5146` en ép. 12, final `0.5417`), `efficientnet_b0` (`0.4874` en ép. 20, final `0.4874`), `mobilenet_v3_small` (`0.5534` en ép. 12, final `0.5612`), `convnext_tiny` (`0.3854` en ép. 7, final `0.5688`, `train_ce` final `0.1491`) y `vit_b_16` (`0.4979` en ép. 6, final `1.1356`, `train_ce` final `0.0078`; sobreajuste en confianza logística pese a mejorar Macro F1 hasta la ép. 17).

### Desempeño en `test` limpio ($n = 1\,503$)

| Arquitectura | Accuracy | Macro Prec. | Macro F1 | Bal. Acc. | Recall `mel` | Prec. `mel` | F1 `mel` | AUC `mel` | AUC OVR | Lat. `fwd` (`batch=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Baseline mayoritaria (`nv`)* | *0.6687* | — | *0.1145* | — | — | — | — | — | — | — |
| **ViT-B/16** | **0.8483** | **0.7930** | **0.7758** | 0.7658 | 0.4881 | **0.7193** | **0.5816** | 0.9117 | 0.9658 | 28.00 ms *(27.98–28.22)* |
| **ConvNeXt-Tiny** | 0.8224 | 0.7779 | 0.7609 | **0.7699** | **0.6726** | 0.4809 | 0.5608 | **0.9220** | **0.9717** | 17.76 ms *(17.16–18.08)* |
| **ResNet-18** | 0.8031 | 0.6591 | 0.6786 | 0.7174 | 0.6012 | 0.5233 | 0.5596 | 0.8947 | 0.9596 | **7.22 ms** *(6.86–9.46)* |
| **EfficientNet-B0** | 0.8004 | 0.6741 | 0.6778 | 0.7025 | 0.6607 | 0.4868 | 0.5606 | 0.9113 | 0.9587 | 24.60 ms *(22.49–34.82)* |
| **MobileNetV3-Small** | 0.7625 | 0.6474 | 0.5700 | 0.5604 | 0.4167 | 0.4698 | 0.4416 | 0.8594 | 0.9407 | 22.40 ms *(15.26–22.40)* |

> *Nota sobre latencia:* mide exclusivamente el paso `forward()` en GPU FP32 con `batch=1` (10 warmup + 50 pasadas sincronizadas), excluyendo lectura E/S de disco, redimensionamiento y filtrado espacial en CPU; entre paréntesis se indica el rango observado en las 7 evaluaciones sobre `test`.

### Comparaciones pareadas bootstrap en `test` (Macro F1)

Bootstrap percentil pareado por grupo en `test` (**10 000 réplicas, seed 42, 1 118 grupos**):

| Contraste | $\Delta$ Macro F1 | IC 95 % percentil | Interpretación |
|---|---:|:---:|---|
| `vit_b_16 - convnext_tiny` | **+0.014902** | `[-0.031666, +0.063902]` | Empate estadístico entre #1 y #2 |
| `vit_b_16 - resnet18` | **+0.097181** | `[+0.047041, +0.150702]` | Diferencia estadísticamente significativa |
| `convnext_tiny - resnet18` | **+0.082280** | `[+0.033952, +0.132752]` | Diferencia estadísticamente significativa |
| `resnet18 - efficientnet_b0` | **+0.000843** | `[-0.042637, +0.044505]` | Empate estadístico |

### Robustez y mitigación espacial en `test` (Macro F1)

| Arquitectura | `clean` | `noise_002` | `noise_005` | `blur_1` | `blur_2` | `+ median_3` *(s/ n005)* | `+ gaussian_1` *(s/ n005)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ViT-B/16** | **0.7758** | **0.7651** | **0.6400** *(Rec. mel **0.5298**)* | **0.7038** | 0.5491 | **0.6590** *(+0.0190; Rec. mel 0.4464)* | **0.6533** *(+0.0133; Rec. mel 0.3512)* |
| **ConvNeXt-Tiny** | 0.7609 | 0.6286 | 0.4692 *(Rec. mel 0.3095)* | 0.6876 | **0.5734** | 0.5279 *(+0.0587; Rec. mel 0.3274)* | 0.5942 *(+0.1250; Rec. mel 0.4345)* |
| **ResNet-18** | 0.6786 | 0.4561 | 0.2710 *(Rec. mel 0.1250)* | 0.5769 | 0.4895 | 0.4624 *(+0.1914; Rec. mel 0.6190)* | 0.5104 *(+0.2394; Rec. mel **0.6905**)* |
| **EfficientNet-B0** | 0.6778 | 0.2745 | 0.1201 *(Rec. mel 0.0000)* | 0.5167 | 0.2815 | 0.4383 *(+0.3183; Rec. mel 0.3095)* | 0.4518 *(+0.3317; Rec. mel 0.1250)* |
| **MobileNetV3-Small** | 0.5700 | 0.3580 | 0.3079 *(Rec. mel 0.0833)* | 0.5398 | 0.3949 | 0.3804 *(+0.0725; Rec. mel 0.1964)* | 0.4505 *(+0.1426; Rec. mel 0.2381)* |

### Trade-off en melanoma (`mel`, $n = 168$): TP / FP / FN

| Arquitectura | `test_clean` (TP/FP/FN; P / R / F1) | `test_noise_005` (TP/FP/FN; P / R / F1) | `+ median_3` (TP/FP/FN; P / R / F1) | `+ gaussian_1` (TP/FP/FN; P / R / F1) |
|---|---|---|---|---|
| **ViT-B/16** | `82 / 32 / 86` (0.7193 / 0.4881 / **0.5816**) | `89 / 50 / 79` (0.6403 / **0.5298** / **0.5798**) | `75 / 56 / 93` (0.5725 / 0.4464 / **0.5017**) | `59 / 47 / 109` (0.5566 / 0.3512 / 0.4307) |
| **ConvNeXt-Tiny** | `113 / 122 / 55` (0.4809 / **0.6726** / 0.5608) | `52 / 45 / 116` (0.5361 / 0.3095 / 0.3925) | `55 / 43 / 113` (0.5612 / 0.3274 / 0.4135) | `73 / 71 / 95` (0.5069 / 0.4345 / 0.4679) |
| **ResNet-18** | `101 / 92 / 67` (0.5233 / 0.6012 / 0.5596) | `21 / 11 / 147` (0.6563 / 0.1250 / 0.2100) | `104 / 179 / 64` (0.3675 / **0.6190** / 0.4612) | `116 / 202 / 52` (0.3648 / **0.6905** / **0.4774**) |
| **EfficientNet-B0** | `111 / 117 / 57` (0.4868 / 0.6607 / 0.5606) | `0 / 1 / 168` (0.0000 / 0.0000 / 0.0000) | `52 / 54 / 116` (0.4906 / 0.3095 / 0.3796) | `21 / 12 / 147` (0.6364 / 0.1250 / 0.2090) |
| **MobileNetV3-Small** | `70 / 79 / 98` (0.4698 / 0.4167 / 0.4416) | `14 / 4 / 154` (0.7778 / 0.0833 / 0.1505) | `33 / 13 / 135` (0.7174 / 0.1964 / 0.3084) | `40 / 19 / 128` (0.6780 / 0.2381 / 0.3524) |

> **Lectura del intercambio TP/FP/FN:** el prefiltrado espacial constituye una **mitigación parcial** (no una restauración plena). En **ResNet-18**, `gaussian_1` eleva el Recall `mel` de `0.1250` en `noise_005` (`0.6012` en limpio) a `0.6905`, pero reduce la precisión `mel` de `0.5233` a `0.3648` y eleva los falsos positivos de **92 a 202**. En **ViT-B/16**, que ya conserva `Macro F1 0.6400` y `Recall mel 0.5298` bajo `noise_005`, el filtrado apenas añade `+0.0133` a `+0.0190` en Macro F1 y *reduce* la sensibilidad de melanoma (`89 → 75` TP con `median_3` y `89 → 59` TP con `gaussian_1`).

**Veredicto final equilibrado:** las arquitecturas modernas (**ViT-B/16** y **ConvNeXt-Tiny**) superan de forma estadísticamente significativa a **ResNet-18** (`+0.0972` y `+0.0823` Macro F1) y **empatan estadísticamente entre sí** ($\Delta = +0.014902$, IC95% `[-0.031666, +0.063902]`). No hay un ganador absoluto en todos los criterios:
- **ViT-B/16** es **#1 global** en `test_clean` (`Macro F1 0.7758`, `Acc 0.8483`, `Macro Prec. 0.7930`, `Prec. mel 0.7193`, `F1 mel 0.5816`) y **#1 ante ruido** (`noise_002: 0.7651`, `noise_005: 0.6400`, `blur_1: 0.7038`, mitigaciones `median_3: 0.6590` y `gaussian_1: 0.6533`), pero presenta menor sensibilidad limpia de melanoma (`0.4881`, `86 FN`), mayor sobreconfianza en `val_loss` (`1.1356`), mayor VRAM (`2 042.2 MiB`) y mayor latencia (`28.00 ms`).
- **ConvNeXt-Tiny** es **#1 en `Bal. Acc.` (`0.7699`), `AUC OVR` (`0.9717`), `Recall mel` (`0.6726`, `AUC mel 0.9220`) y `blur_2` (`0.5734`)**, con **1.58×** menor latencia `forward()` en limpio que `ViT-B/16` (`17.76 ms` frente a `28.00 ms`), ~39 % menos VRAM (`1 250.8 MiB`) y mejor mediana activa FT (`518.6` vs. `603.9 s/ép.`).
- **ResNet-18** logra la **menor latencia `forward()` (`7.22 ms`**, `3.4×` más rápida que EfficientNet-B0 y `3.9×` que ViT-B/16) y el entrenamiento más ágil (`121.8 s/ép.` FT activo, `127.5 s/ép.` reloj), empatando estadísticamente con **EfficientNet-B0** ($\Delta = +0.000843$, IC95% `[-0.042637, +0.044505]`).
- **MobileNetV3-Small** ofrece la **menor huella de memoria (`211.8 MiB` VRAM pico)** y el menor conteo de parámetros (`1.53M`), a costa de una caída sustancial en `Macro F1` (`0.5700`) y sensibilidad de melanoma (`0.4167`).
- **EfficientNet-B0** mantiene buen desempeño limpio (`Macro F1 0.6778`, `Recall mel 0.6607`), pero colapsa ante ruido aditivo severo (`noise_005`: `Macro F1 0.1201`, `Recall mel 0.0000`, `0 TP / 168 FN`), beneficiándose al máximo de `gaussian_1` (`+0.3317` Macro F1).

## Estructura

```text
proyecto_ham10000/
├── README.md
├── PLAN_TRABAJO.md
├── configs/base.json
├── python/
│   ├── ejecutar.py                  # CLI común local y Colab
│   ├── requirements-common.txt
│   ├── ham10000/                    # datos, 5 modelos (CNN+ViT), entrenamiento, métricas y gráficos
│   └── tests/                       # 25 pruebas automáticas (13 pipeline + 2 integración + 10 runtime)
├── colab/
│   ├── HAM10000_Grupo09.ipynb
│   ├── README_COLAB.md
│   └── empaquetar.py
├── data/
│   └── processed/
│       ├── train/                  # 7009 imágenes 224x224 por clase
│       ├── val/                    # 1503 imágenes 224x224 por clase
│       ├── test/                   # 1503 imágenes 224x224 por clase
│       ├── split.csv               # rutas relativas al dataset original
│       ├── dataset_procesado.csv   # manifiesto compatible con carpetas procesadas
│       ├── estadisticas.json       # momentos RGB de train y pesos de clase
│       └── auditoria.json
├── runs/                           # 5 modelos (*_seed42): checkpoints, history.csv, run.json y 40 evals
├── resultados/                     # comparacion.csv, auditoria_resultados.json, curvas, ROC/confusión y robustez
├── latex/
│   ├── main.tex                    # informe técnico ampliado
│   ├── paper_ieee.tex              # artículo científico en plantilla IEEEtran
│   ├── referencias.bib
│   ├── secciones/
│   ├── img/                        # escudo y figuras reales
│   ├── tablas/                     # tablas generadas
│   └── compilar.py
├── PRESENTACION_2026-12-20/        # presentación Beamer actualizada (5 arquitecturas CNN + ViT) y guion
└── presentacion/                   # versión previa de la presentación (3 CNN: ResNet-18, EffNet-B0, MobileNetV3)
    ├── presentacion_grupo09.tex    # diapositivas Beamer (11 láminas 16:9 UNSAAC, 3 CNN)
    └── guion_exposicion_10min.md   # guion cronometrado previo (3 CNN)
```

Los originales **no se movieron ni modificaron**. Siguen en `../descargaDataSet/HAM10000`. `part_1` y `part_2` se usan juntas; no son clases ni splits.

`data/processed` contiene la partición fija en `split.csv`, las carpetas exportadas `train/val/test` (224×224 RGB sin aumento en disco), `dataset_procesado.csv` y `estadisticas.json`. El entrenamiento lee los originales vía `split.csv` para evitar doble compresión JPEG. `colab/empaquetar.py` genera `../proyecto_ham10000_colab.zip` (tamaño exacto informado al empaquetar), excluyendo checkpoints, `runs/`, resultados pesados, salidas del notebook, `data/processed/{train,val,test}` e imágenes originales. Incluye **el resumen y la auditoría del experimento local** en `resultados/`, junto con código completo, configuración, manifiestos, fuentes y entregables. Para reproducir el entorno CUDA registrado, el propio paquete contiene `python/requirements-cuda.txt`; instale además `python/requirements-common.txt` y, para Jupyter local/verificación del notebook, `python/requirements-notebook.txt`. Colab conserva su PyTorch compatible; no se instala allí la wheel local de Windows.

## Plan resumido (completado)

1. [x] Revisar el alcance y excluir despliegue web/móvil por indicación docente.
2. [x] Mantener un split único y validado (`StratifiedGroupKFold(20)`, 0 fugas; verificación previa de sesión con 0 pares $\mathrm{RMSE}<4.5$ entre lesiones).
3. [x] Verificar entorno local GPU (GTX 1650 4 GiB, driver 621.01, PyTorch 2.11.0+cu128) y configuración común (`batch=8`, FP32).
4. [x] Entrenar las cinco arquitecturas (`resnet18`, `efficientnet_b0`, `mobilenet_v3_small`, `convnext_tiny`, `vit_b_16`) bajo receta homogénea, seleccionando `best.pt` por Macro F1 en `val`.
5. [x] Congelar decisiones y ejecutar las **40 evaluaciones** (`5 val` + `35 test`: `clean`, `noise_002`, `noise_005`, `blur_1`, `blur_2` y mitigación espacial parcial `median_3`, `gaussian_1` sobre `noise_005`).
6. [x] Consolidar métricas, bootstrap pareados por grupo (10 000 réplicas, seed 42), curvas ROC, matrices de confusión y gráficos comparativos en `resultados/`.
7. [x] Actualizar la documentación técnica (LaTeX/IEEE, README, PLAN_TRABAJO) y la presentación Beamer de 5 arquitecturas en `PRESENTACION_2026-12-20/` (conservando `presentacion/` como versión previa de 3 CNN).

Ver [PLAN_TRABAJO.md](PLAN_TRABAJO.md) para el detalle de fases completadas y evidencias verificadas.

## Entorno local

Se usa el Python de `../.venv`, ya comprobado con GTX 1650 y controlador 621.01. El Python global de Laragon puede seguir mostrando CPU-only. Para reproducir ese entorno local se incluyen PyTorch CUDA (`python/requirements-cuda.txt`), dependencias comunes (`python/requirements-common.txt`) y requisitos opcionales de Jupyter (`python/requirements-notebook.txt`) dentro del propio proyecto portable.

Desde `F:\unsaac\vision\Article -DATASET`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\requirements-cuda.txt
.\.venv\Scripts\python.exe -m pip install -r .\proyecto_ham10000\python\requirements-common.txt
.\.venv\Scripts\python.exe .\verificar_gpu.py
```

PyTorch local: `2.11.0+cu128`; torchvision: `0.26.0+cu128`. CUDA del paquete no tiene que coincidir numéricamente con CUDA del controlador. No es necesario instalar CUDA Toolkit completo.

En los comandos siguientes, el directorio de trabajo es `proyecto_ham10000`:

```powershell
..\.venv\Scripts\python.exe python\ejecutar.py validar --datos ..\descargaDataSet\HAM10000 --split data\processed\split.csv
```

Si se preparan los datos por primera vez en otro proyecto:

```powershell
..\.venv\Scripts\python.exe python\ejecutar.py preparar --datos ..\descargaDataSet\HAM10000 --salida data\processed
```

No se sobrescribe un split diferente. La semilla del split es 42; cambiar la semilla de entrenamiento no debe cambiar las particiones.

## Entrenamiento: ejecutar después de revisar el protocolo

```powershell
..\.venv\Scripts\python.exe python\ejecutar.py entrenar --modelo resnet18 --datos ..\descargaDataSet\HAM10000 --split data\processed\split.csv --config configs\base.json --salida runs
```

Repetir sustituyendo `--modelo` por `efficientnet_b0`, `mobilenet_v3_small`, `convnext_tiny` y `vit_b_16`. Se descargan los pesos `IMAGENET1K_V1` la primera vez (`ResNet18_Weights`, `EfficientNet_B0_Weights`, `MobileNet_V3_Small_Weights`, `ConvNeXt_Tiny_Weights` y `ViT_B_16_Weights`). Durante las 2 épocas de cabeza se congela el backbone y se pasan a `eval()` las capas `BatchNorm` (en `convnext_tiny` y `vit_b_16` solo hay `LayerNorm`, sin estadísticas acumuladas).

Para reanudar el mismo experimento:

```powershell
..\.venv\Scripts\python.exe python\ejecutar.py entrenar --modelo vit_b_16 --datos ..\descargaDataSet\HAM10000 --split data\processed\split.csv --config configs\base.json --salida runs --resume
```

Cada época completada guarda `last.pt`, `best.pt`, historial y estado del optimizador, AMP y generadores aleatorios. Tras una interrupción se repite la época incompleta. No se garantiza reanudación exacta a mitad de lote ni identidad bit a bit entre GPUs distintas. Los checkpoints deben proceder de este proyecto; no cargue archivos de terceros sin confianza.

La configuración base (`configs/base.json`) usa entrada 224, batch 8, dos épocas de cabeza y hasta dieciocho de ajuste fino, parada temprana con paciencia 5 y AMP desactivado. Train descarta el último lote incompleto para evitar BatchNorm con batch 1. Validación y test incluyen todas sus imágenes.

## Evaluación

La referencia que predice siempre `nv` obtiene exactitud de **0.6687** y Macro F1 de **0.1145** en test. El [informe de auditoría](resultados/auditoria_resultados.json) verifica las **40/40 evaluaciones** completadas en `runs/` (5 en `val` limpio y 35 en `test`: 7 condiciones por modelo) y los 6 contrastes IC95 % percentil bootstrap pareados por grupo (10 000 réplicas, semilla de bootstrap 42, 1 118 grupos en `test`), incluyendo las predicciones restauradas de los 3 modelos base verificadas contra sus métricas originales.

Desde `proyecto_ham10000`, con los checkpoints y predicciones locales disponibles:

```powershell
..\.venv\Scripts\python.exe python\ejecutar.py auditar-resultados --runs runs --split data\processed\split.csv --salida resultados\auditoria_resultados.json
```

Las curvas históricas muestran por separado el objetivo de entrenamiento y la entropía cruzada de validación. Las corridas nuevas (`convnext_tiny`, `vit_b_16` y reanudaciones posteriores) registran también `train_objective_global` y `train_ce_unweighted`.

Validación:

```powershell
..\.venv\Scripts\python.exe python\ejecutar.py evaluar --checkpoint runs\vit_b_16_seed42\best.pt --datos ..\descargaDataSet\HAM10000 --split data\processed\split.csv --salida runs\vit_b_16_seed42\evaluacion
```

**Solo al congelar el protocolo**, añadir `--particion test --confirmar-test`. Repetir para `--condicion clean`, `noise_002`, `noise_005`, `blur_1` y `blur_2`. El ruido utiliza una semilla estable por imagen, idéntica entre modelos. Ninguna condición se usa para reajustar después de mirar test.

Para evaluar mitigación de ruido aditivo mediante filtrado espacial determinista previo a la normalización (`--mitigacion {none, median_3, gaussian_1}`, usando `ImageFilter.MedianFilter(3)` o `ImageFilter.GaussianBlur(1.0)`), añadir `--mitigacion` sobre muestras ruidosas:

```powershell
..\.venv\Scripts\python.exe python\ejecutar.py evaluar --checkpoint runs\vit_b_16_seed42\best.pt --datos ..\descargaDataSet\HAM10000 --split data\processed\split.csv --salida runs\vit_b_16_seed42\evaluacion --particion test --confirmar-test --condicion noise_005 --mitigacion median_3
```

Los resultados base (`--mitigacion none`) se guardan en `{split}_{condicion}` y las corridas mitigadas (`median_3` o `gaussian_1`) en `{split}_{condicion}_{mitigacion}` (por ejemplo, `test_noise_005_median_3` y `test_noise_005_gaussian_1`), sin colisionar con las cinco condiciones base.

La evaluación admite `--device cpu --num-workers 0` para inspeccionar un checkpoint CUDA sin editarlo; use una salida independiente, por ejemplo `evaluacion_cpu`. Las métricas registran dispositivo/workers de inferencia por separado del entrenamiento. Las salidas nuevas se publican juntas al finalizar `metrics.json` y `predictions.csv`; una carpeta existente nunca se sobrescribe. El cuaderno comprueba integridad y procedencia antes de reutilizarla; una evaluación incompleta detiene el flujo.

Consolidar resultados existentes, sin inventarlos:

```powershell
..\.venv\Scripts\python.exe python\ejecutar.py comparar --runs runs --salida resultados --subcarpeta-evaluacion evaluacion
```

Además de `comparacion.csv`, `curvas_*.png` y `confusion_*.png`, `comparar` genera curvas ROC OVR por modelo y comparativas (`roc_*.png`, `roc_comparativa_*.png`), barras comparativas de desempeño y eficiencia (`comparacion_metricas.png`) y la curva comparativa de sensibilidad y mitigación (`comparacion_robustez.png`).

No compare directamente latencias de laptop contra Colab como si fueran diferencias entre arquitecturas. Haga la comparación de velocidad de las cinco en el mismo equipo y registre GPU, software y protocolo.

`comparar` rechaza evaluaciones duplicadas y entornos de inferencia mezclados. Seleccione una subcarpeta o raíces separadas para mediciones alternativas. Al interpretar tiempo/VRAM de entrenamiento, revise también las sesiones de `run.json` y las épocas con suspensión del sistema operativo.

## Cuaderno integrado local / Colab

Abrir `colab/HAM10000_Grupo09.ipynb` y seguir `colab/README_COLAB.md`. Usa el título formal del estudio y **el mismo paquete `python/ham10000`**, no otra implementación. Integra diagnóstico del intérprete/dependencias/GPU, inventario del código, validación del split y originales, inspección de runs, arquitecturas del estudio, reanudación protegida, evaluación multimétrica, robustez/mitigación, ROC/figuras, discusión y exportación con procedencia.

- **VS Code/Jupyter local:** seleccionar el kernel `.venv`; descubre proyecto y originales o admite rutas explícitas. **No importa `google.colab` ni monta Drive.** No es necesario instalar ese paquete para corregir `ModuleNotFoundError`.
- **Colab alojado:** subir manualmente ambos ZIP a `Mi unidad/Grupo09HAM/`, autorizar Drive y extraer a `/content`. Runs y caché persisten en Drive. GPU gratuita y duración no garantizadas; no copiar `.venv` ni instalar controladores de Windows.
- **Controles seguros:** `ENTRENAR`, `EVALUAR`, `CONFIRMAR_TEST`, instalación, regeneración de figuras y exportación desactivados; hashes de originales activados. No cambia `num_workers=4` ni escribe otro protocolo al pasar a Colab.
- **Resultados:** muestra las evidencias verificadas disponibles o el CSV local publicado, claramente identificado. Las salidas nuevas van a `resultados_notebook/`, sin sustituir los resultados/entregables existentes.
- **Validación:** esquema nbformat, sintaxis, regresiones, rama Colab simulada y ejecución local completa en modo de inspección; **sin ejecución acreditada en una cuenta real de Colab**.

Mantenimiento: `colab/generar_notebook.py` genera el cuaderno limpio desde código revisable; `colab/verificar_notebook.py --ejecutar-local` lo ejecuta con el mismo intérprete y verifica que los artefactos experimentales no cambien. Consulte la guía para exportación y actualización deliberada de LaTeX/presentación.

## Documentación, presentaciones y pruebas

Compilar el informe ampliado (`latex/main.tex`) y el artículo IEEE (`latex/paper_ieee.tex`):

```powershell
..\.venv\Scripts\python.exe latex\compilar.py
```

Presentación actualizada de **5 arquitecturas (CNN y ViT)** en `PRESENTACION_2026-12-20/` (compilación con `pdflatex` desde esa carpeta):

```powershell
Push-Location PRESENTACION_2026-12-20
Get-ChildItem -Filter *.tex | ForEach-Object { pdflatex -interaction=nonstopmode $_.Name; pdflatex -interaction=nonstopmode $_.Name }
Pop-Location
```

La carpeta `presentacion/` se conserva únicamente como **versión previa de 3 CNN** (`presentacion/presentacion_grupo09.tex` y `presentacion/guion_exposicion_10min.md`).

Para ejecutar las **25 pruebas automáticas** (13 en `test_pipeline.py` + 2 en `test_engine_integration.py` + 10 en `test_notebook_runtime.py`; aparte existen 4 pruebas de descarga en la raíz del workspace):

```powershell
$env:PYTHONPATH = "$PWD\proyecto_ham10000\python"
.\.venv\Scripts\python.exe -m unittest discover -s .\proyecto_ham10000\python\tests -v
```

## Límites y uso responsable

- Agrupamiento por `lesion_id` y SHA-256 exacto, no por paciente: no existe `patient_id` en este CSV.
- Dos registros adicionales tienen bytes idénticos a otras imágenes; se conservan y se mantienen en el mismo grupo. La similitud perceptual entre lesiones distintas aún requiere revisión especializada.
- Test es interno; no es una validación externa ni garantiza generalización clínica.
- Desbalance severo y pocos ejemplos de clases minoritarias: reportar métricas por clase y no solo accuracy.
- Una sola semilla de entrenamiento (42); la variabilidad entre inicializaciones queda para trabajo futuro (3–5 semillas).
- No es un producto médico ni una herramienta de diagnóstico.
- Revisar licencia de la distribución utilizada antes de redistribuir imágenes. El ZIP del proyecto no incluye el dataset.
