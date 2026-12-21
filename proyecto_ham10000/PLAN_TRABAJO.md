# Plan de ejecución y aceptación — Grupo 9

**Estudio:** Evaluación Comparativa de Cinco Arquitecturas (CNN y ViT) para Clasificación de Lesiones Cutáneas Pigmentadas mediante Dermatoscopia (HAM10000).

## Revisión técnica y documental

| Paso | Trabajo y criterio de aceptación |
|---|---|
| 1. Auditar | Verificar los originales contra el split fijo (`split_sha256: 583779fb...`) y auditar las **40/40 evaluaciones** (`5 val` + `35 test`) en `resultados/auditoria_resultados.json`. |
| 2. Corregir | Comprobar cruces por lesión y SHA-256 durante la carga, registrar pérdidas con definiciones explícitas (`train_objective_global`, `train_ce_unweighted` en `convnext_tiny` y `vit_b_16`), manejar `BatchNorm` vs. `LayerNorm` en `congelar_backbone` y fijar el ruido entre semillas de entrenamiento. |
| 3. Sincronizar | Incorporar los cinco modelos (`resnet18`, `efficientnet_b0`, `mobilenet_v3_small`, `convnext_tiny`, `vit_b_16`), la referencia mayoritaria (`nv`: Acc `0.6687`, Macro F1 `0.1145`), los bootstrap pareados exactos (10 000 réplicas, seed 42, 1 118 grupos) y el trade-off `mel` TP/FP/FN en `README.md`, `PLAN_TRABAJO.md`, LaTeX (`main.tex` / `paper_ieee.tex`) y `PRESENTACION_2026-12-20/` (conservando `presentacion/` como versión previa de 3 CNN). |
| 4. Validar y empaquetar | Ejecutar las **25 pruebas automáticas** (13 pipeline + 2 integración + 10 runtime) + 4 de descarga, verificar el cuaderno local, compilar los PDF y generar el ZIP portable tras compilar. |

La auditoría trabaja con las predicciones del experimento de semilla 42. Para medir variación entre entrenamientos, el siguiente experimento debe fijar 3–5 semillas y mantener el split y las perturbaciones constantes. La auditoría actual estima incertidumbre del conjunto de prueba mediante bootstrap pareado por grupo (1 118 grupos, 10 000 réplicas, semilla 42):
- `vit_b_16 - convnext_tiny`: $\Delta = +0.014902$, IC95% `[-0.031666, +0.063902]` (empate estadístico entre #1 y #2).
- `vit_b_16 - resnet18`: $\Delta = +0.097181$, IC95% `[+0.047041, +0.150702]` (significativo).
- `convnext_tiny - resnet18`: $\Delta = +0.082280$, IC95% `[+0.033952, +0.132752]` (significativo).
- `resnet18 - efficientnet_b0`: $\Delta = +0.000843$, IC95% `[-0.042637, +0.044505]` (empate estadístico).

## Alcance

Se implementó y completó la evaluación comparativa reproducible de **cinco arquitecturas (CNN y ViT)** — **ResNet-18**, **EfficientNet-B0**, **MobileNetV3-Small**, **ConvNeXt-Tiny** y **ViT-B/16** — para la clasificación de lesiones cutáneas pigmentadas mediante dermatoscopia (HAM10000) usando un flujo común auditable. El despliegue interactivo (web o móvil) quedó explícitamente excluido del alcance del proyecto por indicación docente. Todas las fases planificadas (Fases 1–9), incluyendo los cinco entrenamientos reales en GPU local, las **40 evaluaciones** de desempeño/robustez/mitigación espacial y la preparación de la presentación actualizada de 5 arquitecturas en `PRESENTACION_2026-12-20/`, están cerradas.

## Fases (Fases 1–9 completadas)

| Fase | Actividad | Estado | Evidencia real de terminación |
|---|---|---|---|
| 1. Preparación | Auditar etiquetas, archivos y duplicados; fijar split sin fuga | **Completada** | `auditoria.json`, `split.csv` (`583779fb...`), `estadisticas.json`; 10 015 JPEG, 7 470 lesiones, 2 pares SHA-256 en `nv` y 0 fugas (`7 009 / 1 503 / 1 503`). El barrido $\mathrm{RMSE}<4.5$ en miniaturas $16\times 12$ (0 pares entre lesiones distintas) fue una verificación de auditoría de sesión sin artefacto independiente persistido. |
| 2. Entorno | Verificar GPU local y preparar paquete/cuaderno local-Colab | **Completada** | Acer Nitro AN515-45, NVIDIA GTX 1650 (4 GiB, driver 621.01), PyTorch 2.11.0+cu128 (`python/requirements-cuda.txt`), FP32; **25 pruebas automáticas** (13 pipeline + 2 integración + 10 runtime) + 4 de descarga. Cuaderno integrado de 22 celdas: esquema, ejecución local de inspección y hashes verificados; rama Colab simulada, sin ejecución acreditada en nube. ZIP con código/entregables/CSV de referencia local, sin imágenes/checkpoints/runs. |
| 3. Piloto | Medir viabilidad de lote y memoria por modelo | **Completada** | `configs/base.json` congelado con `image_size=224`, `batch_size=8`, `num_workers=4`, `seed=42`, FP32 (`amp=false`). La comprobación piloto comparativa `num_workers=0/4` fue una verificación de auditoría de sesión sin artefacto independiente persistido. |
| 4. Comparación | Entrenar las cinco arquitecturas (CNN y ViT) con el mismo protocolo | **Completada** | `runs/{resnet18,efficientnet_b0,mobilenet_v3_small,convnext_tiny,vit_b_16}_seed42/` con `run.json`, `history.csv`, `last.pt` y `best.pt`. Medianas activas FT sin suspensión (y prom. reloj total) / VRAM pico: **ResNet-18** (16 ép., `121.8 s/ép.` FT / `127.5 s/ép.` reloj, `434.2 MiB`), **EfficientNet-B0** (20 ép., `198.5` / `188.6 s/ép.`, `805.7 MiB`), **MobileNetV3-Small** (19 ép., `159.6` / `156.3 s/ép.`, **`211.8 MiB`**), **ConvNeXt-Tiny** (16 ép., `518.6 s/ép.` FT activo / `2 087.2 s/ép.` reloj por suspensión en ép. 2 y 3, `1 250.8 MiB`), **ViT-B/16** (20 ép., `603.9 s/ép.` FT activo / `1 017.0 s/ép.` reloj por suspensión en ép. 17, `2 042.2 MiB`). |
| 5. Validación | Elegir checkpoints sin mirar `test` | **Completada** | Selección por Macro F1 en `val`: **ViT-B/16** (**`0.7710`**, ép. 17; `min val_loss 0.4979` ép. 6, final `1.1356`), **ConvNeXt-Tiny** (`0.7643`, ép. 11; `min val_loss 0.3854` ép. 7, final `0.5688`), **EfficientNet-B0** (`0.7059`, ép. 19), **ResNet-18** (`0.6927`, ép. 11), **MobileNetV3-Small** (`0.6213`, ép. 14). |
| 6. Evaluación final | Test limpio, perturbaciones y mitigación espacial | **Completada** | **40 evaluaciones** en `runs/*/evaluacion/` (5 `val` + 35 `test`). Baseline mayoritaria `nv`: Acc `0.6687`, Macro F1 `0.1145`. En `clean` (Macro F1 / Bal. Acc. / AUC OVR / Rec. `mel` / TP-FP-FN): **ViT-B/16** (**0.7758** / 0.7658 / 0.9658 / 0.4881 / `82/32/86`), **ConvNeXt-Tiny** (0.7609 / **0.7699** / **0.9717** / **0.6726** / `113/122/55`), **ResNet-18** (0.6786 / 0.7174 / 0.9596 / 0.6012 / `101/92/67`), **EfficientNet-B0** (0.6778 / 0.7025 / 0.9587 / 0.6607 / `111/117/57`), **MobileNetV3-Small** (0.5700 / 0.5604 / 0.9407 / 0.4167 / `70/79/98`). En `noise_005`: ViT **0.6400**, ConvNeXt `0.4692`, MobileNet `0.3079`, ResNet `0.2710`, EffNet `0.1201` (TP `0`, FN `168`). Con `gaussian_1` sobre `noise_005`: ViT **0.6533** (`+0.0133`, `59/47/109`), ConvNeXt `0.5942` (`+0.1250`, `73/71/95`), ResNet `0.5104` (`+0.2394`, Rec. `mel` **0.6905**, `116/202/52`), EffNet `0.4518` (`+0.3317`, `21/12/147`), MobileNet `0.4505` (`+0.1426`, `40/19/128`). Con `median_3`: ViT **0.6590** (`+0.0190`), ConvNeXt `0.5279`, ResNet `0.4624` (`104/179/64`), EffNet `0.4383`, MobileNet `0.3804`. |
| 7. Eficiencia | Medir `forward()` `batch=1` y memoria en el mismo hardware | **Completada** | Mediana `forward()` `batch=1` FP32 en GTX 1650 (excluye E/S y filtrado en CPU) en `test_clean` y rango en las 7 evaluaciones: **ResNet-18** **`7.22 ms`** (6.86–9.46 ms; `3.4×` más rápida que EffNet y `3.9×` que ViT), **ConvNeXt-Tiny** `17.76 ms` (17.16–18.08 ms; **`1.58×`** más rápida que ViT), **MobileNetV3-Small** `22.40 ms` (15.26–22.40 ms), **EfficientNet-B0** `24.60 ms` (22.49–34.82 ms), **ViT-B/16** `28.00 ms` (27.98–28.22 ms). |
| 8. Artículo | Documentar metodología, 5 arquitecturas, bootstrap y figuras | **Completada** | Documentos LaTeX (`latex/main.pdf`, `latex/paper_ieee.pdf`, 18 figuras de resultados en `latex/img/`) actualizados y compilados; `README.md` y `PLAN_TRABAJO.md` sincronizados con las 40 evaluaciones verificadas. |
| 9. Exposición | Preparar presentación y guion de 10 minutos | **Completada** | Versión actualizada de 5 arquitecturas en `PRESENTACION_2026-12-20/` (`presentacion_grupo09_2026-12-20.pdf`, 11 diapositivas + `guion_exposicion_10min.md`). La carpeta `presentacion/` se conserva como versión previa de 3 CNN. |

## Veredicto comparativo equilibrado

- **ViT-B/16:** #1 global en `test_clean` (`Macro F1 0.7758`, `Acc 0.8483`, `Macro Prec. 0.7930`, `Prec. mel 0.7193`) y #1 frente a ruido (`noise_002: 0.7651`, `noise_005: 0.6400`, `blur_1: 0.7038`); menor sensibilidad limpia de melanoma (`0.4881`, `86 FN`), mayor VRAM (`2 042.2 MiB`) y mayor latencia (`28.00 ms`).
- **ConvNeXt-Tiny:** empate estadístico con ViT-B/16 ($\Delta = +0.014902$, IC95% `[-0.031666, +0.063902]`), #1 en `Bal. Acc.` (`0.7699`), `AUC OVR` (`0.9717`), `Recall mel` (`0.6726`, `AUC mel 0.9220`) y `blur_2` (`0.5734`), y **`1.58×` más rápido** que ViT-B/16 en inferencia `forward()` limpia (`17.76 ms` vs. `28.00 ms`).
- **ResNet-18:** menor latencia `forward()` (**`7.22 ms`**) y menor mediana activa de entrenamiento FT (`121.8 s/ép.`), empatando estadísticamente con EfficientNet-B0 ($\Delta = +0.000843$).
- **MobileNetV3-Small:** menor VRAM pico (**`211.8 MiB`**) y menor tamaño (`1.53M` parámetros).
- **EfficientNet-B0:** buen `Recall mel` limpio (`0.6607`), pero colapso severo en `noise_005` (`Macro F1 0.1201`, `Recall mel 0.0000`).

## Reparto de responsabilidades del Grupo N. 9

- **Choquenaira Quispe, Noe Franklin (133962):** integración del código, entorno CUDA local, entrenamiento en GTX 1650 y Bloque 1 de exposición (`0:00 – 3:20`).
- **Porroa Sivana, Yeni Ruth (120893):** auditoría SHA-256 de datos, protocolo experimental, revisión de tablas/figuras y Bloque 2 de exposición (`3:20 – 6:40`).
- **Colque Galindo, Jean Franco (193109):** consolidación experimental, evaluación de robustez/mitigación, análisis de eficiencia GPU y Bloque 3 de exposición (`6:40 – 10:00`).
- Los tres integrantes dominan split, las cinco arquitecturas (CNN y ViT), métricas, bootstrap, análisis de latencia, mitigación espacial y limitaciones del estudio.

## Controles metodológicos cumplidos

1. Se mantuvo exactamente el mismo split (`split_sha256: 583779fb75f28758f49b555898d1a7b50fc466574e63dc207c61e644f944ba39`) para las cinco arquitecturas.
2. Se mantuvo idéntica política de preprocesamiento (`letterbox` $224\times 224$) y aumento determinista por `(seed, época, image_id)` solo en `train`.
3. Se registró el preentrenamiento `IMAGENET1K_V1`, las 2 épocas de cabeza (congelando `BatchNorm` en las CNN que lo emplean; `ConvNeXt-Tiny` y `ViT-B/16` usan `LayerNorm` sin estadísticas acumuladas) y el ajuste fino hasta 18 épocas.
4. No se seleccionó modelo ni intensidad de ruido mirando `test`; `--confirmar-test` se ejecutó tras congelar `best.pt`.
5. Los pesos de clase se calcularon exclusivamente sobre `train` (`7 009` muestras) sin combinarlos con sobremuestreo en disco.
6. La receta común (`configs/base.json`) garantizó equidad comparativa bajo presupuesto fijo en 4 GiB VRAM.
7. Todas las latencias de cómputo (`forward()` `batch=1`, excluyendo lectura E/S y filtrado en CPU) se midieron en FP32 (10 warmup + 50 pasadas CUDA sincronizadas) en la misma GTX 1650.
8. Los tiempos de entrenamiento afectados por suspensión de Windows (`convnext_tiny` ép. 2 y 3; `vit_b_16` ép. 17) se reportan explícitamente junto con sus medianas activas FT sin suspensión (`518.6 s/ép.` y `603.9 s/ép.`).
9. El alcance principal (semilla 42, 40 evaluaciones: 5 `val` + 35 `test` con cinco condiciones base y mitigación determinista `median_3` / `gaussian_1` sobre `noise_005`) quedó completado; repeticiones multisemilla (`3–5 semillas`) y ablaciones de calibración quedan como trabajo futuro opcional.
10. Los resultados y conclusiones se ciñen estrictamente a métricas verificadas, declarando el carácter estrictamente académico y no clínico del estudio.
