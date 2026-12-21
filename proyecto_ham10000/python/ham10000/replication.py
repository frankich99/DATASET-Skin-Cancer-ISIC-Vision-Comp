"""Verifica el experimento publicado y estima incertidumbre sin inferencia nueva."""

from collections import Counter
from pathlib import Path
from math import isclose

import numpy as np

from . import CLASES, MODELOS
from .artifacts import verificar_evaluacion
from .data import CONDITIONS, MITIGATIONS
from .io import guardar_json, leer_csv, sha256
from .metrics import calcular


def bootstrap_pareado(left, right, replicas=10_000, seed=42):
    """Remuestrea grupos completos compartidos, con Macro F1 calculado por imagen."""
    left = {r["image_id"]: r for r in left}
    right = {r["image_id"]: r for r in right}
    if not left or left.keys() != right.keys() or replicas < 1:
        raise ValueError("Se requieren predicciones pareadas y al menos una réplica.")
    group_ids = sorted({r["group_id"] for r in left.values()})
    groups = {group_id: i for i, group_id in enumerate(group_ids)}
    labels = {c: i for i, c in enumerate(CLASES)}
    k, n = len(labels), len(groups)
    counts = np.zeros((2, n, k, k), dtype=np.float64)
    for image_id, a in left.items():
        b = right[image_id]
        if (a["group_id"], a["truth"]) != (b["group_id"], b["truth"]):
            raise ValueError(f"Grupo o etiqueta incompatible para {image_id}.")
        group, truth = groups[a["group_id"]], labels[a["truth"]]
        for model, row in enumerate((a, b)):
            counts[model, group, truth, labels[row["prediction"]]] += 1

    def macro_f1(matrices):
        tp = np.diagonal(matrices, axis1=-2, axis2=-1)
        denominator = matrices.sum(axis=-1) + matrices.sum(axis=-2)
        return np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator != 0).mean(axis=-1)

    point = macro_f1(counts.sum(axis=1))
    rng = np.random.default_rng(seed)
    differences = np.empty(replicas)
    flattened = counts.transpose(1, 0, 2, 3).reshape(n, -1)
    proportions = np.full(n, 1 / n)
    for start in range(0, replicas, 256):
        stop = min(start + 256, replicas)
        weights = rng.multinomial(n, proportions, size=stop - start)
        paired = macro_f1((weights @ flattened).reshape(-1, 2, k, k))
        differences[start:stop] = paired[:, 0] - paired[:, 1]
    return {"groups": n, "replicates": replicas, "bootstrap_seed": seed,
            "delta_macro_f1": float(point[0] - point[1]),
            "ci95_percentile": np.quantile(differences, [0.025, 0.975]).tolist()}


def auditar_resultados(runs, split_path, output, seed=42, replicas=10_000, bootstrap_seed=42,
                      evaluation_subdir="evaluacion"):
    """Comprueba todas las evaluaciones del protocolo (8 por modelo) y los hashes de los checkpoints."""
    split_sha = sha256(split_path)
    rows = leer_csv(split_path)
    scenarios = [("val", "clean", "none")]
    scenarios += [("test", condition, "none") for condition in CONDITIONS]
    scenarios += [("test", "noise_005", m) for m in MITIGATIONS if m != "none"]
    clean, evaluated = {}, []
    for model in MODELOS:
        run = Path(runs) / f"{model}_seed{seed}"
        checkpoint_sha = sha256(run / "best.pt")
        for split, condition, mitigation in scenarios:
            suffix = "" if mitigation == "none" else f"_{mitigation}"
            target = run / evaluation_subdir / f"{split}_{condition}{suffix}"
            recorded = verificar_evaluacion(target, checkpoint_sha, split_sha, split, condition, mitigation, rows)
            if (recorded["model"], recorded["seed"]) != (model, seed):
                raise ValueError(f"Modelo o semilla incompatible: {target}")
            pred_file = target / "predictions.csv"
            predictions = leer_csv(pred_file)
            y = [CLASES.index(r["truth"]) for r in predictions]
            p = [[float(r[f"p_{c}"]) for c in CLASES] for r in predictions]
            calculated = calcular(y, p)
            for metric, value in calculated.items():
                saved = recorded.get(metric)
                equal = (saved is not None and isclose(value, saved, rel_tol=0, abs_tol=1e-12)
                         if isinstance(value, float) else value == saved)
                if not equal:
                    raise ValueError(f"Métrica {metric} incompatible con {pred_file}.")
            if split == "test" and condition == "clean" and mitigation == "none":
                clean[model] = predictions
            mel = CLASES.index("mel")
            matrix = np.array(calculated["confusion_matrix"])
            evaluated.append(dict(model=model, split=split, condition=condition, mitigation=mitigation,
                                  n=len(y), predictions_sha256=sha256(pred_file),
                                  checkpoint_sha256=checkpoint_sha, macro_f1=calculated["macro_f1"],
                                  melanoma_recall=calculated["melanoma_recall"],
                                  melanoma_precision=calculated["classification_report"]["mel"]["precision"],
                                  melanoma_fp=int(matrix[:, mel].sum() - matrix[mel, mel])))

    train_counts = Counter(r["dx"] for r in rows if r["split"] == "train")
    majority = train_counts.most_common(1)[0][0]
    test = [r for r in rows if r["split"] == "test"]
    one_hot = np.tile(np.eye(len(CLASES))[CLASES.index(majority)], (len(test), 1))
    baseline = calcular([CLASES.index(r["dx"]) for r in test], one_hot)
    pairs = [
        ("resnet18", "efficientnet_b0"),
        ("convnext_tiny", "resnet18"),
        ("vit_b_16", "resnet18"),
        ("vit_b_16", "convnext_tiny"),
        ("convnext_tiny", "efficientnet_b0"),
        ("vit_b_16", "efficientnet_b0"),
    ]
    bootstrap_comparisons = [
        dict(left=left, right=right, **bootstrap_pareado(clean[left], clean[right], replicas, bootstrap_seed))
        for left, right in pairs
        if left in clean and right in clean
    ]
    ranked = sorted(clean.keys(), key=lambda m: next(
        e["macro_f1"] for e in evaluated
        if e["model"] == m and e["split"] == "test" and e["condition"] == "clean" and e["mitigation"] == "none"
    ), reverse=True)
    primary = (
        dict(left=ranked[0], right=ranked[1], **bootstrap_pareado(clean[ranked[0]], clean[ranked[1]], replicas, bootstrap_seed))
        if len(ranked) >= 2 else bootstrap_comparisons[0]
    )
    legacy_pair = next((c for c in bootstrap_comparisons if c["left"] == "resnet18" and c["right"] == "efficientnet_b0"), primary)
    report = dict(split_sha256=split_sha, training_seed=seed, evaluations_verified=len(evaluated),
                  models=list(MODELOS),
                  baseline_mayoritaria=dict(prediction=majority, accuracy=baseline["accuracy"],
                                            macro_f1=baseline["macro_f1"]),
                  bootstrap=legacy_pair,
                  bootstrap_top2=primary,
                  bootstrap_comparisons=bootstrap_comparisons,
                  evaluations=evaluated)
    guardar_json(output, report)
    return report
