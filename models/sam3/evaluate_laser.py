"""Chargement des données, inférence SAM et sauvegarde des résultats.

Les calculs sont délégués à laser_metrics.py.
Le détecteur est fourni par le script appelant : il n'est pas chargé ici.

Exports
-------
images.csv       : informations de chaque image et paramètres du laser.
per_image.csv    : résultats par image et prompt, avec classes support.
by_prompt.csv    : effectifs, moyennes et écarts-types par prompt.
by_class.csv     : mêmes statistiques par prompt et classe support.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from math import ceil

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from models.sam3.laser_metrics import LaserMetrics, instance_records, INSTANCE_COLUMNS


def write_csv(frame, path):
    """Sauvegarde un tableau, en encodant explicitement les listes en JSON.

    Le tableau d'origine n'est pas modifié : les classes restent des listes
    en mémoire pour les regroupements statistiques.
    """
    frame = frame.copy()

    def serialize(value):
        if isinstance(value, (list, dict)):
            return json.dumps(value, ensure_ascii=False)
        return value

    for column in frame:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(serialize)

    frame.to_csv(path, index=False)


def subplot_filename(sample_id):
    """Construit un nom plat à partir du chemin relatif de l'échantillon.

    Exemple :
        city/image_001 -> city__image_001.png

    Le fichier source s'appelant toujours laser.png, son nom seul
    ne permet pas de distinguer les échantillons.
    """
    parts = Path(sample_id).parts

    if not parts:
        raise ValueError("sample_id ne doit pas être vide.")

    # Double les underscores existants pour limiter les ambiguïtés
    # entre un séparateur de dossiers et le nom d'un dossier.
    encoded = [part.replace("_", "_u") for part in parts]
    return "__".join(encoded) + ".png"


def save_prediction_subplot(image_path, panels, output, sample_id):
    """Sauvegarde l'image originale et l'union des masques par prompt.

    panels contient des tuples :
        (nom_du_prompt, masque_fusionne, nombre_de_predictions)

    Aucun masque individuel ni sous-dossier par échantillon n'est créé.
    """
    with Image.open(image_path) as source:
        original = np.asarray(source.convert("RGB")).copy()

    n_panels = 1 + len(panels)
    n_columns = min(3, n_panels)
    n_rows = ceil(n_panels / n_columns)

    figure = Figure(
        figsize=(6 * n_columns, 3.8 * n_rows),
        constrained_layout=True,
    )
    FigureCanvasAgg(figure)

    axes = figure.subplots(
        n_rows,
        n_columns,
        squeeze=False,
    ).ravel()

    axes[0].imshow(original)
    axes[0].set_title("Image originale avec laser", fontsize=12)

    for axis, (prompt, mask, n_predictions) in zip(axes[1:], panels):
        if torch.is_tensor(mask):
            mask = mask.detach().cpu().numpy()

        mask = np.asarray(mask, dtype=bool)

        if mask.ndim != 2:
            raise ValueError(
                f"{prompt!r} : un masque fusionné 2D est attendu, "
                f"reçu {mask.shape}."
            )

        axis.imshow(
            mask,
            cmap="gray",
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )

        label = "prédiction" if n_predictions == 1 else "prédictions"
        axis.set_title(
            f"{prompt} — {n_predictions} {label}",
            fontsize=12,
            wrap=True,
        )

    for axis in axes:
        axis.axis("off")

    relative_sample = Path(sample_id)

    destination = (
            Path(output)
            / "masks"
            / relative_sample.parent
            / f"{relative_sample.name}.png"
    )

    destination.parent.mkdir(parents=True, exist_ok=True)

    try:
        figure.savefig(
            destination,
            dpi=150,
            facecolor="white",
        )
    finally:
        figure.clear()


def evaluate(config, detector, loader):
    """Exécute l'évaluation et retourne le tableau des prédictions.

    Le loader vient de build_eval_dataloader() : chaque lot est une liste de
    tuples (image CHW [0,1], cible binaire (H, W), info).

    Configuration attendue
    ----------------------
    output, prompts, metrics, save_masks.

    Le détecteur doit exposer predict(image_tensor, prompt=...).
    La confiance est réglée dans le détecteur, pas dans cette fonction.
    """
    output = Path(config.output)

    if not config.prompts or len(set(config.prompts)) != len(config.prompts):
        raise ValueError("La liste de prompts doit être non vide, sans doublons.")

    output.mkdir(parents=True, exist_ok=True)

    total = len(loader.dataset)
    
    # Logique de reprise
    images_meta_path = output / "images_metadata.csv"
    per_image_path = output / "per_image.csv"
    instances_path = output / "per_instance.csv"
    map_state_path = output / "map_state.pt"

    done_samples = set()
    
    if per_image_path.exists():
        print(f"[Reprise] Lecture des résultats existants dans {per_image_path}...")
        df_pred = pd.read_csv(per_image_path)
        if not df_pred.empty:
            done_samples = set(df_pred["sample_id"].unique())
            prediction_rows = df_pred.to_dict("records")
            
            image_rows = pd.read_csv(images_meta_path).to_dict("records") if images_meta_path.exists() else []
            instance_rows = pd.read_csv(instances_path).to_dict("records") if instances_path.exists() else []
            
            print(f"[Reprise] {len(done_samples)} images déjà traitées seront ignorées.")
        else:
            prediction_rows = []
            image_rows = []
            instance_rows = []
    else:
        prediction_rows = []
        image_rows = []
        instance_rows = []

    metrics = LaserMetrics(config.metrics)
    
    # Restauration de l'état interne de la mAP
    if map_state_path.exists():
        print(f"[Reprise] Restauration de l'état de la mAP depuis {map_state_path}...")
        metrics.load_map_state(map_state_path)

    index = 0

    for batch in loader:
        for image, target, info in batch:
            index += 1
            sample_id = info["sample_id"]

            if sample_id in done_samples:
                if index % 10 == 0:
                    print(f"[{index}/{total}] {sample_id} déjà traité, skip.")
                continue

            # Le chemin sert uniquement à la figure, pas à images.csv.
            image_path = Path(info.pop("image_path"))
            image_rows.append(info)

            panels = []

            for prompt in config.prompts:
                result = detector.predict(image, prompt=prompt)

                values, mask = metrics.update(
                    result,
                    target,
                    prompt,
                    info["support_classes"],
                )

                n_predictions = len(result["scores"])

                records = instance_records(
                    result,
                    target,
                    info["sample_id"],
                    prompt,
                    info["support_classes"],
                )
                instance_rows.extend(records)
                top = records[0] if records else None  # rang 1 : meilleur score

                prediction_rows.append({
                    "sample_id": info["sample_id"],
                    "prompt": prompt,
                    "support_classes": info["support_classes"],
                    "n_predictions": n_predictions,
                    "n_above_threshold": result.get("n_above_threshold", n_predictions),
                    "gt_pixels": info["gt_pixels"],
                    "top_score": top["score"] if top else float("nan"),
                    "centroid_distance_px": (
                        top["centroid_distance_px"] if top else float("nan")
                    ),
                    "centroid_distance_norm": (
                        top["centroid_distance_norm"] if top else float("nan")
                    ),
                    **values,
                })

                if config.save_masks:
                    # Copie indépendante : seul le masque fusionné est conservé.
                    if torch.is_tensor(mask):
                        display_mask = mask.detach().cpu().numpy().astype(bool, copy=True)
                    else:
                        display_mask = np.array(mask, dtype=bool, copy=True)

                    panels.append((str(prompt), display_mask, n_predictions))

                description = ", ".join(
                    f"{name}={value:.3f}" for name, value in values.items()
                )
                print(f"[{index}/{total}] {prompt} : {description}")

            # Une seule figure par image, une fois tous les prompts traités.
            if config.save_masks:
                save_prediction_subplot(
                    image_path=image_path,
                    panels=panels,
                    output=output,
                    sample_id=info["sample_id"],
                )

            # Checkpoint après chaque image complète.
            # Ne permet pas la reprise des états internes de la mAP.
            write_csv(pd.DataFrame(image_rows), output / "images_metadata.csv")
            write_csv(pd.DataFrame(prediction_rows), output / "per_image.csv")
            write_csv(pd.DataFrame(instance_rows, columns=INSTANCE_COLUMNS), output / "per_instance.csv")
            
            # Sauvegarde de l'état de la mAP
            metrics.save_map_state(map_state_path)

    predictions = pd.DataFrame(prediction_rows)
    tables = metrics.tables(predictions)

    for name, table in tables.items():
        write_csv(table, output / f"{name}.csv")

    # Nettoyage du fichier temporaire
    if map_state_path.exists():
        map_state_path.unlink()
        print("Fichier d'état de la mAP nettoyé.")

    return predictions