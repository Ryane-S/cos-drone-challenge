# Challenge COS - Autoguidage laser d'un drone autonome

Projet de fin d'études de la VAP HTI - Télécom SudParis.

Ce projet porte sur l'autoguidage laser d'un drone autonome. Il couvre le fine-tuning
et l'inférence sur des architectures de segmentation d'images, dans le cadre d'un
challenge académique.

## Installation

### 1. Installer `uv`

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Linux / macOS**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Cloner le dépôt

```bash
git clone https://github.com/Ryane-S/cos-drone-challenge.git
```

### 3. Installer les dépendances

La commande suivante crée automatiquement un environnement virtuel et installe les dépendances spécifiées dans `pyproject.toml` et `uv.lock`.

```bash
cd cos-drone-challenge
uv sync
```

## Installation du dataset CityScapes

Pour lancer le téléchargement du dataset, exécuter les commandes suivantes à la racine du projet :
```bash
uv run csDownload -d data/cityscapes gtFine_trainvaltest.zip
uv run csDownload -d data/cityscapes leftImg8bit_trainvaltest.zip
```

Exporter le chemin du dataset :
```bash
export CITYSCAPES_DATASET="chemin_vers_cityscapes"
```

Puis, exécuter le script de préparation des masques binaires :
```bash
csCreateTrainIdLabelImgs
```

Enfin, lancer le script de génération du dataset synthétique :
```bash
uv run preprocessing/synthetic_dataset_generation/generate_cityscapes_synthetic_dataset.py
```

Le dataset synthétique sera alors disponible dans `data/cityscapes/laser`. Chaque split contient une arborescence reproduisant les dossiers par ville, et chaque image possède son propre dossier dédié. L'organisation se présente comme suit :

```text
data/cityscapes/laser/
└── {split}/                  # train, val ou test
    └── {ville}/              # ex: aachen, frankfurt, munster...
        └── {nom_image}/      # ex: aachen_000000_000019
            ├── original.png           # Image de base (sans laser)
            ├── laser.png              # Image avec le laser synthétique incrusté
            ├── original_mask.png      # Masque de segmentation d'origine (19 classes)
            ├── laser_mask.png         # Masque 19 classes avec le laser ajouté (classe 19)
            ├── laser_mask_alone.png   # Masque binaire du laser (0 = fond, 255 = laser)
            ├── class.txt              # Classe(s) fusionnée(s) présente(s) sous le laser
            └── metadata.json          # Paramètres de génération (seed, coordonnées du contour, intensité...)
```

## Lancement script de prédiction

Pour lancer la prédiction il est essentiel de se prémunir d'un **token Sam3**. Pour cela il est nécessaire :
1. D'obtenir l'autorisation d'accès au modèle sam3 sur [HuggingFace](https://huggingface.co/facebook/sam3).
2. D'accéder à ses tokens via [Access Tokens](https://huggingface.co/settings/tokens) puis en générer un.
3. De saisir le token dans le fichier `sam3_token` à la racine du dépôt ou via la commande suivante :

```bash
echo "[VOTRE_TOKEN]" > ./sam3_token
```

Il ne reste plus qu'à exécuter le script `sam_3_predictor.py` via la commande :

```bash
uv run python -m models.sam3.sam_3_predictor
```
