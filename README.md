# PredictionMarketML

**Quand la machine bat les foules : exploiter les biais de calibration des marchés de prédiction.**
Projet de session en apprentissage automatique.

Sur Polymarket, le prix d'un contrat OUI (entre 0 et 1 $) se lit comme la probabilité que le marché donne à
l'événement. Nous vérifions si ces prix sont bien calibrés une semaine avant la fermeture, notamment s'il existe
un biais favori/longshot. Nous testons ensuite si des modèles qui corrigent ces probabilités (régression
logistique, k-PPV, perceptron multicouche) mènent à une stratégie de pari rentable en simulation, une fois les
coûts de transaction déduits.

## Prérequis

- [uv](https://docs.astral.sh/uv/) (gestionnaire de projet Python). Pas besoin d'installer Python à part : uv installe la bonne version (3.13) tout seul.

Installer uv :

```bash
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Rouvre ton terminal après l'installation, puis vérifie avec `uv --version`.

## Installation

```bash
git clone https://github.com/CharloRed4/PredictionMarketML.git
cd PredictionMarketML
uv sync
```

`uv sync` crée un environnement virtuel `.venv/` et y installe exactement les versions figées dans `uv.lock`. Tout le monde a donc les mêmes dépendances.

## Utilisation

Lancer une commande dans l'environnement du projet :

```bash
uv run python mon_script.py
uv run polymarket-ml        # point d'entrée du package (src/polymarket_ml)
uv run jupyter lab          # notebooks
uv run ruff check .         # lint
uv run ruff format .        # formatage
```

Dans VS Code, choisis l'interpréteur `.venv` (`Ctrl+Shift+P` → *Python: Select Interpreter*) pour que les notebooks et l'autocomplétion utilisent le bon environnement.

## Ajouter / retirer une dépendance

```bash
uv add scikit-learn       # ajoute au pyproject.toml + met à jour uv.lock
uv remove scikit-learn
```

**Ne pas utiliser `pip install`** : ça installe dans le venv sans mettre à jour `pyproject.toml` ni `uv.lock`, et les autres n'auront pas le paquet. Commitez toujours `pyproject.toml` **et** `uv.lock` ensemble.

Après un `git pull` qui modifie les dépendances, relancez `uv sync`.

## Structure

```txt
.
├── data/              # données brutes / intermédiaires (non versionnées)
├── docs/              # proposition de projet
├── figures/           # graphiques générés
├── src/polymarket_ml/ # code du package
├── AGENTS.md          # règles et contexte pour les agents IA (CLAUDE.md y renvoie)
├── pyproject.toml     # métadonnées et dépendances
└── uv.lock            # versions exactes (à commiter)
```
