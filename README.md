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

## Données

Le pipeline part du dataset HuggingFace [`SII-WANGZJ/Polymarket_data`](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data).

Il faut d'abord un token HuggingFace gratuit (type « Read », sur <https://huggingface.co/settings/tokens>),
sinon HuggingFace limite les téléchargements (erreur HTTP 429) :

```bash
uv run hf auth login     # colle le token ; il est enregistré hors du repo
```

```bash
uv run python -m polymarket_ml.ingestion          # échantillon : un mois (SAMPLE_MONTH dans config.py)
uv run python -m polymarket_ml.ingestion --full   # tous les marchés
uv run python -m polymarket_ml.ingestion --force  # recalcule les fichiers déjà produits
```

La première exécution télécharge `markets.parquet` (0,5 Go) et `quant.parquet` (45 Go) dans `data/raw/`
(environ 40 min à 20 Mo/s ; prévoir 70 Go libres avec les catégories), puis télécharge les catégories des marchés depuis
[`TimeSeventeen/Polymarket-v1`](https://huggingface.co/datasets/TimeSeventeen/Polymarket-v1)
(17 Go dans `data/raw/timeseventeen/`, environ 15 min, résumés dans `data/raw/categories.parquet`). Le script filtre ensuite les marchés OUI/NON résolus et
extrait leurs transactions avec DuckDB, sans charger le gros fichier en mémoire :

- `data/markets_filtered.parquet` : une ligne par marché, avec sa catégorie et la cible `y` (1 si le OUI a gagné) ;
- `data/trades_filtered.parquet` : les transactions de ces marchés, prix du point de vue du OUI.

Ensuite, la table du modèle (une ligne par marché, photographié 7 jours avant sa date de fin prévue) :

```bash
uv run python -m polymarket_ml.snapshots          # échantillon
uv run python -m polymarket_ml.snapshots --full   # tous les marchés (~1 min)
```

Sortie : `data/processed/dataset.parquet`, colonnes décrites dans `AGENTS.md` (contrat de la table d'instantanés).

Exploration des données (`figures/eda.pdf`) : ouvrir `notebooks/eda.ipynb` avec `uv run jupyter lab`.

Courbes de calibration du marché brut (question 1), globale puis par volume des 7 jours avant
l'instantané, par catégorie (instantanés avant le 2026-04-28) et par type de marché :

```bash
uv run python -m polymarket_ml.calibration --full
# figures/calibration_global.pdf, calibration_volume.pdf, calibration_category.pdf,
# calibration_market_type.pdf
```

Découpage walk-forward mensuel (affiche la taille de chaque pli ; utilise le jeu complet) :

```bash
uv run python -m polymarket_ml.walk_forward
```

Les modèles et le backtest gardent seulement les marchés avec un écart estimé et au moins 1 000 $ échangés
dans les 7 jours avant l'instantané (`MIN_RECENT_VOLUME_USD`). Les résultats globaux des commandes suivantes
sont donnés deux fois, avec et sans septembre 2026 (`ATYPICAL_TEST_MONTH`), un mois rempli de marchés de tennis
dont l'instantané tombe au début du match.

Référence à battre : Brier et log-loss du prix brut sur chaque mois de test, puis sur tous les mois :

```bash
uv run python -m polymarket_ml.metrics
```

Modèles comparés au marché mois par mois (Brier, log-loss) : régression logistique sur le prix seul
(recalibration du marché), régression logistique sur toutes les variables (#24), k plus proches voisins
(#25) et perceptron multicouche (#26). C et k sont choisis chaque mois sur la validation et affichés dans la colonne `params`.
Le dernier tableau compare tous les modèles au prix brut du marché (#28) (moins d'une minute). Les modèles sont listés dans `MODELS`
(`models.py`) ; backtest et sensibilité tournent pour chacun :

```bash
uv run python -m polymarket_ml.models
```

Frais réels (#61), à télécharger une fois avant le backtest : le type de frais de chaque marché vient de l'API Gamma
de Polymarket (environ 160 appels, gardés dans `data/raw/market_fee_types.parquet`) ; les taux officiels sont dans
`config.py` :

```bash
uv run python -m polymarket_ml.fees
```

Backtest de chaque modèle sur les mois de test (acheter OUI, acheter NON ou ne rien faire,
Kelly fractionnel, capital immobilisé jusqu'à la fermeture), comparé à deux références naïves (toujours le
favori, toujours le longshot). Deux tableaux (#60) :

- résultat principal, à mise fixe (`FIXED_STAKE_USD` par pari, gains non réinvestis), avant et après coûts
  (demi-écart + frais) : rendement par dollar misé, nombre de paris, part de paris gagnants, gain total ;
- capital composé (Kelly, 1 % du capital par pari pour les références), après coûts seulement : capital final,
  rendement total et annualisé, Sharpe, perte maximale. Sharpe et rendement annualisé affichent « — » pour une
  stratégie ruinée (capital passé sous `RUINED_CAPITAL_SHARE` du capital initial).

Écrit `figures/backtest_capital.pdf` (environ une minute). Frais, seuil, mises et capital initial sont dans `config.py` :

```bash
uv run python -m polymarket_ml.backtest
```

Sensibilité au seuil et à l'écart (#36), pour chaque modèle. Pour chaque mois de test, le seuil de pari est choisi sur le mois de
validation précédent (marchés déjà fermés au début du mois de test seulement ; « ne pas parier » est un
choix possible). Affiche les seuils choisis par mois, les résultats pour chaque seuil fixe (avant et après
coûts) et pour chaque hypothèse d'écart (mêmes paris, décidés avec l'écart estimé ; seul le prix payé change), à mise fixe,
puis le capital composé après coûts ; écrit `figures/sensitivity.pdf` (environ une minute) :

```bash
uv run python -m polymarket_ml.sensitivity
```

Importance des variables et résultats par catégorie (#37) ; écrit `figures/feature_importance.pdf` et
`figures/category_gap.pdf` (environ une minute) :

```bash
uv run python -m polymarket_ml.analysis
```

Les conclusions du projet, avec les chiffres à citer, sont dans `docs/conclusion.md`.

Les critères de filtrage sont décrits dans `AGENTS.md` (section Données) et paramétrés dans
`src/polymarket_ml/config.py`.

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
├── docs/
├── figures/           # graphiques générés
├── notebooks/         # exploration des données
├── src/polymarket_ml/ # code du package
├── tests/             # tests pytest
├── AGENTS.md          # règles et contexte pour les agents IA (CLAUDE.md y renvoie)
├── pyproject.toml     # métadonnées et dépendances
└── uv.lock            # versions exactes (à commiter)
```
