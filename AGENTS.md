# AGENTS.md

Référence pour tout agent qui travaille sur ce repo. À relire à chaque session.
Langue du projet : français (code et identifiants en anglais).

## Aperçu

Projet de session en apprentissage automatique:
« Quand la machine bat les foules : exploiter les biais de calibration des marchés de prédiction ».

- Un contrat OUI Polymarket paie 1 $ si l'événement arrive, 0 $ sinon : son prix ∈ [0,1] est la probabilité du marché.
- Question 1 : ces prix sont-ils calibrés une semaine avant la fermeture ? Biais favori/longshot (longshots surévalués, favoris sous-évalués) ?
- Question 2 : un modèle qui corrige ces probabilités mène-t-il à une stratégie de pari rentable en simulation, **après coûts de transaction** ?
- Un résultat négatif bien analysé est une conclusion valable. Ne jamais forcer un résultat positif.

## État du repo (vérifié le 2026-12-06)

Existe réellement :

```txt
.
├── pyproject.toml            # package polymarket-ml, build uv_build, requires-python >=3.13
├── uv.lock                   # versions figées, à commiter avec pyproject.toml
├── .python-version           # 3.13
├── README.md                 # installation uv, commandes d'ingestion des données
├── data/.gitkeep             # data/* ignoré par git (contenu : voir section Données)
├── figures/.gitkeep
├── docs/proposition-projet.md   # proposition de projet
├── docs/conclusion.md        # conclusions et chiffres à citer sur l'affiche
├── notebooks/eda.ipynb       # exploration des marchés filtrés → figures/eda.pdf (sans sorties enregistrées)
├── AGENTS.md                 # ce fichier ; CLAUDE.md contient seulement @AGENTS.md
├── src/polymarket_ml/__init__.py   # seulement main() qui affiche « Hello »
├── src/polymarket_ml/config.py     # chemins et paramètres du pipeline (module partagé)
├── src/polymarket_ml/ingestion.py  # téléchargement + filtrage des marchés + extraction des transactions
├── src/polymarket_ml/snapshots.py  # instantanés + variables → data/processed/dataset.parquet
├── src/polymarket_ml/calibration.py  # calibration du marché brut : globale, par volume, catégorie, type (IC bootstrap)
├── src/polymarket_ml/plotting.py   # style commun des figures (module partagé), sauvegarde PDF dans figures/
├── src/polymarket_ml/walk_forward.py  # filtre de liquidité, plis mensuels (train / validation M−1 / test M), périodes avec/sans 2026-09
├── src/polymarket_ml/metrics.py    # Brier, log-loss, référence du marché brut ; métriques financières du backtest
├── src/polymarket_ml/models.py     # MODELS : logistique prix seul, toutes variables, k-PPV, PMC (réglés sur la validation)
├── src/polymarket_ml/backtest.py   # décision avec rejet, Kelly, simulateur de capital, références, courbes (chaque modèle)
├── src/polymarket_ml/sensitivity.py  # seuil choisi par mois sur la validation ; sensibilité au seuil et à l'écart
├── src/polymarket_ml/fees.py       # type de frais par marché (API Gamma, en cache) → taux de frais
├── src/polymarket_ml/analysis.py   # importance par permutation ; écart au marché et rendement par catégorie
├── tests/test_ingestion.py         # calcul de y depuis outcome_prices
├── tests/test_snapshots.py         # anti-fuite des instantanés
├── tests/test_calibration.py       # table de calibration, bootstrap par événement, découpages par groupe
├── tests/test_walk_forward.py      # événements non coupés, entraînement sur marchés déjà résolus
├── tests/test_metrics.py           # Brier, log-loss et métriques financières calculés à la main
├── tests/test_models.py            # anti-fuite (test, validation non fermée) ; catégorie inconnue au test
├── tests/test_backtest.py          # prix d'achat, décision, Kelly, capital, références à la main ; anti-fuite
├── tests/test_fees.py              # frais nuls avant le 2026-03-30 ; marché absent du cache
├── tests/test_analysis.py          # importance et écart de Brier calculés à la main
├── tests/test_sensitivity.py       # choix du seuil sur la validation ; marchés pas encore fermés exclus
└── poster/affiche.pptx, affiche.pdf  # affiche A1 portrait (594 × 841 mm), modifiée à la main dans PowerPoint ; PDF exporté
```

Vérifier qu'un élément existe avant de l'utiliser.

Dépendances installées : duckdb, huggingface-hub, pandas, pyarrow, requests, matplotlib, tqdm, jupyter, scikit-learn.
Dev (groupe `dev`) : ruff, pytest.
**Pas de PyTorch** (décision d'équipe) : le PMC se fait avec `sklearn.neural_network.MLPClassifier`, dans un
`Pipeline` comme les autres modèles. Ne pas ajouter PyTorch sans accord de l'équipe.

## Commandes

Vérifiées :

```bash
uv sync                       # crée .venv/ selon uv.lock
uv run polymarket-ml          # point d'entrée (placeholder pour l'instant)
uv run python <script.py>
uv add <paquet>               # jamais pip install ; commiter pyproject.toml + uv.lock ensemble
uv run ruff check .           # lint
uv run ruff format .          # formatage
uv run pytest                 # tests
uv run python -m polymarket_ml.ingestion          # échantillon (mois SAMPLE_MONTH de config.py)
uv run python -m polymarket_ml.ingestion --full   # tous les marchés
uv run python -m polymarket_ml.snapshots          # table du modèle (échantillon ; --full pour tout)
uv run python -m polymarket_ml.calibration --full # figures/calibration_{global,volume,category,market_type}.pdf
uv run python -m polymarket_ml.walk_forward       # taille des plis walk-forward (jeu complet)
uv run python -m polymarket_ml.metrics            # Brier et log-loss du marché brut par mois de test
uv run python -m polymarket_ml.models             # chaque modèle de MODELS vs marché, par mois de test
uv run python -m polymarket_ml.fees               # types de frais (API Gamma, une fois) ; requis par les trois suivantes
uv run python -m polymarket_ml.backtest           # backtest + références, avant/après coûts ; figures/backtest_capital.pdf
uv run python -m polymarket_ml.sensitivity        # seuil choisi sur la validation, sensibilité ; figures/sensitivity.pdf
uv run python -m polymarket_ml.analysis           # figures/feature_importance.pdf et category_gap.pdf
# --force : recalcule les sorties existantes
```

Installée mais pas testée ici : `uv run jupyter lab`.

À compléter quand ça existera : construction des instantanés,
entraînement, backtest, génération des figures. Chaque nouvelle étape doit avoir une commande
documentée ici et dans le README (la reproductibilité depuis le README est évaluée).

## Données

**Ne pas inventer de schéma, de colonnes ni de critères de filtrage** : demander à l'équipe.

- Source principale : `SII-WANGZJ/Polymarket_data` sur HuggingFace (version du 2026-10-05, données jusqu'au
  2026-10-04 23:59:59 UTC). Schéma complet dans le README du dataset. Deux fichiers utilisés, téléchargés dans
  `data/raw/` par `ingestion.py` :
  - `markets.parquet` (0,5 Go, 4 049 900 marchés) : une ligne par marché ; `id`, `event_id`, `question`,
    `answer1`/`answer2`, `closed`, `outcome_prices` (prix finaux `[token1, token2]`), `volume` (total à vie),
    `created_at`, `end_date` (date prévue, pas la vraie fermeture), `neg_risk` (1 = morceau d'un multi-issues).
  - `quant.parquet` (45 Go, 1 266 885 845 transactions) : prix déjà ramené au token1 (OUI) ; `timestamp` (s, UTC),
    `market_id`, `event_id`, `price`, `usd_amount`, `token_amount`, `side`.
  - Les Parquet n'ont pas de statistiques de colonnes : aucun saut de bloc, toute requête lit les colonnes en entier.
- Catégories : `TimeSeventeen/Polymarket-v1` (couches `daily_aligned/` et `daily_aligned_multi/`, 2 105 fichiers, ~17 Go,
  téléchargées dans `data/raw/timeseventeen/`). Seule la correspondance `condition_id` → `category_refined` est gardée, dans
  `data/raw/categories.parquet`, puis jointe aux marchés par `condition_id` (même format dans les deux datasets).
  Ce dataset s'arrête au 2026-04-28 : les marchés plus récents ont `category` nulle. Décision d'équipe
  (2026-12-06) : SII reste la source principale ; les issues #6 à #10 qui décrivent TimeSeventeen sont à mettre à jour.
- Critères retenus par l'équipe (2026-12-06) : `closed = 1` ; `answer1 = 'Yes'` et `answer2 = 'No'` seulement ;
  multi-issues (`neg_risk = 1`) gardés, marqués `market_type = 'multi'` ; `y` = 1 si prix final OUI ≥ 0,99,
  0 si ≤ 0,01, sinon marché exclu (0,5/0,5 = annulé) ; pré-filtre `volume` total ≥ 1 000 $ (la vraie sélection
  se fera sur le volume avant l'instantané).
- Sorties de `ingestion.py` dans `data/` (suffixe `_sample_<mois>` en mode échantillon) :
  - `markets_filtered.parquet` : `market_id`, `event_id`, `question`, `created_at`, `end_date`, `market_type`,
    `volume_total_usd`, `category` (nulle si inconnue), `y`.
  - `trades_filtered.parquet` : toutes les transactions de ces marchés, y compris après l'instantané (nécessaire
    pour trouver la vraie date de fermeture) : `market_id`, `trade_ts` (UTC), `price` (OUI), `usd_amount`, `side`.
- Extraction complète (2026-12-06) : 370 217 marchés, 261 968 749 transactions (1,4 Go), du 2022-11-21 au
  2026-10-04. Contrôle qualité :
  - 2 875 marchés sans transaction : ils sont antérieurs à novembre 2022, avant le début de `quant.parquet` ;
  - dernier prix cohérent avec `y` pour 99,7 % des NON et 98,9 % des OUI ;
  - 7,9 % des marchés ont leur dernière transaction plus de 7 j avant `end_date` (fermeture anticipée) ;
  - seuls 22,8 % des marchés ont plus de 7 j entre première et dernière transaction ;
  - 2 % des transactions ont `usd_amount = 0` (prix moyen 0,08) : à ignorer pour le calcul des prix ;
  - aucun jour sans transaction ;
  - `category` est renseignée pour 47,5 % des marchés seulement : ~100 % de 2023 à avril 2026, ~10 % après.
- Source tertiaire possible : API Gamma de Polymarket (catégories des marchés après le 2026-04-28).
- Volume trop gros pour la mémoire : **ne jamais charger le dataset complet**. Filtrer d'abord avec DuckDB
  directement sur les Parquet (projection de colonnes + filtres poussés), puis écrire le résultat en Parquet dans `data/`.
- Instantanés (`snapshots.py`, 2026-12-06) : `snapshot_ts = end_date − 7 j` (date prévue, connue d'avance) ;
  `close_ts` = dernière transaction ; marché exclu s'il est déjà fermé à l'instantané ou s'il n'a aucune transaction
  avant. Transactions à 0 $ ignorées. Fenêtre « récente » = 7 j avant l'instantané (`FEATURE_WINDOW_DAYS`).
  Résultat complet : 64 195 marchés sur 47 mois (`category` nulle pour 32 %, `volatility_recent` pour 17 %,
  `spread_est` pour 27 % : valeurs indéfinies, laissées nulles).
- Décision (2026-12-09, issue #49) : marchés sans `spread_est` exclus de la modélisation et du backtest
  (illiquides : médiane 7 j de 2 transactions et 2,42 $) ; `dataset.parquet` les garde, le filtre se fait à
  l'entrée des modèles. 15 % des `spread_est` connus sont négatifs : plancher à 1 tick (0,01, dans config.py).
  `volatility_recent` nulle : `SimpleImputer(strategy="median", add_indicator=True)` dans le Pipeline.
  `category` nulle : catégorie « inconnue » au one-hot.
- Filtre de volume (2026-12-12, issue #59) : `volume_recent` ≥ `MIN_RECENT_VOLUME_USD` (1 000 $ sur les 7 j avant
  l'instantané), appliqué dans `tradable_markets` avec le filtre sur `spread_est`. Ce volume est connu au moment
  de parier, contrairement au volume total du pré-filtre. `dataset.parquet` et les courbes de calibration
  gardent tous les marchés. Restent 17 947 marchés de test, de novembre 2024 à octobre 2026 (les mois
  précédents ont moins de `MIN_TRAIN_MARKETS` marchés d'entraînement).
- Septembre 2026 (2026-12-12, issue #58) : marchés de tennis « Completed Match » gardés, mais `metrics`, `models`,
  `backtest` et `sensitivity` donnent les résultats globaux avec et sans ce mois (`ATYPICAL_TEST_MONTH`,
  `reporting_periods`). Ne jamais citer un résultat global sans les deux. Les exclure après avoir vu les
  résultats de test serait un choix a posteriori. Leur `end_date` est 7 j après le match, donc l'instantané tombe
  au début du match ; après le filtre de volume, ils sont 471 des 1 439 marchés de septembre (et 49 des 70
  d'octobre, gardé dans les deux cas).
- Backtest (2026-12-10, `config.py`) : coût = demi-écart + frais réels (voir #61 ci-dessous),
  `BET_THRESHOLD` = 0,02 (provisoire, à régler sur la validation), quart de Kelly, capital initial 1 000 $.
  Mise = fraction × capital total (liquidités + mises engagées) ; une mise reste immobilisée jusqu'à `close_ts`.
  Les paris ouverts au même instant qui demandent plus que les liquidités sont tous réduits du même facteur.
  Références (#33) : toujours le favori / toujours le longshot sur chaque marché de test, mêmes coûts,
  `REFERENCE_STAKE_FRACTION` = 1 % du capital par pari ; part achetée au-dessus de 1 $ exclue.
  Seuil (#36) : choisi pour chaque mois de test parmi `THRESHOLD_GRID` (ou « ne pas parier ») selon le capital
  final sur le mois de validation, en ne gardant que les marchés de validation fermés avant le début du mois
  de test ; à égalité, le seuil le plus strict. Hypothèses d'écart : la stratégie décide toujours avec
  l'écart estimé (mêmes paris) ; seul le demi-écart payé est multiplié par `SPREAD_MULTIPLIERS`.
- Métriques financières (2026-12-12, issue #60) : résultat principal = rendement par dollar misé avec le nombre
  de paris, à mise fixe (`FIXED_STAKE_USD` = 10 $ par pari, sans limite de capital ni réinvestissement). Capital
  composé (Kelly) rapporté après coûts seulement. Stratégie ruinée = capital passé sous `RUINED_CAPITAL_SHARE`
  (1 %) du capital initial à un moment quelconque : Sharpe et rendement annualisé affichés « — ». Le seuil choisi
  sur la validation (#36) reste choisi selon le capital composé. Dans les balayages de seuils fixes, les quelques
  valeurs positives après coûts sont lues sur le test : elles ne désignent pas une stratégie rentable.
- Frais (2026-12-12, issue #61) : `quant.parquet` n'a pas de frais ; `orderfilled.parquet` (127 Go) en a, non
  téléchargé. Frais preneur par part = taux × p × (1 − p), p = prix payé. Type de frais de chaque marché : API Gamma
  (`feeType`), en cache dans `data/raw/market_fee_types.parquet`. Taux (`TAKER_FEE_RATES`) : page officielle des frais
  archivée le 2026-11-03 ; sport v2 (0,03, avant le 2026-07-10) selon l'API et le changelog. Ne pas prendre les taux
  de l'API : elle renvoie ceux d'après le 2026-11-20. Frais nuls avant `FEES_START_DATE` (2026-03-30), sauf de rares
  marchés de crypto et de sport que nous ignorons. 6 826 des 7 968 marchés depuis cette date ont des frais.
- Analyse (#37) : importance = hausse du Brier quand une variable est mélangée dans son mois de test. Catégories :
  instantanés avant `CATEGORIES_END_DATE`, rendement au seuil fixe `BET_THRESHOLD`. Les rendements par catégorie
  reposent parfois sur moins de 20 paris et n'ont pas d'intervalle : ne pas les citer comme des gains.
- Tableau comparatif (#28) : dernier tableau affiché par `polymarket_ml.models` (marché brut puis chaque modèle,
  Brier et log-loss, avec et sans septembre 2026).
- Logistique toutes variables (#24, 2026-12-11) : variables `logit_price`, `spread_est`, `volume_recent`,
  `n_trades_recent`, `market_age_days` (ces trois en `log1p`), `volatility_recent`, `category`, `market_type`.
  C choisi pour chaque mois de test dans `LOGISTIC_C_GRID` par log-loss sur les marchés de validation fermés
  avant le début du mois de test ; à égalité, le plus régularisé. Catégories : `OneHotEncoder` ajusté sur le
  train, les catégories de moins de `MIN_CATEGORY_MARKETS` marchés d'entraînement (et celles inconnues au
  train) partagent une colonne « infrequent ». Nouveau modèle : ajouter un `ModelSpec` à `MODELS`.
- k-PPV (#25, 2026-12-11) : mêmes variables et même prétraitement que la logistique toutes variables,
  `weights="uniform"` ; k choisi de la même façon dans `KNN_NEIGHBORS_GRID` (à égalité, le plus grand).
  Probabilités à 0 ou 1 laissées telles quelles (pas de rognage) : 15 % des prédictions de test.
  Figures : une couleur par modèle (`SERIES_COLORS`, 6 couleurs) ; sensibilité au seuil en trait plein
  après coûts, pointillé avant coûts.
- PMC (#26, 2026-12-11) : `MLPClassifier` sur les mêmes variables et le même prétraitement,
  `early_stopping=True` (10 % de l'entraînement tirés au hasard pour l'arrêt : ni validation ni test),
  `random_state=RANDOM_SEED`. Grille `MLP_ALPHA_GRID` × `MLP_HIDDEN_LAYER_GRID` (une couche ; deux couches
  ne faisaient pas mieux), choisie comme C et k. Pas de cache des prédictions : chaque script réentraîne tout.
- Calibration par groupe (#20, 2026-12-12) : toute la table d'instantanés, 10 tranches de prix en quantiles
  par groupe (`CALIBRATION_GROUP_BINS`). Volume = `volume_recent` en trois tranches (< 1 000 $, 1 000 à
  10 000 $, 10 000 $ et plus ; `CALIBRATION_VOLUME_EDGES_USD`), jamais le volume total qui inclut le futur.
  Catégorie : instantanés avant `CATEGORIES_END_DATE` (2026-04-28, fin de TimeSeventeen), les 5 plus
  fréquentes (`CALIBRATION_TOP_CATEGORIES`), les autres regroupées dans « Autres » ; les 6 marchés sans
  catégorie avant cette date sont exclus. Type : binaire simple / multi-issues.

## Pipeline visé

1. **Ingestion** : filtrer les marchés → extraire leurs transactions → Parquet local dans `data/`.
2. **Instantanés** : par marché, garder seulement les transactions avant `t_fermeture − 7 j`. Une ligne par marché.
3. **Calibration du marché brut** : courbes de calibration (globale, par catégorie, par volume, IC bootstrap),
   Brier, log-loss. C'est la référence à battre.
4. **Modèles de P(OUI | x)** en walk-forward mensuel : entraînement < M−1, validation M−1, test M.
   Régression logistique (prix seul = recalibration, puis toutes les variables), k-PPV, PMC (`MLPClassifier`, `early_stopping=True`, petite grille).
   Recherche en grille sur la période de validation seulement.
5. **Backtest** : décision bayésienne avec rejet (acheter OUI / acheter NON / ne rien faire).
   Prix d'achat = prix + demi-écart + frais. Parier seulement si gain espéré > seuil ; mise en Kelly fractionnel.
   Capital immobilisé jusqu'à la résolution. Références : toujours favori, toujours longshot, recalibration prix seul.
   Métriques : rendement annualisé, Sharpe, perte maximale.
6. **Analyse** : courbes de capital avant/après coûts, sensibilité au seuil et au spread, analyse par catégorie,
   importance des variables.

### Contrat de la table d'instantanés (`data/processed/dataset.parquet`)

Une ligne par marché. Toute probabilité est du point de vue du OUI.

| Colonne | Sens |
|---|---|
| `market_id`, `event_id` | identifiants (event_id sert au découpage temporel) |
| `snapshot_ts`, `close_ts` | instantané (`end_date` − 7 j), vraie fermeture (dernière transaction ; pas une variable) |
| `price_last`, `logit_price` | dernier prix OUI avant l'instantané et son logit |
| `volume_recent`, `n_trades_recent` | volume ($) et nombre de transactions des 7 j avant l'instantané (0 si aucune) |
| `volatility_recent` | écart-type des variations de prix entre transactions, 7 j (nulle si < 3 transactions) |
| `market_age_days` | jours entre la première transaction et l'instantané |
| `market_type` | binaire simple / multi-issues |
| `category` | catégorie (one-hot au moment de la modélisation) |
| `spread_est` | moyenne des prix BUY − moyenne des prix SELL (sens du preneur), 7 j ; nulle si un côté manque |
| `y` | cible : 1 si résolu OUI |

Si l'équipe modifie ce contrat, mettre ce tableau à jour dans le même commit.

## Pièges méthodologiques (à respecter dans tout le code)

- **Jetons OUI/NON** : un NON au prix p équivaut à un OUI à 1 − p. Tout ramener au point de vue du OUI
  avant de calculer prix, volatilité ou spread.
- **Fuite de données (fermeture anticipée)** : beaucoup de marchés « X avant telle date » se résolvent bien
  avant leur date de fin prévue. Utiliser la **vraie** date de fermeture, et exclure les marchés déjà fermés
  au moment de l'instantané. Aucune variable ne doit utiliser d'information postérieure à `snapshot_ts`.
- **Séparation strictement temporelle**, jamais aléatoire. Les marchés d'un même `event_id` restent du même
  côté de la coupure. `TimeSeriesSplit` coupe par index, pas par date : utiliser une boucle maison par mois.
- **Prétraitement** (StandardScaler, encodage, etc.) ajusté sur l'entraînement de chaque pli seulement,
  via un `sklearn.pipeline.Pipeline`. Jamais de `fit` sur l'ensemble complet.
- **Classes déséquilibrées** : la majorité des marchés se résolvent NON. Une exactitude élevée ne veut rien dire ;
  juger avec Brier, log-loss et calibration.
- **Coûts** : tout résultat de backtest est rapporté après demi-écart + frais. Un gain qui disparaît après
  coûts est une conclusion, pas un bug à corriger.

## Priorités et échéancier

**Priorité absolue** : un pipeline complet dans sa version la plus simple, avant tout raffinement :
données (petit sous-ensemble) → régression logistique sur le prix seul → backtest → une courbe de capital.
Ensuite seulement : autres variables, k-PPV, PMC, analyses de sensibilité.

Échéances :
- **Lundi 14 décembre 2026, midi** : remise de l'affiche PDF + tout le code source (lecture et prétraitement des
  données inclus). Résultats reproductibles depuis le README.

## Règles pour les agents

Ces règles sont impératives. En cas de doute ou de conflit avec une demande, poser une question avant d'agir.

### Git : interdiction absolue
- **Aucune opération git qui modifie quoi que ce soit**, sauf demande explicite dans le message en cours :
  pas de add, commit, push, pull, fetch, checkout, switch, branch, merge, rebase, reset, restore, stash, tag,
  clean, cherry-pick, ni de modification de `.git/` ou de la config git.
- Une permission vaut pour cette action précise seulement, jamais pour la suite.
- Permis (lecture seule) : `git status`, `git diff`, `git log`, `git show`.
- Ne jamais proposer de « commit pour sauvegarder » : l'équipe gère git.

### Données et ressources
- Jamais le dataset complet en mémoire : filtrer avec DuckDB sur Parquet, pandas seulement après filtrage.
- Avant un téléchargement de plus de quelques centaines de Mo ou une requête longue sur le dataset complet :
  demander d'abord, en donnant la taille ou la durée estimée.
- Aucune donnée, aucun Parquet, aucun token, aucune clé dans le code ou le repo. `data/` reste dans `.gitignore`.
  Secrets par variables d'environnement.
- Appels à l'API Gamma mis en cache localement ; jamais d'appel à chaque exécution.
- Développer et tester chaque étape sur un petit échantillon (ex. un mois), contrôlé par un paramètre de config.
  Jeu complet seulement quand l'échantillon fonctionne.
- Chaque étape coûteuse écrit son résultat en Parquet dans `data/` et le réutilise s'il existe, avec un moyen
  explicite de forcer le recalcul.
- Dates en UTC. Unité dans le nom de colonne si ambigu (`time_to_close_days`). Prix toujours du point de vue du OUI.
- Ne jamais supprimer de fichiers ou de données sans demander.

### Architecture
- Logique réutilisable dans `src/polymarket_ml/`, un module par étape (ingestion, snapshots, features,
  calibration, modèles, walk-forward, backtest, métriques). Les notebooks importent depuis `src/` et servent
  seulement à explorer et produire des figures : aucune logique métier dans un notebook.
- Fonctions petites, pures si possible, avec type hints. Pas d'état global. Une fonction fait une chose.
  Pas de fichier de plus d'environ 300 lignes sans raison.
- Tous les paramètres (horizon, seuils, chemins, dates de coupure, frais, graines, taille d'échantillon) dans
  un seul module de config. Pas de constantes magiques ailleurs.
- Le contrat de la table d'instantanés (ci-dessus) est la frontière entre modules. Ne pas le changer sans le
  signaler explicitement.
- Assertions explicites aux frontières entre modules : schéma attendu, prix dans [0,1], pas de NaN dans `y`,
  `snapshot_ts < close_ts`.
- Reproductibilité : graines fixées (numpy, sklearn) ; chaque figure de l'affiche est régénérable par une
  commande documentée.
- Toutes les figures passent par un seul module de style commun (polices, couleurs, tailles pour l'affiche)
  et sont sauvées en PDF dans `figures/` avec un nom stable.
- Commencer simple. Une abstraction (classe de base, registre, factory) seulement quand un deuxième cas concret
  l'exige.

### Style et lisibilité
- Style imposé par ruff (`pyproject.toml`). Avant de déclarer une tâche terminée, sur les fichiers modifiés :
  `uv run ruff format <fichiers>` puis `uv run ruff check --fix <fichiers>`, puis corriger les avertissements
  restants. Pas de règle désactivée ni de `# noqa` sans justification.
- Noms explicites, pas d'abréviations obscures.
- Pas de boucles en une ligne (compréhensions de liste, de dict, d'ensemble, expressions génératrices) :
  écrire une boucle `for` explicite, plus lisible.
- Code, identifiants et docstrings en anglais ; échanges avec l'équipe en français.

### Pas de slop
- Faire exactement ce qui est demandé. Pas de refactor, renommage, reformatage de code non touché ni de
  « petite amélioration » hors demande. Un problème vu ailleurs : le signaler, ne pas le corriger.
- Diffs minimaux. Aucun fichier non demandé (README supplémentaire, SUMMARY.md, notes, scripts de test jetables,
  exemples).
- Pas de commentaire qui paraphrase le code. Un commentaire explique un pourquoi non évident
  (ex. une décision anti-fuite), jamais un quoi.
- Pas d'emojis, pas de print décoratifs, pas de logs verbeux.
- Pas de try/except qui avale les erreurs, pas de valeur de repli silencieuse. Donnée invalide : échouer
  bruyamment avec un message clair.
- Aucune dépendance ajoutée sans demander. Si approuvé : `uv add` ou `uv add --dev`, jamais pip.
- Ne jamais inventer de résultats, chiffres, noms de colonnes ou API. Schéma inconnu : l'inspecter d'abord.

### Fiabilité
- Avant de dire qu'une tâche est terminée : exécuter le code ou les tests et rapporter ce qui a réellement
  tourné. Ce qui n'a pas pu être exécuté est dit clairement.
- Ne jamais modifier un test, une assertion ou une tolérance pour faire passer du code. Test en échec : corriger
  le code, ou expliquer pourquoi le test est faux et attendre une réponse.
- Après deux tentatives ratées sur le même problème : s'arrêter, expliquer ce qui a été essayé, ce qui est
  observé et les hypothèses. Pas de contournements empilés.

### Tests
- pytest pour la logique critique seulement, pas de tests de volume : conversion OUI/NON, construction des
  instantanés (anti-fuite), découpage walk-forward (aucun chevauchement temporel, événements non coupés),
  gain d'un pari sur un exemple calculé à la main.
- Noms des tests en Given/When/Then : `test_given_<contexte>_when_<action>_then_<résultat attendu>`
  (ex. `test_given_no_clear_winner_when_converting_outcome_then_returns_none`).

### Rigueur ML
- Toute séparation entraînement/test est temporelle et respecte les événements. Jamais de `train_test_split`.
- Aucune variable n'utilise d'information postérieure à `snapshot_ts`. Toute nouvelle variable vient avec un
  test anti-fuite.
- Prétraitement dans un `Pipeline` sklearn, ajusté sur l'entraînement du pli seulement.
- Aucun réglage d'hyperparamètres sur la période de test.
- La référence à battre est toujours le prix brut du marché (Brier, log-loss). Un modèle qui ne la bat pas est
  rapporté honnêtement, jamais maquillé.
- Un raccourci qui compromet la validité des résultats est refusé, avec la raison, même sous la pression
  de l'échéance.

### Travail en équipe
- Quatre personnes travaillent en parallèle, chacune avec son agent. Rester dans les fichiers nécessaires à la
  tâche. Toucher un module partagé (config, contrat de données, style des figures) : le signaler avant.
- Documentation toujours à jour : une tâche qui rend README.md ou AGENTS.md inexact (dossier ou module créé,
  commande ajoutée, dépendance, schéma des données, contrat) met à jour la documentation dans la même tâche,
  et le compte rendu le mentionne.
- Dans AGENTS.md, cette mise à jour touche seulement les sections factuelles (État du repo, Commandes, Données,
  contrat ; un changement de contrat est signalé explicitement). Les règles d'AGENTS.md et CLAUDE.md ne
  changent que sur demande.
- Ne pas modifier le notebook d'un coéquipier : créer le sien. Pas de grosses sorties (images, tableaux)
  enregistrées dans les notebooks.

### Communication
- Demande ambiguë ou en conflit avec ces règles : question courte avant d'agir.
- Tâche de plus de quelques fichiers : proposer un plan bref avant de coder.
- Vu l'échéance, une solution simple qui fonctionne passe avant une solution élégante incomplète.
- Finir chaque tâche par un compte rendu court : fichiers modifiés, ce qui a été exécuté et le résultat,
  ce qui reste à vérifier ou à décider.
