# Quand la machine bat les foules : exploiter les biais de calibration des marchés de prédiction

Proposition de projet soumise au professeur (GIF-4101 / GIF-7005, Université Laval).

## Équipe

- Charles Reny-Déry
- David Mosquera
- Lamine Gueye
- Sébastien Dubé

## Problématique

Depuis la pandémie, les marchés de prédiction comme Polymarket et Kalshi sont devenus grand public, avec des milliards de dollars misés lors de l'élection américaine de 2024. Un contrat OUI paie 1 $ si l'événement se produit et 0 $ sinon : son prix, entre 0 et 1, est donc la probabilité estimée par le marché.

Nous voulons vérifier si ces probabilités sont bien calibrées : les marchés affichés à 95 % une semaine avant la fermeture se résolvent-ils par OUI 95 % du temps ? Dans les paris sportifs, on observe un biais favori/longshot, où les longshots sont surévalués et les favoris sous-évalués.

Si un tel biais existe sur Polymarket, un modèle devrait pouvoir corriger les probabilités du marché. Nous voulons savoir si ces corrections mènent à une stratégie de pari rentable en simulation, une fois les coûts de transaction pris en compte.

## Méthodes envisagées

1. **Modèle de probabilité.** Pour chaque marché résolu, on prend un instantané à un horizon fixe avant la fermeture (ex. 7 jours). Les variables d'entrée sont le dernier prix, le volume et le nombre de transactions récents, le temps restant avant la fermeture, la volatilité récente du prix, le type de marché (binaire simple ou multi-issues) et la catégorie. La cible est le résultat binaire (OUI = 1). Pour estimer la probabilité a posteriori P(OUI | x), nous comparons la régression logistique (prix seul, puis toutes les variables), les k plus proches voisins et un perceptron multicouche.

2. **Règle de décision.** Décision bayésienne avec option de rejet : acheter OUI, acheter NON ou ne pas parier, selon le gain espéré calculé à partir de P(OUI | x) et du prix d'achat estimé. On parie seulement au-delà d'un seuil, avec une mise proportionnelle à l'avantage estimé.

3. **Backtest walk-forward.** Entraînement sur les marchés résolus avant une date, test sur le mois suivant, et ainsi de suite. La séparation strictement temporelle évite les fuites, notamment entre marchés d'un même événement. Les hyperparamètres sont choisis par recherche en grille sur une période de validation qui précède le test.

**Stratégies de référence :** acheter systématiquement les favoris, les longshots, ou suivre la recalibration du prix seul.

**Métriques :**

- Probabilités : entropie croisée, score de Brier et courbes de calibration (par histogramme).
- Stratégie : rendement annualisé, ratio de Sharpe et perte maximale cumulée.

Faute de carnet d'ordres archivé, le prix d'achat simulé inclut un écart estimé à partir des transactions récentes et les frais réels.

## Résultats attendus

Des courbes de calibration de Polymarket (globales, par catégorie et par volume), une comparaison des modèles avec le prix du marché comme référence, et les courbes de capital simulé avant et après coûts. Un résultat négatif, comme un biais réel mais trop petit pour couvrir les coûts, resterait une conclusion valable.

## Jeux de données

- **Polymarket_data (HuggingFace)** : toutes les transactions Polymarket de novembre 2022 à octobre 2026 (1,27 milliard sur 4 millions de marchés), avec prix, montant, horodatage et frais, plus les métadonnées des marchés (question, date de fin, résultat, événement parent).
- **API Gamma de Polymarket** : API publique et gratuite, pour les catégories et les marchés plus récents.

Nous retenons les marchés binaires résolus au-dessus d'un seuil de volume, soit plusieurs dizaines de milliers de marchés.

## Envergure

Avec quatre membres, nous visons environ 100 heures-personnes :

| Volet | Heures |
|---|---|
| Données | 25 h |
| Modèles | 25 h |
| Règle de décision et backtest | 25 h |
| Analyse | 20 h |
| Affiche | 5 h |
