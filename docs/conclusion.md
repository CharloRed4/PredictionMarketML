# Conclusion

Chiffres produits par les commandes du README (exécution du 2026-12-12). Test en walk-forward mensuel de novembre
2024 à octobre 2026 : 17 947 marchés, 16 508 sans septembre 2026. Ce mois est rempli de marchés de tennis dont
l'instantané tombe au début du match (issue #58) : les résultats globaux sont donc donnés avec et sans lui.

## 1. Le biais favori/longshot existe-t-il ?

**Pas de biais classique net, et le sens dépend de la liquidité** (`polymarket_ml.calibration --full`).

- Sur les 64 195 marchés, l'écart va à l'inverse du biais attendu : les contrats à 8,9 ¢ gagnent 11,6 % du temps
  (longshots sous-évalués) et ceux à 87,7 ¢ gagnent 80,4 % du temps (favoris surévalués).
- Cet écart vient surtout des marchés de moins de 1 000 $ échangés dans les 7 jours. Prudence : ils sont dans la
  table seulement si leur volume total a fini par dépasser 1 000 $, une information postérieure à l'instantané.
  Une partie de l'écart peut venir de cette sélection.
- Sur les marchés de 10 000 $ et plus, les longshots sont légèrement surévalués, comme dans le biais classique :
  15,4 ¢ pour 12,1 % de OUI. Les favoris ne montrent pas d'écart clair : 92,5 ¢ pour 94,0 %, IC 95 % de 92,0 à
  95,8 %.

## 2. Un modèle fait-il mieux que le marché ?

**Non** (`polymarket_ml.models`). Plus bas = mieux.

| Modèle | Brier, tous les mois | Brier, sans 2026-09 |
|---|---|---|
| Prix brut du marché | 0,0920 | 0,0880 |
| Logistique, prix seul | 0,0921 | 0,0880 |
| Logistique, toutes variables | 0,0927 | 0,0887 |
| PMC | 0,0945 | 0,0910 |
| k-PPV | 0,1054 | 0,0981 |

- **Variables** (`polymarket_ml.analysis`) : le prix fait presque tout le travail. Le mélanger augmente le Brier de
  0,12 à 0,17 ; mélanger une autre variable l'augmente d'au plus 0,0024.
- **Catégories** (instantanés avant le 2026-04-28) : aucun modèle ne bat clairement le marché dans une catégorie.
  Le PMC et le k-PPV y sont nettement moins bons en politique, crypto et finance.

## 3. Une stratégie survit-elle aux coûts ?

**Non.** Mise fixe, seuil choisi chaque mois sur la validation, demi-écart et frais réels inclus
(`polymarket_ml.sensitivity`) :

| Modèle | Rendement par $ misé, tous les mois | Sans 2026-09 | Paris, tous les mois |
|---|---|---|---|
| Logistique, prix seul | −0,3 % | −0,5 % | 1 268 |
| PMC | −9,1 % | −9,7 % | 3 425 |
| k-PPV | −12,4 % | −15,8 % | 5 019 |
| Logistique, toutes variables | −18,2 % | −18,4 % | 1 855 |

- La logistique sur le prix seul est proche de l'équilibre : ce n'est ni un gain ni une perte démontrée.
- Les gros gains avant coûts du PMC (seuil fixe de 0,02) viennent de quelques longshots : sans septembre 2026, un
  seul pari à 0,1 ¢ rapporte 9 990 $ sur un total de 8 761 $.
- Quelques seuils fixes donnent un rendement positif après coûts (logistique prix seul à 0,02 : +0,5 % sur
  200 paris ; logistique toutes variables à 0,20 : +3,3 % sur 10 paris ; k-PPV à 0,20 : +2,3 %, négatif sans
  septembre). Ils sont lus sur la période de test : ce ne sont pas des stratégies rentables démontrées.

## Limites

- L'écart est estimé à partir des transactions, faute de carnet d'ordres. Avec un demi-écart deux fois plus petit, la
  logistique sur le prix seul passerait à +0,4 % (+0,2 % sans septembre) ; les autres modèles resteraient perdants.
- La simulation suppose que chaque pari trouve une contrepartie au prix estimé, sans faire bouger le prix.
- Frais : type de frais de chaque marché selon l'API Gamma, taux officiels d'avant le 20 novembre 2026, appliqués
  aux instantanés depuis le 30 mars 2026. Les frais plus anciens de certains marchés de crypto et de sport sont
  ignorés. La documentation d'avril 2026 exemptait les marchés créés avant leur activation ; nous suivons l'indication
  de l'API pour chaque marché, ce qui peut surestimer les frais de certains.
- Un seul horizon (7 jours avant la date de fin prévue) et une seule plateforme.

## En une phrase

Sur les marchés assez liquides pour parier, le prix de Polymarket est déjà une très bonne probabilité : nos modèles ne
font pas mieux, et aucune stratégie choisie sans regarder le test ne gagne d'argent après coûts.
