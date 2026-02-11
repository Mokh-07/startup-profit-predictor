# 📊 Rapport d'Analyse — Startup Profit Predictor

> Généré automatiquement | Dataset : 50 Startups

---

## 1. Description du Dataset

| Statistique | Valeur |
|-------------|--------|
| Nombre d'observations | 50 |
| Nombre de features | 4 |
| Variable cible | Profit |
| Valeurs manquantes | 0 |

### Statistiques descriptives

| Métrique | R&D Spend | Administration | Marketing Spend | Profit |
|----------|-----------|----------------|-----------------|--------|
| Moyenne | $73,721.62 | $121,344.64 | $211,025.10 | $112,012.64 |
| Écart-type | $45,902.26 | $28,017.80 | $122,290.31 | $40,306.18 |
| Min | $0.00 | $51,283.14 | $0.00 | $14,681.40 |
| Max | $165,349.20 | $182,645.56 | $471,784.10 | $192,261.83 |

---

## 2. Analyse de Normalité (Profit)

| Test | Statistique | P-value | Résultat |
|------|-------------|---------|----------|
| Skewness | 0.0226 | — | ✅ Symétrique |
| Kurtosis | 2.8247 | — | ✅ Platykurtique |
| Shapiro-Wilk | 0.9849 | 0.7666 | ✅ Normal |
| D'Agostino-Pearson | 0.0179 | 0.9911 | ✅ Normal |

**Conclusion** : La distribution du Profit est **approximativement normale**.

---

## 3. Corrélations avec le Profit

| Variable | Corrélation (r) | Force |
|----------|-----------------|-------|
| R&D Spend | 0.9729 | 🟢 Très forte |
| Marketing Spend | 0.7478 | 🟡 Forte |
| Administration | 0.2007 | 🔴 Faible |

---

## 4. Résultats du Modèle (R&D Spend uniquement)

| Métrique | Valeur |
|----------|--------|
| R² (train) | 0.9340 (93.40%) |
| R² (test) | 0.9954 (99.54%) |
| RMSE | $3,056.23 |
| RMSE/σ | 0.0680 (6.80%) |

### Équation du modèle

```
Profit = 49367.82 + 0.8513 × R&D Spend
```

---

## 5. Figures Générées

| # | Figure | Description |
|---|--------|-------------|
| 1 | `01_profit_distribution.png` | Histogramme + courbe normale |
| 2 | `02_profit_boxplot.png` | Boxplot du Profit |
| 3 | `03_correlation_heatmap.png` | Matrice de corrélation |
| 4 | `04_scatter_features_vs_profit.png` | Scatter plots des features |
| 5 | `05_regression_results.png` | Régression + Réel vs Prédit |
| 6 | `06_residuals_diagnostic.png` | Diagnostic des résidus |

---

## 6. Conclusion

> **Le R&D Spend est le facteur déterminant du profit des startups.**
> À lui seul, il explique **93.4%** de la variance du profit (R² train).
