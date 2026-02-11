# 📐 Architecture du Projet

## Vue d'ensemble

Ce projet suit une architecture modulaire standard pour les projets de Data Science / Machine Learning.

## Diagramme de flux

```
┌──────────────────────────────────────────────────────────────────────┐
│                          PIPELINE PRINCIPAL                         │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌─────────────┐    ┌────────────────┐    ┌──────────────────────┐  │
│  │  DATA LAYER │───▶│ PREPROCESSING  │───▶│   MODEL TRAINING     │  │
│  │             │    │                │    │                      │  │
│  │ • CSV       │    │ • LabelEncoder │    │ • Backward Elim.     │  │
│  │ • Validation│    │ • OneHotEncode │    │ • Linear Regression  │  │
│  │ • Config    │    │ • Train/Test   │    │ • OLS Analysis       │  │
│  └─────────────┘    └────────────────┘    └──────────┬───────────┘  │
│                                                       │              │
│                                           ┌───────────▼───────────┐  │
│                                           │    EVALUATION         │  │
│  ┌─────────────┐                          │                       │  │
│  │  PREDICTION │◀─────────────────────────│ • R², RMSE, MAE      │  │
│  │             │                          │ • Normality Tests     │  │
│  │ • Single    │    ┌─────────────────┐   │ • Residual Plots     │  │
│  │ • Batch     │    │   PERSISTENCE   │   └───────────────────────┘  │
│  │ • CLI       │◀───│                 │                              │
│  │             │    │ • joblib (.pkl) │                              │
│  └─────────────┘    └─────────────────┘                              │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

## Modules Source (`src/`)

| Module | Responsabilité |
|--------|---------------|
| `data_loader.py` | Chargement des données, validation, configuration YAML |
| `preprocessing.py` | Encodage catégoriel, OneHotEncoding, split train/test |
| `model.py` | Entraînement des modèles, backward elimination, sauvegarde |
| `evaluate.py` | Métriques de régression, tests de normalité, plots diagnostiques |
| `predict.py` | Prédictions simples et par lots |

## Modèles

### Modèle 1 — Régression Multiple (toutes les variables)
- **Features** : State (OHE), R&D Spend, Administration, Marketing Spend
- **Algorithme** : LinearRegression (scikit-learn)
- **Fichier** : `models/model_complet.pkl`

### Modèle 2 — Régression Simple (R&D Spend uniquement)
- **Feature** : R&D Spend
- **Équation** : `Profit = 49367.82 + 0.8513 × R&D Spend`
- **R²** : 0.947
- **Fichier** : `models/model_rd_only.pkl`

## Technologies

| Catégorie | Technologie |
|-----------|-------------|
| Langage | Python 3.12+ |
| Data | pandas, numpy |
| ML | scikit-learn, statsmodels |
| Visualisation | matplotlib, seaborn |
| Configuration | PyYAML |
| Tests | pytest |
| Sérialisation | joblib |
