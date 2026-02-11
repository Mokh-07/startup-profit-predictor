<div align="center">

# 🚀 Startup Profit Predictor

### *Prédiction du profit des startups par régression linéaire*

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

---

*Analyse statistique et modèle de Machine Learning pour prédire la rentabilité des startups en fonction de leurs investissements en R&D, Administration et Marketing.*

[Démarrage rapide](#-démarrage-rapide) •
[Architecture](#-architecture) •
[Résultats](#-résultats) •
[Documentation](#-documentation)

</div>

---

## 📋 Table des matières

- [À propos](#-à-propos)
- [Dataset](#-dataset)
- [Architecture du projet](#-architecture-du-projet)
- [Démarrage rapide](#-démarrage-rapide)
- [Pipeline d'analyse](#-pipeline-danalyse)
- [Résultats](#-résultats)
- [Utilisation](#-utilisation)
- [Tests](#-tests)
- [Technologies](#-technologies)
- [Licence](#-licence)

---

## 📖 À propos

Ce projet réalise une **analyse complète de régression linéaire** sur le dataset "50 Startups" pour prédire le profit d'une startup en fonction de ses dépenses. Le pipeline inclut :

- ✅ **Analyse exploratoire des données** (EDA) avec tests de normalité
- ✅ **Prétraitement** : encodage catégoriel + OneHotEncoding
- ✅ **Sélection de variables** par élimination backward (OLS)
- ✅ **Deux modèles** : régression multiple et régression simple
- ✅ **Évaluation rigoureuse** avec métriques et diagnostics visuels
- ✅ **CLI de prédiction** pour une utilisation en production

---

## 📊 Dataset

Le dataset **50 Startups** contient les données de 50 entreprises :

| Colonne | Type | Description |
|---------|------|-------------|
| `R&D Spend` | Float | Investissement en Recherche & Développement ($) |
| `Administration` | Float | Coûts administratifs ($) |
| `Marketing Spend` | Float | Budget Marketing ($) |
| `State` | Catégoriel | Localisation (California, Florida, New York) |
| `Profit` | Float | **Profit réalisé ($)** ← *Variable cible* |

---

## 🏗 Architecture du projet

```
tp_startups/
│
├── 📁 config/
│   └── config.yaml              # Configuration centralisée
│
├── 📁 data/
│   ├── raw/
│   │   └── 50_Startups.csv      # Dataset original
│   └── processed/               # Données transformées
│
├── 📁 docs/
│   └── architecture.md          # Documentation d'architecture
│
├── 📁 models/
│   ├── model_complet.pkl        # Modèle multi-variables
│   ├── model_rd_only.pkl        # Modèle simple (R&D)
│   ├── label_encoder.pkl        # Encodeur State
│   └── column_transformer.pkl   # Transformer OneHot
│
├── 📁 notebooks/
│   └── Travaille.ipynb          # Notebook d'analyse complet
│
├── 📁 results/
│   ├── figures/                 # Graphiques sauvegardés
│   └── reports/                 # Rapports d'évaluation
│
├── 📁 scripts/
│   ├── train.py                 # Script d'entraînement
│   └── predict_cli.py           # CLI de prédiction
│
├── 📁 src/
│   ├── __init__.py
│   ├── data_loader.py           # Chargement & validation
│   ├── preprocessing.py         # Prétraitement des données
│   ├── model.py                 # Entraînement des modèles
│   ├── evaluate.py              # Évaluation & métriques
│   └── predict.py               # Module de prédiction
│
├── 📁 tests/
│   ├── __init__.py
│   └── test_preprocessing.py    # Tests unitaires
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## ⚡ Démarrage rapide

### 1. Cloner le projet

```bash
git clone https://github.com/votre-username/startup-profit-predictor.git
cd startup-profit-predictor
```

### 2. Créer un environnement virtuel

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Entraîner les modèles

```bash
python scripts/train.py
```

### 5. Faire une prédiction

```bash
# Modèle simple (R&D uniquement)
python scripts/predict_cli.py --rd_spend 100000

# Modèle complet (toutes les variables)
python scripts/predict_cli.py --rd_spend 100000 --admin 120000 --marketing 300000 --state "New York"
```

---

## 🔬 Pipeline d'analyse

Le notebook `notebooks/Travaille.ipynb` suit ces étapes :

### Étape 1 — Analyse Exploratoire (EDA)
| Métrique | Valeur | Interprétation |
|----------|--------|----------------|
| Skewness | 0.022 | ≈ Symétrique |
| Kurtosis | 2.824 | Platykurtique (< 3) |
| Shapiro p-value | 0.767 | ✅ Distribution normale |
| D'Agostino p-value | 0.991 | ✅ Distribution normale |

### Étape 2 — Matrice de corrélation
| Variable | Corrélation avec Profit |
|----------|------------------------|
| **R&D Spend** | **0.9729** 🟢 Très forte |
| Marketing Spend | 0.7478 🟡 Forte |
| Administration | 0.2007 🔴 Faible |
| State | ~0.03-0.12 🔴 Négligeable |

### Étape 3 — Backward Elimination (OLS)
Seuil de significativité α = 0.05 → Seule variable retenue : **R&D Spend**

### Étape 4 — Modèles entraînés
Voir section [Résultats](#-résultats)

---

## 📈 Résultats

### Modèle 1 : Régression Multiple (toutes les variables)
- **R²** = 0.951
- Utilise : State (OHE) + R&D Spend + Administration + Marketing Spend

### Modèle 2 : Régression Simple (R&D Spend uniquement)
- **R² (train)** = 0.934 (93.4%)
- **R² (test)** = 0.995 (99.5%)
- **RMSE/σ** = 0.068 (6.8%)
- **Équation** : `Profit = 49 367.82 + 0.8513 × R&D Spend`

### 💡 Conclusion clé
> **Le R&D Spend est le facteur déterminant du profit des startups.**
> À lui seul, il explique **94.7%** de la variance du profit.

---

## 🛠 Utilisation

### En tant que module Python

```python
from src.predict import predict_with_simple_model, predict_with_full_model

# Prédiction simple
profit = predict_with_simple_model(rd_spend=120000)
print(f"Profit prédit: ${profit:,.2f}")

# Prédiction complète
profit = predict_with_full_model(
    rd_spend=120000,
    administration=130000,
    marketing_spend=250000,
    state="California"
)
print(f"Profit prédit: ${profit:,.2f}")
```

### En ligne de commande

```bash
python scripts/predict_cli.py --rd_spend 150000 --admin 120000 --marketing 400000 --state Florida
```

---

## 🧪 Tests

```bash
# Lancer tous les tests
python -m pytest tests/ -v

# Avec couverture de code
python -m pytest tests/ -v --cov=src
```

---

## 🛠 Technologies

| Catégorie | Stack |
|-----------|-------|
| **Langage** | Python 3.12+ |
| **Data** | pandas, numpy, scipy |
| **Machine Learning** | scikit-learn, statsmodels |
| **Visualisation** | matplotlib, seaborn |
| **Configuration** | PyYAML |
| **Tests** | pytest |
| **Sérialisation** | joblib |

---

## 📝 Licence

Ce projet est sous licence **MIT**. Voir le fichier [LICENSE](LICENSE) pour plus de détails.

---

<div align="center">

**⭐ Si ce projet vous a été utile, n'hésitez pas à lui donner une étoile ! ⭐**

</div>
