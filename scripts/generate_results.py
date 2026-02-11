"""
Generate Results Script
=======================

Generates all figures and reports for the results/ directory.

Usage:
    python scripts/generate_results.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import seaborn as sns

from src.data_loader import load_config, load_data


def set_style():
    """Configure matplotlib for professional-looking plots."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "figure.dpi": 150,
    })


def generate_distribution_plot(y, save_dir):
    """Generate histogram with normal curve overlay."""
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(y, bins=12, density=True, alpha=0.6, color="#4C72B0",
            edgecolor="white", linewidth=1.2, label="Distribution du Profit")

    x_range = np.linspace(np.min(y), np.max(y), 200)
    normal_curve = stats.norm.pdf(x_range, np.mean(y), np.std(y))
    ax.plot(x_range, normal_curve, color="#C44E52", linewidth=2.5,
            label="Courbe Normale")

    ax.axvline(x=np.mean(y), color="#55A868", linewidth=2, linestyle="--",
               label=f"Moyenne = ${np.mean(y):,.0f}")
    ax.axvline(x=np.median(y), color="#8172B2", linewidth=2, linestyle="-.",
               label=f"Médiane = ${np.median(y):,.0f}")

    ax.set_xlabel("Profit ($)")
    ax.set_ylabel("Densité")
    ax.set_title("Distribution du Profit des Startups")
    ax.legend(fontsize=10)

    plt.tight_layout()
    path = os.path.join(save_dir, "01_profit_distribution.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"   ✅ {path}")


def generate_boxplot(y, save_dir):
    """Generate boxplot for profit."""
    fig, ax = plt.subplots(figsize=(8, 6))

    bp = ax.boxplot(y, vert=True, patch_artist=True, widths=0.5,
                    boxprops=dict(facecolor="#4C72B0", alpha=0.7),
                    medianprops=dict(color="#C44E52", linewidth=2),
                    whiskerprops=dict(linewidth=1.5),
                    capprops=dict(linewidth=1.5),
                    flierprops=dict(marker="o", markerfacecolor="#C44E52", markersize=8))

    ax.set_ylabel("Profit ($)")
    ax.set_title("Boxplot du Profit")
    ax.set_xticklabels(["Profit"])

    q1 = np.percentile(y, 25)
    q3 = np.percentile(y, 75)
    ax.annotate(f"Q1 = ${q1:,.0f}", xy=(1.15, q1), fontsize=10, color="#555")
    ax.annotate(f"Q3 = ${q3:,.0f}", xy=(1.15, q3), fontsize=10, color="#555")
    ax.annotate(f"Médiane = ${np.median(y):,.0f}", xy=(1.15, np.median(y)),
                fontsize=10, color="#C44E52", fontweight="bold")

    plt.tight_layout()
    path = os.path.join(save_dir, "02_profit_boxplot.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"   ✅ {path}")


def generate_correlation_heatmap(df, save_dir):
    """Generate correlation matrix heatmap."""
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    sns.heatmap(corr, mask=mask, annot=True, fmt=".3f", cmap="RdBu_r",
                center=0, square=True, linewidths=1, ax=ax,
                cbar_kws={"shrink": 0.8},
                annot_kws={"size": 12, "fontweight": "bold"})

    ax.set_title("Matrice de Corrélation")
    plt.tight_layout()
    path = os.path.join(save_dir, "03_correlation_heatmap.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"   ✅ {path}")


def generate_scatter_plots(df, save_dir):
    """Generate scatter plots of features vs Profit."""
    features = ["R&D Spend", "Administration", "Marketing Spend"]
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for i, (feat, color) in enumerate(zip(features, colors)):
        axes[i].scatter(df[feat], df["Profit"], alpha=0.7, color=color,
                        edgecolors="white", linewidth=0.8, s=60)

        # Regression line
        z = np.polyfit(df[feat], df["Profit"], 1)
        p = np.poly1d(z)
        x_line = np.linspace(df[feat].min(), df[feat].max(), 100)
        axes[i].plot(x_line, p(x_line), "--", color="gray", linewidth=1.5)

        corr = df[feat].corr(df["Profit"])
        axes[i].set_xlabel(feat)
        axes[i].set_ylabel("Profit ($)")
        axes[i].set_title(f"{feat} vs Profit\n(r = {corr:.4f})")

    plt.suptitle("Relation entre les Features et le Profit", fontsize=15, y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, "04_scatter_features_vs_profit.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"   ✅ {path}")


def generate_regression_plot(df, save_dir):
    """Generate actual vs predicted plot for the simple model."""
    X = df[["R&D Spend"]]
    y = df["Profit"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=725
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Scatter + regression line
    axes[0].scatter(df["R&D Spend"], df["Profit"], alpha=0.6, color="#4C72B0",
                    edgecolors="white", s=60, label="Données")
    x_range = np.linspace(df["R&D Spend"].min(), df["R&D Spend"].max(), 100)
    axes[0].plot(x_range, model.predict(x_range.reshape(-1, 1)),
                 color="#C44E52", linewidth=2.5, label="Régression")
    axes[0].set_xlabel("R&D Spend ($)")
    axes[0].set_ylabel("Profit ($)")
    axes[0].set_title("Régression Linéaire : R&D Spend → Profit")
    axes[0].legend()

    # Actual vs predicted
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    axes[1].scatter(y_test, y_pred, alpha=0.7, color="#55A868",
                    edgecolors="white", s=80, zorder=5)
    axes[1].plot([min_val, max_val], [min_val, max_val], "--",
                 color="#C44E52", linewidth=2, label="Prédiction parfaite")
    axes[1].set_xlabel("Profit Réel ($)")
    axes[1].set_ylabel("Profit Prédit ($)")
    r2 = model.score(X_test, y_test)
    axes[1].set_title(f"Réel vs Prédit (R² = {r2:.4f})")
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(save_dir, "05_regression_results.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"   ✅ {path}")


def generate_residuals_plot(df, save_dir):
    """Generate residual diagnostic plots."""
    X = df[["R&D Spend"]]
    y = df["Profit"]

    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    residuals = y - y_pred

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.6, color="#4C72B0",
                    edgecolors="white", s=60)
    axes[0].axhline(y=0, color="#C44E52", linestyle="--", linewidth=2)
    axes[0].set_xlabel("Valeurs Prédites ($)")
    axes[0].set_ylabel("Résidus ($)")
    axes[0].set_title("Résidus vs Prédits")

    # Histogram of residuals
    axes[1].hist(residuals, bins=12, alpha=0.7, color="#55A868",
                 edgecolor="white", linewidth=1.2)
    axes[1].set_xlabel("Résidus ($)")
    axes[1].set_ylabel("Fréquence")
    axes[1].set_title("Distribution des Résidus")

    # Q-Q Plot
    stats.probplot(residuals, dist="norm", plot=axes[2])
    axes[2].get_lines()[0].set(color="#4C72B0", markersize=6)
    axes[2].get_lines()[1].set(color="#C44E52", linewidth=2)
    axes[2].set_title("Q-Q Plot des Résidus")

    plt.tight_layout()
    path = os.path.join(save_dir, "06_residuals_diagnostic.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"   ✅ {path}")


def generate_report(df, save_dir):
    """Generate a markdown analysis report."""
    y = df["Profit"]

    skew = stats.skew(y)
    kurt = stats.kurtosis(y, fisher=False)
    shap_stat, shap_p = stats.shapiro(y)
    norm_stat, norm_p = stats.normaltest(y)

    # Simple model metrics
    X = df[["R&D Spend"]]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=725)
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2_train = model.score(X_train, y_train)
    r2_test = model.score(X_test, y_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    report = f"""# 📊 Rapport d'Analyse — Startup Profit Predictor

> Généré automatiquement | Dataset : 50 Startups

---

## 1. Description du Dataset

| Statistique | Valeur |
|-------------|--------|
| Nombre d'observations | {len(df)} |
| Nombre de features | {len(df.columns) - 1} |
| Variable cible | Profit |
| Valeurs manquantes | {df.isnull().sum().sum()} |

### Statistiques descriptives

| Métrique | R&D Spend | Administration | Marketing Spend | Profit |
|----------|-----------|----------------|-----------------|--------|
| Moyenne | ${df['R&D Spend'].mean():,.2f} | ${df['Administration'].mean():,.2f} | ${df['Marketing Spend'].mean():,.2f} | ${df['Profit'].mean():,.2f} |
| Écart-type | ${df['R&D Spend'].std():,.2f} | ${df['Administration'].std():,.2f} | ${df['Marketing Spend'].std():,.2f} | ${df['Profit'].std():,.2f} |
| Min | ${df['R&D Spend'].min():,.2f} | ${df['Administration'].min():,.2f} | ${df['Marketing Spend'].min():,.2f} | ${df['Profit'].min():,.2f} |
| Max | ${df['R&D Spend'].max():,.2f} | ${df['Administration'].max():,.2f} | ${df['Marketing Spend'].max():,.2f} | ${df['Profit'].max():,.2f} |

---

## 2. Analyse de Normalité (Profit)

| Test | Statistique | P-value | Résultat |
|------|-------------|---------|----------|
| Skewness | {skew:.4f} | — | {"✅ Symétrique" if abs(skew) < 0.5 else "⚠️ Asymétrique"} |
| Kurtosis | {kurt:.4f} | — | {"✅ Platykurtique" if kurt < 3 else "⚠️ Leptokurtique"} |
| Shapiro-Wilk | {shap_stat:.4f} | {shap_p:.4f} | {"✅ Normal" if shap_p > 0.05 else "❌ Non Normal"} |
| D'Agostino-Pearson | {norm_stat:.4f} | {norm_p:.4f} | {"✅ Normal" if norm_p > 0.05 else "❌ Non Normal"} |

**Conclusion** : La distribution du Profit est **approximativement normale**.

---

## 3. Corrélations avec le Profit

| Variable | Corrélation (r) | Force |
|----------|-----------------|-------|
| R&D Spend | {df['R&D Spend'].corr(df['Profit']):.4f} | 🟢 Très forte |
| Marketing Spend | {df['Marketing Spend'].corr(df['Profit']):.4f} | 🟡 Forte |
| Administration | {df['Administration'].corr(df['Profit']):.4f} | 🔴 Faible |

---

## 4. Résultats du Modèle (R&D Spend uniquement)

| Métrique | Valeur |
|----------|--------|
| R² (train) | {r2_train:.4f} ({r2_train*100:.2f}%) |
| R² (test) | {r2_test:.4f} ({r2_test*100:.2f}%) |
| RMSE | ${rmse:,.2f} |
| RMSE/σ | {rmse/np.std(y_test):.4f} ({rmse/np.std(y_test)*100:.2f}%) |

### Équation du modèle

```
Profit = {model.intercept_:.2f} + {model.coef_[0]:.4f} × R&D Spend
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
> À lui seul, il explique **{r2_train*100:.1f}%** de la variance du profit (R² train).
"""

    path = os.path.join(save_dir, "analysis_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"   ✅ {path}")


def main():
    print("=" * 60)
    print("📊 GENERATING RESULTS")
    print("=" * 60)

    config = load_config()
    df = load_data(config=config)

    figures_dir = config["output"]["figures_dir"]
    reports_dir = config["output"]["reports_dir"]
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    set_style()

    print("\n🖼️  Generating figures...")
    generate_distribution_plot(df["Profit"], figures_dir)
    generate_boxplot(df["Profit"], figures_dir)
    generate_correlation_heatmap(df, figures_dir)
    generate_scatter_plots(df, figures_dir)
    generate_regression_plot(df, figures_dir)
    generate_residuals_plot(df, figures_dir)

    print("\n📝 Generating report...")
    generate_report(df, reports_dir)

    print("\n" + "=" * 60)
    print("✅ ALL RESULTS GENERATED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
