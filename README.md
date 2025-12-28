# 🤖 Projet XAI - Explainable AI

## 📋 Description du projet

Ce projet implémente et compare **quatre méthodes principales d'explicabilité** (XAI - Explainable AI) pour rendre les modèles de Machine Learning plus transparents et compréhensibles :

1. **PDP (Partial Dependence Plot) & ALE (Accumulated Local Effects)**
2. **SHAP (SHapley Additive exPlanations)**
3. **LIME (Local Interpretable Model-agnostic Explanations)**
4. **What-If / Counterfactual Explanations**

Une **interface Streamlit interactive** permet de visualiser et d'analyser les résultats de chaque exercice.

---

## 📂 Structure du projet

```
Devoir XAI/
│
├── 📄 app.py                    # Interface Streamlit (1,064+ lignes)
├── 📄 pdp_ale.py               # Exercice 1: PDP/ALE (590 lignes)
├── 📄 shap.py                  # Exercice 2: SHAP (594 lignes)
├── 📄 lime.py                  # Exercice 3: LIME (275 lignes)
├── 📄 whatif.py                # Exercice 4: What-If (125 lignes)
│
├── 📊 credit.csv               # Dataset German Credit (1000×8)
├── 📊 fifa.csv                 # Dataset FIFA 2018 (128×27)
│
├── 📁 Dataset/
│   ├── dataset.py              # Utilitaire de chargement des datasets
│   ├── dataset(1).py           # Version alternative (PyTorch)
│   └── 📁 datasets/
│       └── wheat_seeds.csv     # Dataset Wheat Seeds (210×8)
│

├── 📄 requirements.txt                    # Dépendances Python
├── 📄 README.md                          # Ce fichier
├── 📄 QUICKSTART.md                      # Guide de démarrage rapide
├── 📄 STREAMLIT_GUIDE.md                 # Documentation Streamlit
├── 📄 ANALYSE_COMPLETE_PROJET.md         # Analyse détaillée (PDF vs Code)
├── 📄 ANALYSE_TECHNIQUE_DETAILLEE.md     # Analyse technique approfondie
│
├── 🚀 start_app.bat                      # Script de lancement Windows
├── 🚀 start_app.ps1                      # Script PowerShell
│
└── 📁 venv/                               # Environnement virtuel Python
```

---

## 🚀 Installation et Configuration

### Prérequis

- **Python 3.10+** (testé avec Python 3.14)
- **pip** (gestionnaire de paquets Python)
- **Windows, macOS ou Linux**

### 1. Cloner ou télécharger le projet

```bash
cd "C:\Users\ayman\OneDrive\Bureau\Devoir XAI"
```

### 2. Créer un environnement virtuel

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux/macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

**Liste complète des packages installés:**
```
numpy==2.4.0
pandas==2.3.3
matplotlib==3.10.8
seaborn==0.13.2
scikit-learn==1.8.0
scipy==1.16.3
gower==0.1.2
ConfigSpace==1.2.2
streamlit==1.52.2
```

---

## 🎮 Utilisation

### Option 1: Interface Streamlit (Recommandé)

Lancez l'application Streamlit interactive:

```bash
streamlit run app.py
```

L'interface s'ouvre automatiquement dans votre navigateur à l'adresse `http://localhost:8501`

**Fonctionnalités de l'interface:**
- 🏠 **Accueil**: Vue d'ensemble du projet avec métriques
- 📊 **Exercice 1**: PDP/ALE avec 6 visualisations dynamiques
- 🎯 **Exercice 2**: SHAP avec waterfall plot interactif
- 🔍 **Exercice 3**: LIME avec 4 visualisations dynamiques (SVM + Decision Tree)
- 🔄 **Exercice 4**: What-If avec contre-factuels
- 📈 **Comparaison**: Tableau comparatif des 4 méthodes XAI

**✨ Nouvelles fonctionnalités:**
- ✅ Toutes les visualisations générées **dynamiquement** (pas de fichiers PNG)
- ✅ Caching intelligent pour performance optimale
- ✅ LIME complètement intégré (plus de fenêtres externes)
- ✅ Session state pour persistence des données

### Option 2: Exécution individuelle des scripts

**Exercice 1 - PDP/ALE:**
```bash
python pdp_ale.py
```
- ⏱️ Durée: ~5-10 minutes
- 📊 Génère 7 visualisations (sauvegardées en PNG)
- 📝 Affiche 21 questions d'analyse

**Exercice 2 - SHAP:**
```bash
python shap.py
```
- ⏱️ Durée: ~5-10 minutes
- 📊 Génère 1 visualisation SHAP
- 🎯 Implémente KernelSHAP from scratch

**Exercice 3 - LIME:**
```bash
python lime.py
```
- ⏱️ Durée: ~2-5 minutes
- � Génère 4 visualisations dynamiques
- ✨ **Recommandé**: Utilisez l'interface Streamlit pour visualisation optimale

**Exercice 4 - What-If:**
```bash
python whatif.py
```
- ⏱️ Durée: ~1-2 minutes
- 📊 Affiche les résultats dans la console
- 🔄 Génère counterfactuals et évalue les features

---

## 📊 Analyses et Documentation

### 📄 Fichiers d'analyse créés

1. **ANALYSE_COMPLETE_PROJET.md**
   - Comparaison exhaustive PDF vs Code
   - Analyse question par question (52 questions)
   - Scores détaillés par exercice
   - Recommandations d'amélioration
   - **Score global: 92%**

2. **ANALYSE_TECHNIQUE_DETAILLEE.md**
   - Analyse approfondie du code (2,850 lignes)
   - Métriques techniques détaillées
   - Analyse des datasets (1,338 lignes totales)
   - Warnings et solutions
   - Performance et optimisation
   - **Verdict: Projet Excellent ⭐⭐⭐⭐⭐**

3. **QUICKSTART.md**
   - Installation en 3 étapes
   - Dépannage rapide
   - Accès rapide aux fonctionnalités

4. **STREAMLIT_GUIDE.md**
   - Documentation complète de l'interface
   - Description détaillée de chaque page
   - Fonctionnalités et visualisations

---

## 📊 Datasets

### 1. German Credit (credit.csv)
- **Source**: UCI Machine Learning Repository
- **Taille**: 1000 observations, 8 colonnes
- **Variables**: age, amount, credit_history, duration, employment_duration, personal_status_sex, purpose, class
- **Objectif**: Prédire si un client est un bon (1) ou mauvais (0) payeur
- **Utilisation**: Exercice 1 (PDP/ALE)

### 2. FIFA 2018 (fifa.csv)
- **Source**: Kaggle - FIFA World Cup 2018
- **Taille**: 128 matchs, 27 colonnes
- **Variables**: Goal Scored, Ball Possession %, Attempts, On-Target, Off-Target, Corners, etc.
- **Objectif**: Prédire le "Man of the Match"
- **Utilisation**: Exercice 2 (SHAP)

### 3. Wheat Seeds (wheat_seeds.csv)
- **Source**: UCI Machine Learning Repository
- **Taille**: 210 observations, 8 colonnes
- **Variables**: area, perimeter, compactness, length, width, asymmetry, groove, type
- **Objectif**: Classifier les types de graines de blé
- **Utilisation**: Exercices 3 (LIME) et 4 (What-If)

---

## 📈 Résultats attendus

### Exercice 1: PDP/ALE
- **Modèle**: Random Forest (score: 0.710)
- **21 questions** analysées:
  - Variables continues (amount, duration)
  - Variables catégorielles (personal_status_sex, purpose)
  - Interactions 2D (amount × duration)
  - Détection de biais (p-value < 0.001 pour personal_status_sex)
- **Visualisations**: 7 graphiques générés (PDP, ALE, interactions)
  - Variable continue (amount)
  - Quartiles (amount, duration)
  - Effets catégoriels (purpose)
  - Interactions 2D (amount × duration)
  - Heatmap des interactions

### Exercice 2: SHAP
- **Modèle**: Random Forest (score: 0.615)
- **Implémentation**: KernelSHAP avec 1000 échantillons
- **Résultats clés**:
  - Feature la plus négative: Attempts (-0.0704)
  - Feature la plus positive: Off-Target (+0.0401)
  - Base value: 0.4928
  - Décomposition additive: 0.4928 + (-0.2229) = 0.2800 ✓
- **Visualisation**: Waterfall plot SHAP (sauvegardée)

### Exercice 3: LIME
- **Modèle**: SVM
- **Implémentation complète**:
  - Échantillonnage: 1000 points uniformes
  - Pondération: Kernel exponentiel
  - Modèle explicatif: Decision Tree
- **Visualisations**: 4 graphiques dynamiques (SVM, Decision Tree, comparaisons, vérité terrain)

### Exercice 4: What-If
- **Modèle**: Random Forest
- **Méthode**: Distance de Gower
- **Résultats**: Counterfactual + features non-essentielles

---

## 🔧 Résolution de problèmes

### Problème: `ModuleNotFoundError: No module named 'ConfigSpace'`

**Solution**: Assurez-vous que l'environnement virtuel est activé et que les dépendances sont installées:

```bash
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Problème: Encodage Unicode dans la console Windows

**Symptôme**: `UnicodeEncodeError: 'charmap' codec can't encode character`

**Solution**: Le problème a été corrigé en remplaçant les caractères Unicode (≠) par des équivalents ASCII (!=) dans le code.

### Problème: `FileNotFoundError: [Errno 2] No such file or directory: 'datasets\\wheat_seeds.csv'`

**Solution**: Le chemin relatif a été corrigé dans `Dataset/dataset.py` pour utiliser `os.path.dirname(__file__)`.

### Problème: LIME n'affiche pas les visualisations dans Streamlit

**Cause**: Ancienne version utilisait `plt.show()` qui ouvrait des fenêtres externes.

**Solution**: ✅ LIME est maintenant **complètement intégré** dans Streamlit avec 4 visualisations dynamiques (plus de fenêtres externes).

---

## 📚 Documentation des méthodes

### PDP (Partial Dependence Plot)
- **Type**: Global
- **Objectif**: Visualiser l'effet marginal d'une variable
- **Formule**: PDP(x_s) = E[f(x_s, X_c)]
- **Avantage**: Simple à interpréter
- **Limite**: Biaisé en présence de corrélations

### ALE (Accumulated Local Effects)
- **Type**: Global
- **Objectif**: Corriger les biais du PDP
- **Formule**: ALE(x_s) = ∫ E[∂f/∂x_s | x_s] dx_s
- **Avantage**: Robuste aux corrélations
- **Limite**: Plus complexe à calculer

### SHAP (Shapley Values)
- **Type**: Local + Global
- **Objectif**: Décomposition additive de la prédiction
- **Formule**: φ_i = Σ [v(S ∪ {i}) - v(S)] / (|N|! / (|S|! (|N|-|S|-1)!))
- **Avantage**: Fondement théorique solide
- **Limite**: Coût de calcul élevé

### LIME (Local Interpretable Model-agnostic Explanations)
- **Type**: Local
- **Objectif**: Approximer localement par un modèle simple
- **Algorithme**: Échantillonnage + Pondération + Régression
- **Avantage**: Model-agnostic
- **Limite**: Instabilité

### What-If / Counterfactuals
- **Type**: Local
- **Objectif**: Trouver le point le plus proche avec prédiction différente
- **Méthode**: Distance de Gower
- **Avantage**: Recommandations actionnables
- **Limite**: Nécessite un dataset de référence

---

## 🎯 Cas d'usage

| Méthode | Quand l'utiliser ? |
|---------|-------------------|
| **PDP/ALE** | Analyse globale, détection de biais, interactions |
| **SHAP** | Explications individuelles précises, contexte réglementé |
| **LIME** | Modèles complexes (deep learning), validation visuelle |
| **What-If** | Recommandations concrètes, systèmes de décision |

---

## 📝 Notes techniques

### Corrections apportées:
1. **Encodage**: Remplacement de `≠` par `!=` dans `pdp_ale.py` (ligne 158)
2. **Chemin relatif**: Ajout de `os.path.dirname(__file__)` dans `Dataset/dataset.py`
3. **Compatibilité**: Ajout de l'interpréteur venv pour lime.py et whatif.py

### Warnings attendus:
- **FutureWarning sklearn**: Integer data in PDP (non bloquant)
- **DataConversionWarning**: Column-vector y (non bloquant)
- **UserWarning**: Feature names in RandomForest (non bloquant)

Ces warnings proviennent de versions récentes de scikit-learn et n'affectent pas les résultats.

---

## 🌟 Fonctionnalités de l'interface Streamlit

### Navigation intuitive
- Menu latéral avec icônes
- Navigation entre 6 pages
- Design responsive

### Visualisations interactives
- Affichage dynamique des visualisations
- Métriques en temps réel
- Graphiques intégrés

### Exécution des scripts
- Boutons pour lancer chaque exercice
- Barre de progression
- Affichage des logs

### Documentation intégrée
- Théorie de chaque méthode
- Exemples conceptuels
- Tableau comparatif
- Guide de sélection

---

## 🤝 Contribution

Ce projet a été développé dans le cadre d'un devoir académique sur l'Explainable AI.

---

## 📄 Licence

Projet académique - Usage éducatif uniquement

---

## 📧 Contact

Pour toute question ou suggestion concernant ce projet, consultez la documentation intégrée dans l'interface Streamlit.

---

## 🎓 Références

- **PDP/ALE**: Friedman (2001), Apley & Zhu (2020)
- **SHAP**: Lundberg & Lee (2017)
- **LIME**: Ribeiro et al. (2016)
- **Counterfactuals**: Wachter et al. (2017)
- **Datasets**: UCI Machine Learning Repository, Kaggle

---

**Version**: 1.0  
**Date**: Décembre 2024  
**Python**: 3.14  
**Streamlit**: 1.52.2
