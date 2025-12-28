# 📱 Documentation de l'Interface Streamlit

## Vue d'ensemble

L'interface Streamlit fournit une visualisation interactive et intuitive des 4 exercices XAI implémentés dans ce projet.

---

## 🎨 Pages disponibles

### 🏠 Page d'Accueil

**Contenu:**
- Vue d'ensemble du projet XAI
- Métriques clés (4 exercices, 3 datasets, modèles)
- Description des 4 méthodes implémentées
- Information sur les datasets
- Instructions d'utilisation

**Objectif:** 
Fournir un aperçu rapide et complet du projet pour orienter l'utilisateur.

---

### 📊 Exercice 1: PDP/ALE

**Dataset:** German Credit (1000 observations, 7 features)  
**Modèle:** Random Forest (score: 0.710)

**Sections:**

1. **Métriques du modèle**
   - Nombre d'observations
   - Nombre de features
   - Score du Random Forest

2. **Exécution interactive**
   - Bouton "Exécuter l'analyse PDP/ALE"
   - Barre de progression
   - Affichage des logs en temps réel

3. **Partie 1: Variables Continues**
   - Question 1: PDP pour 'amount'
   - Question 3: Effets par quartiles (amount, duration)

4. **Partie 2: Variables Catégorielles**
   - Question 8: Effets de 'purpose'

5. **Partie 3: Analyse des Interactions**
   - Question 10: PDP 2D (amount × duration)
   - Question 13: Heatmap des interactions

6. **Résumé des 21 questions**
   - Liste complète dans un expander

**Visualisations affichées:**
- PDP pour 'amount'
- Quartiles pour 'amount' et 'duration'
- Effets de la variable 'purpose'
- PDP 2D (amount × duration)
- Heatmap des interactions
- ALE pour 'amount'

---

### 🎯 Exercice 2: SHAP

**Dataset:** FIFA 2018 (128 matchs, 17 features)  
**Modèle:** Random Forest (score: 0.615)

**Sections:**

1. **Métriques du modèle**

2. **Théorie SHAP** (dans un expander)
   - Définition de SHAP
   - Propriétés clés
   - Interprétation des valeurs
   - Explication de KernelSHAP

3. **Visualisation SHAP**
   - Affichage du waterfall plot
   - Décomposition additive des contributions

4. **Résultats KernelSHAP**
   - Feature la plus positive: Off-Target (+0.0401)
   - Feature la plus négative: Attempts (-0.0704)
   - Base value: 0.4928
   - Vérification de la somme: 0.4928 + (-0.2229) = 0.2800 ✓

5. **Questions d'interprétation** (3 expanders)
   - Que signifie une valeur SHAP positive ?
   - Que signifie une valeur SHAP négative ?
   - Différence entre importance locale et globale ?

**Visualisation affichée:**
- Waterfall plot SHAP avec décomposition additive

---

### 🔍 Exercice 3: LIME (Wheat Seeds)

**Dataset:** Wheat Seeds (210 observations)  
**Features utilisées:** compactness (index 2), width (index 4)  
**Modèle:** SVM avec kernel RBF  
**Point d'intérêt:** [0.31, 0.37]

**Sections:**

1. **Théorie LIME** (dans un expander)
   - Principe de l'approximation locale
   - Échantillonnage et pondération
   - Modèle explicatif (Decision Tree)
   - Différence avec explications globales

2. **Exécution LIME**
   - Bouton "🚀 Exécuter LIME"
   - Chargement du dataset Wheat Seeds
   - Normalisation des features
   - Entraînement SVM
   - Génération de 1000 points échantillonnés
   - Pondération avec kernel exponentiel (sigma=0.25)
   - Entraînement Decision Tree (max_depth=3)

3. **Visualisations dynamiques** (4 graphiques)
   - **SVM Original**: Surface de décision + points échantillonnés
   - **Decision Tree Explainer**: Approximation locale avec poids
   - **Comparaison côte à côte**: SVM vs Tree avec visualisation des poids
   - **Graphique complet**: Vue d'ensemble (subplot 1×2)

4. **Interprétations**
   - Comment l'arbre approxime localement le SVM
   - Zones de confiance haute (proches du point d'intérêt)
   - Impact des poids sur la qualité de l'approximation
   - Limites de LIME observables

**Caractéristiques techniques:**
- ✅ **Plus de fenêtres externes** (plt.show() → st.pyplot())
- ✅ Génération dynamique avec contourf plots
- ✅ Couleurs classes: {0:'purple', 1:'green', 2:'orange'}
- ✅ Taille points ∝ poids (weights × 100)
- ✅ Point d'intérêt en rouge avec étoile
- ✅ Session state pour persistence

---

### 🔍 Exercice 3: LIME

**Dataset:** Wheat Seeds (210 observations, 2 features)  
**Modèle:** SVM

**Sections:**

1. **Métriques du modèle**

2. **Théorie LIME** (dans un expander)
   - Définition de LIME
   - Algorithme en 3 étapes
   - Avantages et limites

3. **Exécution intégrée** ✨
   - Bouton "Exécuter LIME"
   - **4 visualisations dynamiques** générées dans Streamlit:
     1. **SVM Original (avec point d'intérêt)**
     2. **Decision Tree Explainer**
     3. **Comparaison côte-à-côte**
     4. **Vérité terrain pour évaluation**

4. **Fonctions implémentées**
   - `sample_points()`: Échantillonnage uniforme (1,000 points)
   - `weight_points()`: Kernel exponentiel (kernel_width=0.5)
   - `fit_explainer_model()`: Decision Tree local

5. **Concept visuel**
   - Diagramme ASCII expliquant le processus

**Caractéristiques techniques:**
- ✅ **Plus de fenêtres externes** (plt.show() → st.pyplot())
- ✅ Génération dynamique avec contourf plots
- ✅ Couleurs classes: {0:'purple', 1:'green', 2:'orange'}
- ✅ Taille points ∝ poids (weights × 100)
- ✅ Point d'intérêt en rouge avec étoile
- ✅ Session state pour persistence

---

### 🔄 Exercice 4: What-If

**Dataset:** Wheat Seeds (210 observations, 7 features)  
**Modèle:** Random Forest

**Sections:**

1. **Métriques du modèle**

2. **Théorie des Counterfactuals** (dans un expander)
   - Définition
   - Algorithme en 3 étapes
   - Évaluation des features essentielles
   - Utilité

3. **Exécution interactive**
   - Bouton "Exécuter What-If"
   - Parsing et affichage des résultats bruts
   - Instance d'intérêt vs Counterfactual trouvé
   - Features non-essentielles

4. **Fonctions implémentées**
   - `generate_whatif()`: Génération du counterfactual
   - `evaluate_counterfactual()`: Évaluation des features

5. **Exemple conceptuel**
   - Diagramme ASCII du processus

---

### 📈 Comparaison des Méthodes

**Sections:**

1. **Tableau comparatif**
   - Colonnes: Méthode, Scope, Model-Agnostic, Interprétabilité, Coût calcul, Robustesse, Use Case
   - Comparaison des 4 méthodes

2. **Détails par méthode** (4 onglets)
   - PDP/ALE: Avantages vs Limites
   - SHAP: Avantages vs Limites
   - LIME: Avantages vs Limites
   - What-If: Avantages vs Limites

3. **Guide de décision**
   - "Quelle méthode choisir ?"
   - Recommandations selon le contexte

4. **Conclusion**
   - Les méthodes sont complémentaires
   - Approche combinée recommandée

---

## 🎨 Design et UX

### Thème visuel
- **Couleur principale:** Bleu (#1f77b4)
- **Background cards:** Gris clair (#f0f2f6)
- **Métriques:** Bleu clair (#e8f4f8)

### Éléments d'interface

**Sidebar:**
- Logo/placeholder en haut
- Titre "Navigation"
- Radio buttons pour les pages
- Info box en bas

**Métriques:**
- Cards avec `st.metric()`
- Layout en colonnes (col1, col2, col3, col4)

**Boutons d'exécution:**
- Icône 🔄
- Texte descriptif
- Spinner pendant l'exécution
- Messages de succès/erreur

**Expanders:**
- Pour la théorie (📚 Comprendre...)
- Pour les détails techniques
- Pour les logs d'exécution

**Images:**
- `use_container_width=True` (ou `width='stretch'` dans futures versions)
- Organisation en colonnes pour comparaisons

---

## ⚙️ Fonctionnalités techniques

### Exécution des scripts

```python
result = subprocess.run(
    [sys.executable, "script.py"],
    capture_output=True,
    text=True,
    timeout=300
)
```

**Gestion:**
- Timeout de 300 secondes (5 minutes)
- Capture stdout et stderr
- Affichage des logs dans un expander
- Messages de succès/erreur

### Affichage conditionnel

```python
if os.path.exists("visualisation.png"):
    st.image("visualisation.png")
else:
    st.warning("⚠️ Exécutez d'abord l'analyse")
```

### Organisation du contenu

- **Markdown:** Pour les explications textuelles
- **Colonnes:** Pour les layouts côte à côte
- **Tabs:** Pour regrouper des contenus similaires
- **Expanders:** Pour masquer les détails optionnels

---

## 🚀 Lancement de l'application

### Commande de base
```bash
streamlit run app.py
```

### Avec l'environnement virtuel
```bash
.\venv\Scripts\streamlit.exe run app.py
```

### Options de configuration
```bash
# Changer le port
streamlit run app.py --server.port 8502

# Mode sombre
streamlit run app.py --theme.base dark

# Désactiver l'auto-reload
streamlit run app.py --server.runOnSave false
```

---

## 🔧 Personnalisation

### Modifier les couleurs

Éditez le CSS dans `app.py`:

```python
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #YOUR_COLOR;
    }
    </style>
""", unsafe_allow_html=True)
```

### Ajouter une nouvelle page

1. Ajouter une option dans le radio du sidebar:
```python
page = st.radio("Choisir un exercice:", 
    [..., "🆕 Nouvelle page"])
```

2. Ajouter la condition:
```python
elif page == "🆕 Nouvelle page":
    st.header("Ma nouvelle page")
    # Contenu...
```

### Modifier les visualisations

Changez les chemins des images dans les `if os.path.exists()`.

---

## 📊 Métriques et performances

### Temps de chargement
- **Interface:** < 1 seconde
- **Images:** Instantané (si déjà générées)
- **Exécution scripts:** 1-10 minutes selon l'exercice

### Ressources
- **RAM:** ~100-200 MB pour Streamlit
- **CPU:** Faible (sauf pendant exécution des scripts)
- **Stockage:** ~50 MB (dépendances + images)

---

## 🐛 Débogage

### Mode debug Streamlit

```bash
streamlit run app.py --logger.level=debug
```

### Logs de l'application

Les logs s'affichent dans le terminal où Streamlit a été lancé.

### Erreurs communes

**ImportError protobuf:**
```bash
# Utiliser l'exécutable du venv
.\venv\Scripts\streamlit.exe run app.py
```

**Port déjà utilisé:**
```bash
# Tuer les processus
taskkill /F /IM streamlit.exe
# Ou changer de port
streamlit run app.py --server.port 8502
```

**Images non trouvées:**
- Vérifier que les scripts ont été exécutés
- Vérifier les chemins avec `os.path.exists()`

---

## 📚 Ressources

**Documentation Streamlit:**
- https://docs.streamlit.io/

**API Reference:**
- https://docs.streamlit.io/library/api-reference

**Components:**
- https://streamlit.io/components

---

## 🎯 Améliorations futures possibles

1. **Cache des résultats** avec `@st.cache_data`
2. **Upload de fichiers** pour tester sur d'autres datasets
3. **Paramètres configurables** (nombre d'échantillons, etc.)
4. **Export des résultats** en PDF
5. **Mode comparaison côte à côte** des méthodes
6. **Animations** pour les processus d'explication
7. **Mode interactif** pour sélectionner les points à expliquer

---

**Version:** 1.0  
**Date:** Décembre 2024  
**Framework:** Streamlit 1.52.2
