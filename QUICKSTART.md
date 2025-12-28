# 🚀 Guide de Démarrage Rapide

## Installation en 3 étapes

### 1️⃣ Créer l'environnement virtuel

**Windows PowerShell:**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux/macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2️⃣ Installer les dépendances

```bash
pip install -r requirements.txt
```

**⏱️ Temps d'installation:** ~2-3 minutes

### 3️⃣ Lancer l'interface Streamlit

**Option A - Script de lancement (Windows):**
- Double-cliquez sur `start_app.bat`
- Ou exécutez `.\start_app.ps1` dans PowerShell

**Option B - Ligne de commande:**
```bash
.\venv\Scripts\streamlit.exe run app.py
```

**Option C - Depuis l'environnement activé:**
```bash
streamlit run app.py
```

---

## 🎯 Accès rapide

Une fois lancé, l'interface est accessible à:
- 🏠 **Local**: http://localhost:8501
- 🌐 **Réseau**: http://192.168.1.22:8501 (votre IP locale)

---

## 📝 Exécution des exercices individuels

Si vous préférez exécuter les scripts Python directement:

```bash
# Activer l'environnement
.\venv\Scripts\Activate.ps1

# Exercice 1 (PDP/ALE) - ~5-10 min
python pdp_ale.py

# Exercice 2 (SHAP) - ~5-10 min
python shap.py

# Exercice 3 (LIME) - ~2-5 min
python lime.py

# Exercice 4 (What-If) - ~1-2 min
python whatif.py
```

---

## 📚 Documentation Disponible

- **README.md**: Documentation complète du projet
- **STREAMLIT_GUIDE.md**: Guide détaillé de l'interface
- **ANALYSE_COMPLETE_PROJET.md**: Analyse exhaustive (52 questions)
- **ANALYSE_TECHNIQUE_DETAILLEE.md**: Analyse technique approfondie

---

## ✨ Nouveautés

### Améliorations récentes:
- ✅ **LIME intégré complètement** (plus de fenêtres externes)
- ✅ **Visualisations dynamiques** (pas de fichiers PNG)
- ✅ **4 visualisations LIME** : SVM original, Decision Tree, comparaisons
- ✅ **Caching optimisé** avec @st.cache_data
- ✅ **Session state** pour persistence des données

---

## 🆘 Dépannage rapide

### Problème: `streamlit: command not found`
**Solution:** Utilisez l'exécutable du venv:
```bash
.\venv\Scripts\streamlit.exe run app.py
```

### Problème: `ModuleNotFoundError`
**Solution:** Vérifiez que l'environnement est activé:
```bash
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Problème: Erreur d'import protobuf
**Solution:** Utilisez l'exécutable streamlit du venv (pas celui global)

### Problème: Port 8501 déjà utilisé
**Solution:** Arrêtez l'ancienne instance ou changez le port:
```bash
streamlit run app.py --server.port 8502
```

---

## 📂 Structure des fichiers

```
Devoir XAI/
├── app.py              # Interface Streamlit ⭐
├── pdp_ale.py         # Exercice 1
├── shap.py            # Exercice 2
├── lime.py            # Exercice 3
├── whatif.py          # Exercice 4
├── credit.csv         # Dataset 1
├── fifa.csv           # Dataset 2
├── Dataset/
│   └── datasets/
│       └── wheat_seeds.csv  # Dataset 3
├── requirements.txt   # Dépendances
├── README.md          # Documentation complète
└── QUICKSTART.md      # Ce fichier
```

---

## 🎓 Navigation dans l'interface

1. **🏠 Accueil** - Vue d'ensemble
2. **📊 Exercice 1** - PDP/ALE sur German Credit
3. **🎯 Exercice 2** - SHAP sur FIFA 2018
4. **🔍 Exercice 3** - LIME sur Wheat Seeds
5. **🔄 Exercice 4** - What-If sur Wheat Seeds
6. **📈 Comparaison** - Tableau comparatif

---

## ✅ Checklist de vérification

- [ ] Python 3.10+ installé
- [ ] Environnement virtuel créé (`venv/`)
- [ ] Dépendances installées (`pip install -r requirements.txt`)
- [ ] Streamlit lance sans erreur
- [ ] Interface accessible dans le navigateur
- [ ] Datasets présents (`credit.csv`, `fifa.csv`, `wheat_seeds.csv`)

---

## 🎉 C'est parti!

Vous êtes maintenant prêt à explorer les méthodes XAI!

**Commencez par la page d'accueil** pour une vue d'ensemble, puis naviguez vers chaque exercice selon votre intérêt.

**Bon apprentissage! 🚀**
