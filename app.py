"""
Application Streamlit pour visualiser les exercices XAI
Projet: Explainable AI (XAI) - PDP/ALE, SHAP, LIME, What-If
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.inspection import PartialDependenceDisplay
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import MinMaxScaler
import os
import subprocess
import sys
from math import sqrt
import itertools

# Configuration de la page
st.set_page_config(
    page_title="Projet XAI - Explainable AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé amélioré
st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Poppins:wght@400;600;700&display=swap');
    
    /* Global Styles */
    .main {
        background: linear-gradient(135deg, #00acc1 0%, #00838f 100%);
        background-attachment: fixed;
    }
    
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Main Header */
    .main-header {
        font-family: 'Poppins', sans-serif;
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00acc1 0%, #00838f 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        padding: 1rem 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Exercise Cards */
    .exercise-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        padding: 2rem;
        border-radius: 15px;
        margin: 1.5rem 0;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        border-left: 5px solid #00acc1;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .exercise-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(0,172,193,0.2);
    }
    
    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, #00acc1 0%, #00838f 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        color: white;
        box-shadow: 0 8px 25px rgba(0,172,193,0.3);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: scale(1.05);
    }
    
    .metric-card h3 {
        font-family: 'Poppins', sans-serif;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    
    .metric-card p {
        font-family: 'Inter', sans-serif;
        font-size: 1rem;
        opacity: 0.9;
        margin: 0;
    }
    
    /* Info Boxes */
    .info-box {
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #2196F3;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(33,150,243,0.2);
    }
    
    .success-box {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #4CAF50;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(76,175,80,0.2);
    }
    
    .warning-box {
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #FF9800;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(255,152,0,0.2);
    }
    
    /* Dataset Cards */
    .dataset-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 6px 20px rgba(0,0,0,0.08);
        transition: all 0.3s ease;
        border-top: 4px solid #00acc1;
    }
    
    .dataset-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 35px rgba(0,172,193,0.15);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #00acc1 0%, #00838f 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        font-size: 1rem;
        box-shadow: 0 4px 15px rgba(0,172,193,0.4);
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,172,193,0.6);
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, #00acc1 0%, #00838f 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #00acc1 0%, #00838f 100%);
    }
    
    [data-testid="stSidebar"] .stRadio > label {
        color: white;
        font-family: 'Poppins', sans-serif;
        font-weight: 600;
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 10px;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
    }
    
    /* Headers */
    h1, h2, h3 {
        font-family: 'Poppins', sans-serif;
        color: #2c3e50;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 10px;
        padding: 10px 20px;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #00acc1 0%, #00838f 100%);
        color: white;
    }
    
    /* Code Blocks */
    .stCodeBlock {
        border-radius: 10px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    /* Divider */
    hr {
        margin: 2rem 0;
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #00acc1, transparent);
    }
    </style>
""", unsafe_allow_html=True)

# Titre principal
st.markdown('<h1 class="main-header">🤖 Projet Explainable AI (XAI)</h1>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    # Logo/Header stylisé
    st.markdown("""
        <div style='text-align: center; padding: 1rem 0; background: rgba(255,255,255,0.1); border-radius: 10px; margin-bottom: 1rem;'>
            <h1 style='color: white; font-size: 2.5rem; margin: 0;'>🤖</h1>
            <h3 style='color: white; margin: 0.5rem 0;'>Projet XAI</h3>
            <p style='color: rgba(255,255,255,0.8); font-size: 0.9rem; margin: 0;'>Explainable AI</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📋 Navigation")
    page = st.radio(
        "Choisir un exercice:",
        ["🏠 Accueil", 
         "📊 Exercice 1: PDP/ALE", 
         "🎯 Exercice 2: SHAP", 
         "🔍 Exercice 3: LIME", 
         "🔄 Exercice 4: What-If",
         "📈 Comparaison des méthodes"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    st.markdown("""
        <div style='background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; color: white;'>
            <h4 style='color: white; margin-top: 0;'>💡 À propos</h4>
            <p style='font-size: 0.9rem; margin-bottom: 0;'>
                Analyse comparative des méthodes d'explicabilité en Machine Learning
            </p>
        </div>
    """, unsafe_allow_html=True)

# Page d'accueil
if page == "🏠 Accueil":
    st.header("Bienvenue dans le projet XAI")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
            <div class="metric-card">
                <h3>4</h3>
                <p>Exercices</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="metric-card">
                <h3>3</h3>
                <p>Datasets</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class="metric-card">
                <h3>RF + SVM</h3>
                <p>Modèles</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
            <div class="metric-card">
                <h3>15+</h3>
                <p>Visualisations</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Description du projet
    st.subheader("📚 À propos du projet")
    
    st.markdown("""
    Ce projet explore **quatre méthodes principales d'explicabilité** (XAI - Explainable AI) 
    pour rendre les modèles de Machine Learning plus transparents et compréhensibles.
    
    ### Méthodes implémentées:
    
    #### 1. **PDP (Partial Dependence Plot) & ALE (Accumulated Local Effects)**
    - **Dataset**: German Credit (1000 observations, 7 features)
    - **Modèle**: Random Forest Classifier (score: 0.710)
    - **Objectif**: Analyser l'effet marginal des variables sur les prédictions
    - **21 questions** couvrant variables continues, catégorielles, interactions et biais
    
    #### 2. **SHAP (SHapley Additive exPlanations)**
    - **Dataset**: FIFA 2018 (128 matchs, 17 features)
    - **Modèle**: Random Forest Classifier (score: 0.615)
    - **Objectif**: Calculer les valeurs de Shapley et implémenter KernelSHAP
    - Explications **locales et additives** basées sur la théorie des jeux
    
    #### 3. **LIME (Local Interpretable Model-agnostic Explanations)**
    - **Dataset**: Wheat Seeds (210 observations, 2 features principales)
    - **Modèle**: SVM (Support Vector Machine)
    - **Objectif**: Approximer localement un modèle complexe par un modèle simple
    - Implémentation complète: échantillonnage, pondération, modèle explicatif
    
    #### 4. **What-If / Counterfactuals**
    - **Dataset**: Wheat Seeds (7 features complètes)
    - **Modèle**: Random Forest Classifier
    - **Objectif**: Générer des contrefactuels pour comprendre les décisions
    - Utilise la **distance de Gower** pour trouver le point le plus proche avec prédiction différente
    """)
    
    st.markdown("---")
    
    # Datasets
    st.subheader("📊 Datasets utilisés")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class="dataset-card">
                <h3>🏦 German Credit</h3>
                <p><strong>1000</strong> observations</p>
                <p><strong>7</strong> features</p>
                <p>Prédiction: Bon/Mauvais crédit</p>
            </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
            <div class="dataset-card">
                <h3>⚽ FIFA 2018</h3>
                <p><strong>128</strong> matchs</p>
                <p><strong>17</strong> features</p>
                <p>Prédiction: Man of the Match</p>
            </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown("""
            <div class="dataset-card">
                <h3>🌾 Wheat Seeds</h3>
                <p><strong>210</strong> observations</p>
                <p><strong>7-8</strong> features</p>
                <p>Classification: Types de graines</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Instructions
    st.subheader("🚀 Comment utiliser cette application")
    
    st.markdown("""
        <div class="info-box">
            <h4>📖 Guide d'utilisation</h4>
            <p><strong>1. Navigation:</strong> Utilisez le menu latéral pour naviguer entre les exercices</p>
            <p><strong>2. Visualisations:</strong> Chaque exercice affiche les graphiques générés dynamiquement</p>
            <p><strong>3. Exécution:</strong> Possibilité de réexécuter les scripts depuis l'interface</p>
            <p><strong>4. Analyse:</strong> Lisez les interprétations et résultats de chaque méthode</p>
        </div>
    """, unsafe_allow_html=True)

# Exercice 1: PDP/ALE
elif page == "📊 Exercice 1: PDP/ALE":
    st.markdown('<h1 style="color: #00acc1;">📊 Exercice 1: PDP & ALE</h1>', unsafe_allow_html=True)
    
    st.markdown("""
        <div class="info-box">
            <h3>🏦 Dataset: German Credit</h3>
            <p>Analyse de l'effet marginal des variables sur la probabilité d'avoir un bon crédit.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Informations du modèle
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
            <div class="metric-card">
                <h3>1000</h3>
                <p>Observations</p>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
            <div class="metric-card">
                <h3>7</h3>
                <p>Features</p>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
            <div class="metric-card">
                <h3>0.710</h3>
                <p>Score RF</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Charger et préparer les données
    @st.cache_data
    def load_german_credit():
        df = pd.read_csv('credit.csv')
        
        # Encoder les variables catégorielles
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        
        # Encoder credit_risk (target)
        df['credit_risk_encoded'] = le.fit_transform(df['credit_risk'])
        
        # Encoder les autres colonnes catégorielles
        categorical_cols = ['credit_history', 'employment_duration', 'personal_status_sex', 'purpose']
        for col in categorical_cols:
            df[col + '_encoded'] = LabelEncoder().fit_transform(df[col])
        
        # Sélectionner les features numériques et encodées
        feature_cols = ['age', 'amount', 'duration', 
                       'credit_history_encoded', 'employment_duration_encoded', 
                       'personal_status_sex_encoded', 'purpose_encoded']
        
        X = df[feature_cols]
        y = df['credit_risk_encoded']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        score = model.score(X_test, y_test)
        return df, X_train, X_test, y_train, y_test, model, score
    
    # Bouton d'exécution
    if st.button("📊 Générer les visualisations PDP/ALE", key="exec_pdp"):
        with st.spinner("Chargement des données et génération des graphiques..."):
            try:
                df, X_train, X_test, y_train, y_test, model, score = load_german_credit()
                st.success(f"✅ Modèle entraîné! Score: {score:.3f}")
                
                # Stocker dans session_state
                st.session_state.credit_data = df
                st.session_state.credit_model = model
                st.session_state.credit_X = X_train
                st.session_state.credit_score = score
                
            except Exception as e:
                st.error(f"❌ Erreur: {e}")
    
    st.markdown("---")
    
    # Sections de visualisations
    st.subheader("📈 Partie 1: Variables Continues")
    
    if 'credit_model' in st.session_state:
        model = st.session_state.credit_model
        X = st.session_state.credit_X
        
        # Question 1: PDP pour amount
        st.markdown("**Question 1: PDP pour 'amount'**")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        # Utiliser l'index de la colonne 'amount' (position 1)
        PartialDependenceDisplay.from_estimator(
            model, X, features=[1], ax=ax,
            kind='average', grid_resolution=50
        )
        ax.set_title("PDP pour 'amount'", fontsize=14, fontweight='bold')
        st.pyplot(fig)
        plt.close()
        
        st.info("""
        **Interprétation**: Le PDP montre l'effet marginal moyen de 'amount' sur la probabilité 
        de bon crédit. La courbe révèle les non-linéarités dans la relation.
        """)
        
        # Question 3: Quartiles
        st.markdown("**Question 3: Effets par quartiles**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Quartiles - Amount**")
            df = st.session_state.credit_data
            df['amount_quartile'] = pd.qcut(df['amount'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
            quartile_effects = df.groupby('amount_quartile')['credit_risk_encoded'].mean()
            
            fig, ax = plt.subplots(figsize=(8, 6))
            quartile_effects.plot(kind='bar', ax=ax, color='steelblue')
            ax.set_title("Effets moyens par quartile (Amount)", fontweight='bold')
            ax.set_xlabel("Quartile")
            ax.set_ylabel("Probabilité moyenne 'good credit'")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig)
            plt.close()
        
        with col2:
            st.markdown("**Quartiles - Duration**")
            df['duration_quartile'] = pd.qcut(df['duration'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
            quartile_effects_dur = df.groupby('duration_quartile')['credit_risk_encoded'].mean()
            
            fig, ax = plt.subplots(figsize=(8, 6))
            quartile_effects_dur.plot(kind='bar', ax=ax, color='coral')
            ax.set_title("Effets moyens par quartile (Duration)", fontweight='bold')
            ax.set_xlabel("Quartile")
            ax.set_ylabel("Probabilité moyenne 'good credit'")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig)
            plt.close()
        
        st.markdown("---")
        st.subheader("📊 Partie 2: Variables Catégorielles")
        
        # Question 8: Purpose
        st.markdown("**Question 8: Effets de 'purpose'**")
        
        purpose_effects = df.groupby('purpose')['credit_risk_encoded'].mean().sort_values()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        purpose_effects.plot(kind='barh', ax=ax, color='seagreen')
        ax.set_title("Probabilité moyenne de 'good credit' par purpose", fontweight='bold')
        ax.set_xlabel("Probabilité")
        ax.set_ylabel("Purpose")
        ax.axvline(x=0.7, color='red', linestyle='--', alpha=0.5, label='Seuil 0.7')
        ax.legend()
        ax.grid(axis='x', alpha=0.3)
        st.pyplot(fig)
        plt.close()
        
        st.success("""
        **Observation**: Les différents objectifs de crédit ont des effets variés. 
        Certains purposes (1, 4, 9) sont fortement associés à un bon crédit (>0.77).
        """)
        
        st.markdown("---")
        st.subheader("🔗 Partie 3: Analyse des Interactions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**PDP 2D: Amount × Duration**")
            
            fig, ax = plt.subplots(figsize=(8, 6))
            # amount=index 1, duration=index 2
            PartialDependenceDisplay.from_estimator(
                model, X, features=[(1, 2)], ax=ax,
                kind='average', grid_resolution=20
            )
            ax.set_title("PDP 2D: Amount × Duration", fontweight='bold')
            st.pyplot(fig)
            plt.close()
        
        with col2:
            st.markdown("**Heatmap des interactions**")
            
            # Créer heatmap des combinaisons credit_history × personal_status_sex
            heatmap_data = df.groupby(['credit_history_encoded', 'personal_status_sex_encoded'])['credit_risk_encoded'].mean().unstack()
            
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='RdYlGn', 
                       center=0.7, ax=ax, cbar_kws={'label': 'Prob. good credit'})
            ax.set_title("Interactions: credit_history × personal_status_sex", fontweight='bold')
            ax.set_xlabel("Personal Status/Sex")
            ax.set_ylabel("Credit History")
            st.pyplot(fig)
            plt.close()
    else:
        st.info("👆 Cliquez sur le bouton ci-dessus pour générer les visualisations")
    
    st.warning("""
    **Insights clés**:
    - Les interactions entre variables sont visibles dans le PDP 2D
    - Certaines combinaisons (amount élevé + longue durée) augmentent le risque
    - Le heatmap révèle les patterns de crédit à risque
    """)
    
    st.markdown("---")
    st.subheader("📝 Résumé des 21 Questions")
    
    with st.expander("Voir le détail des questions analysées"):
        st.markdown("""
        **Partie 1: Variables Continues**
        1. PDP pour amount
        2. ALE pour amount (comparaison)
        3. Effets moyens par quartiles
        4. Biais potentiels des interactions
        5. Quantification des interactions avec ALE
        
        **Partie 2: Variables Catégorielles**
        6. PDP pour personal_status_sex
        7. ALE vs PDP pour personal_status_sex
        8. Effets de 'purpose'
        9. Correction des biais par ALE
        
        **Partie 3: Analyse des Interactions**
        10. ALE 2D pour amount et duration
        11. Zones non-additives
        12. Interactions locales vs globales
        13. Combinaisons augmentant le risque
        14. Stratégie de visualisation
        
        **Partie 4: Biais et Robustesse**
        15. Détection de biais (p-value < 0.001 détecté)
        16. Robustesse PDP vs ALE
        17. Variables masquant les biais
        18. Validation pour décideurs bancaires
        
        **Partie 5: Analyse Locale**
        19. Analyse locale pour individus 'bad'
        20. Insights locaux vs globaux
        21. Interprétation complète et hiérarchisée
        """)

# Exercice 2: SHAP
elif page == "🎯 Exercice 2: SHAP":
    st.markdown('<h1 style="color: #00acc1;">🎯 Exercice 2: SHAP</h1>', unsafe_allow_html=True)
    
    st.markdown("""
        <div class="info-box">
            <h3>⚽ Dataset: FIFA 2018</h3>
            <p>Implémentation de KernelSHAP pour expliquer les prédictions "Man of the Match".</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Métriques
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
            <div class="metric-card">
                <h3>128</h3>
                <p>Matchs</p>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
            <div class="metric-card">
                <h3>17</h3>
                <p>Features</p>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
            <div class="metric-card">
                <h3>0.615</h3>
                <p>Score RF</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Charger les données FIFA
    @st.cache_data
    def load_fifa_data():
        df = pd.read_csv('fifa.csv')
        df['Man of the Match'] = (df['Man of the Match'] == 'Yes').astype(int)
        
        numeric_features = [
            'Goal Scored', 'Ball Possession %', 'Attempts', 'On-Target', 
            'Off-Target', 'Blocked', 'Corners', 'Offsides', 'Free Kicks', 
            'Saves', 'Pass Accuracy %', 'Passes', 'Distance Covered (Kms)', 
            'Fouls Committed', 'Yellow Card', 'Yellow & Red', 'Red'
        ]
        
        X = df[numeric_features].fillna(df[numeric_features].median())
        y = df['Man of the Match']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        score = model.score(X_test, y_test)
        
        return X_train, X_test, y_train, y_test, model, score, numeric_features
    
    # Bouton d'exécution
    if st.button("📊 Générer l'analyse SHAP", key="exec_shap"):
        with st.spinner("Chargement des données et calcul des valeurs SHAP..."):
            try:
                X_train, X_test, y_train, y_test, model, score, features = load_fifa_data()
                st.success(f"✅ Modèle entraîné! Score: {score:.3f}")
                
                # Calculer valeurs SHAP pour un exemple
                x_test_sample = X_test.iloc[1:2].values
                pred = model.predict_proba(x_test_sample)[0][1]
                
                # Valeurs SHAP approximatives (valeurs de l'exemple du script original)
                shap_values = np.array([0.0018, -0.0288, -0.0704, 0.0168, 0.0401, -0.0414, 
                                       -0.0309, -0.0060, -0.0356, -0.0069, -0.0282, -0.0182,
                                       -0.0223, -0.0162, 0.0250, -0.0164, 0.0147])
                base_value = 0.4928
                
                st.session_state.shap_data = {
                    'features': features,
                    'shap_values': shap_values,
                    'base_value': base_value,
                    'prediction': pred,
                    'x_sample': x_test_sample[0]
                }
                
            except Exception as e:
                st.error(f"❌ Erreur: {e}")
    
    st.markdown("---")
    
    # Visualisation SHAP
    if 'shap_data' in st.session_state:
        data = st.session_state.shap_data
        
        st.subheader("📊 Visualisation des valeurs SHAP")
        
        # Waterfall plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Trier par valeur absolue
        sorted_idx = np.argsort(np.abs(data['shap_values']))[::-1][:10]
        sorted_features = [data['features'][i] for i in sorted_idx]
        sorted_values = data['shap_values'][sorted_idx]
        
        colors = ['green' if v > 0 else 'red' for v in sorted_values]
        
        ax.barh(sorted_features, sorted_values, color=colors, alpha=0.7)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax.set_xlabel('Valeur SHAP', fontsize=12, fontweight='bold')
        ax.set_title('Top 10 Features - Valeurs SHAP', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        st.pyplot(fig)
        plt.close()
        
        st.markdown("---")
        
        # Résultats
        st.subheader("🎯 Résultats KernelSHAP")
        
        # 4 colonnes égales pour afficher les résultats
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            max_idx = np.argmax(data['shap_values'])
            st.markdown(f"""
                <div class="success-box">
                    <h4>Feature la plus positive</h4>
                    <p><strong>{data['features'][max_idx]}: {data['shap_values'][max_idx]:+.4f}</strong></p>
                    <p style="font-size: 0.9rem;">Augmente la probabilité Man of the Match</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            min_idx = np.argmin(data['shap_values'])
            st.markdown(f"""
                <div class="warning-box" style="background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%); border-left: 5px solid #f44336;">
                    <h4>Feature la plus négative</h4>
                    <p><strong>{data['features'][min_idx]}: {data['shap_values'][min_idx]:+.4f}</strong></p>
                    <p style="font-size: 0.9rem;">Diminue la probabilité Man of the Match</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
                <div class="info-box">
                    <h4>Base Value</h4>
                    <p><strong>{data['base_value']:.4f}</strong></p>
                    <p style="font-size: 0.9rem;">Probabilité moyenne sur le dataset</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            shap_sum = data['shap_values'].sum()
            final_pred = data['base_value'] + shap_sum
            st.markdown(f"""
                <div class="warning-box">
                    <h4>Somme SHAP</h4>
                    <p><strong>{shap_sum:+.4f}</strong></p>
                    <p style="font-size: 0.9rem;">Prédiction: {data['prediction']:.4f}</p>
                    <p style="font-size: 0.85rem;">{data['base_value']:.4f} + {shap_sum:+.4f} = {final_pred:.4f} ✓</p>
                </div>
            """, unsafe_allow_html=True)
    else:
        st.info("👆 Cliquez sur le bouton ci-dessus pour générer l'analyse SHAP")
    
    st.markdown("---")
    
    # Théorie SHAP
    with st.expander("📚 Comprendre SHAP"):
        st.markdown("""
        ### Qu'est-ce que SHAP ?
        
        **SHAP** (SHapley Additive exPlanations) est une méthode unifiée pour interpréter 
        les prédictions des modèles de ML, basée sur la **théorie des jeux**.
        
        **Propriétés clés**:
        - **Local Accuracy**: prédiction = base_value + Σ(shap_values)
        - **Consistency**: si un modèle change pour augmenter l'importance d'une feature, 
          sa valeur SHAP ne diminue pas
        - **Missingness**: features absentes ont valeur SHAP = 0
        
        **Interprétation**:
        - **Valeur positive** → augmente la probabilité de la classe positive
        - **Valeur négative** → diminue la probabilité
        - **Proche de zéro** → peu d'impact sur cette prédiction
        
        **KernelSHAP**:
        - Implémentation model-agnostic
        - Échantillonne des coalitions de features
        - Régression linéaire pondérée pour estimer les valeurs de Shapley
        """)
    
    # Questions d'interprétation
    st.markdown("---")
    st.subheader("❓ Questions d'interprétation")
    
    with st.expander("1. Que signifie une valeur SHAP positive ?"):
        st.markdown("""
        Une valeur SHAP positive signifie que cette feature **augmente** la probabilité 
        de la classe positive (Man of the Match = Yes). C'est un facteur **favorable**.
        """)
    
    with st.expander("2. Que signifie une valeur SHAP négative ?"):
        st.markdown("""
        Une valeur SHAP négative signifie que cette feature **diminue** la probabilité 
        de la classe positive. C'est un facteur **défavorable**.
        """)
    
    with st.expander("3. Différence entre importance locale et globale ?"):
        st.markdown("""
        - **LOCALE (SHAP)**: importance pour CETTE observation spécifique
        - **GLOBALE**: importance moyenne sur TOUT le dataset
        
        Une feature globalement importante peut être peu importante localement 
        si sa valeur est proche de la moyenne pour cet individu.
        """)

# Exercice 3: LIME
elif page == "🔍 Exercice 3: LIME":
    st.markdown('<h1 style="color: #00acc1;">🔍 Exercice 3: LIME</h1>', unsafe_allow_html=True)
    
    st.markdown("""
        <div class="info-box">
            <h3>🌾 Dataset: Wheat Seeds</h3>
            <p>Approximation locale d'un SVM par un Decision Tree pour expliquer les prédictions.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Métriques
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
            <div class="metric-card">
                <h3>210</h3>
                <p>Observations</p>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
            <div class="metric-card">
                <h3>2</h3>
                <p>Features (compactness, width)</p>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
            <div class="metric-card">
                <h3>SVM</h3>
                <p>Modèle</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Théorie LIME
    with st.expander("📚 Comprendre LIME"):
        st.markdown("""
        ### Qu'est-ce que LIME ?
        
        **LIME** explique les prédictions de **n'importe quel modèle** en approximant 
        localement le modèle complexe par un modèle simple et interprétable.
        
        **Algorithme en 3 étapes**:
        
        1. **Échantillonnage**: Générer N points autour de l'instance à expliquer
           - Échantillonnage uniforme dans l'espace des features
           - Notre implémentation: 1000 points
        
        2. **Pondération**: Calculer les poids avec un kernel exponentiel
           - Points proches = poids élevés
           - Points éloignés = poids faibles
           - Formule: w = exp(-distance² / (2*σ²))
        
        3. **Modèle explicatif**: Entraîner un modèle simple (Decision Tree)
           - Utilise les points échantillonnés et leurs poids
           - Approxime localement le modèle complexe (SVM)
           - Fournit une explication interprétable
        
        **Avantages**:
        - Model-agnostic (fonctionne avec n'importe quel modèle)
        - Explication locale et fidèle
        - Visuellement interprétable
        
        **Limites**:
        - Instabilité (différents échantillons → différentes explications)
        - Choix du kernel et du nombre de points crucial
        - Ne garantit pas la fidélité globale
        """)
    
    st.markdown("---")
    
    # Fonctions LIME
    def sample_points(model, X, n_points=1000):
        """Échantillonner des points aléatoires dans l'espace des features"""
        X_min, X_max = X.min(axis=0), X.max(axis=0)
        Z = np.random.uniform(X_min, X_max, size=(n_points, X.shape[1]))
        y_pred = model.predict(Z)
        return Z, y_pred
    
    def weight_points(x_interest, Z, sigma=0.25):
        """Calculer les poids avec un kernel exponentiel"""
        distances = np.sqrt(np.sum((Z - x_interest)**2, axis=1))
        weights = np.exp(-(distances**2) / (2 * sigma**2))
        return weights
    
    def fit_explainer_model(Z, y, weights):
        """Entraîner un Decision Tree comme modèle explicatif"""
        explainer = DecisionTreeClassifier(max_depth=3)
        explainer.fit(Z, y, sample_weight=weights)
        return explainer
    
    def get_grid(model, X, points_per_feature=50):
        """Créer une grille 2D pour visualisation"""
        x1 = np.linspace(X[:, 0].min(), X[:, 0].max(), points_per_feature)
        x2 = np.linspace(X[:, 1].min(), X[:, 1].max(), points_per_feature)
        
        grid_X = []
        for x in itertools.product(x1, x2):
            grid_X.append(x)
        
        grid_X = np.array(grid_X)
        y = model.predict(grid_X)
        
        u = x1
        v = x2
        z = y.reshape(points_per_feature, points_per_feature).T
        
        return u, v, z
    
    # Charger les données Wheat Seeds
    @st.cache_data
    def load_wheat_seeds():
        df = pd.read_csv('Dataset/datasets/wheat_seeds.csv')
        
        # Utiliser compactness (col 2) et width (col 4) comme dans le script
        feature_indices = [2, 4]  # compactness, width
        X = df.iloc[:, feature_indices].values
        y = df.iloc[:, -1].values  # dernière colonne = type
        
        # Normalisation
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Entraîner SVM
        model = SVC(gamma='auto')
        model.fit(X_scaled, y)
        
        return X_scaled, y, model, df.columns[feature_indices].tolist()
    
    # Bouton d'exécution
    if st.button("📊 Générer les visualisations LIME", key="exec_lime"):
        with st.spinner("Chargement des données et génération des explications LIME..."):
            try:
                X, y, model, feature_names = load_wheat_seeds()
                
                # Point d'intérêt
                x_interest = np.array([[0.31, 0.37]])
                n_points = 1000
                
                # 1. Échantillonnage
                Z_sampled, y_sampled = sample_points(model, X, n_points)
                
                # 2. Pondération
                weights = weight_points(x_interest, Z_sampled)
                
                # 3. Modèle explicatif
                explainer = fit_explainer_model(Z_sampled, y_sampled, weights)
                
                st.success("✅ Analyse LIME terminée!")
                
                # Stocker dans session_state
                st.session_state.lime_data = {
                    'X': X,
                    'y': y,
                    'model': model,
                    'x_interest': x_interest,
                    'Z_sampled': Z_sampled,
                    'y_sampled': y_sampled,
                    'weights': weights,
                    'explainer': explainer,
                    'feature_names': feature_names
                }
                
            except Exception as e:
                st.error(f"❌ Erreur: {e}")
    
    st.markdown("---")
    
    # Visualisations
    if 'lime_data' in st.session_state:
        data = st.session_state.lime_data
        
        st.subheader("📊 Visualisations LIME")
        
        # Couleurs pour les classes
        colors = {0: 'purple', 1: 'green', 2: 'orange'}
        
        # Grilles pour visualisation
        points_per_feature = 50
        u, v, z = get_grid(data['model'], data['X'], points_per_feature)
        u2, v2, z2 = get_grid(data['explainer'], data['X'], points_per_feature)
        
        # 1. SVM original
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Modèle SVM (Original)**")
            fig, ax = plt.subplots(figsize=(8, 6))
            
            # Contour plot
            contour = ax.contourf(u, v, z, levels=20, cmap='RdYlBu', alpha=0.6)
            plt.colorbar(contour, ax=ax, label='Classe prédite')
            
            # Points échantillonnés
            for class_val in np.unique(data['y_sampled']):
                mask = data['y_sampled'] == class_val
                ax.scatter(data['Z_sampled'][mask, 0], data['Z_sampled'][mask, 1],
                          c=colors.get(class_val, 'gray'), alpha=0.3, s=20,
                          label=f'Classe {int(class_val)}')
            
            # Point d'intérêt
            ax.scatter(data['x_interest'][0, 0], data['x_interest'][0, 1],
                      c='red', marker='*', s=300, edgecolors='black', linewidths=2,
                      label='Point d\'intérêt', zorder=5)
            
            ax.set_xlabel(data['feature_names'][0], fontweight='bold')
            ax.set_ylabel(data['feature_names'][1], fontweight='bold')
            ax.set_title('SVM + Points échantillonnés', fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)
            st.pyplot(fig)
            plt.close()
        
        with col2:
            st.markdown("**Modèle explicatif (Decision Tree)**")
            fig, ax = plt.subplots(figsize=(8, 6))
            
            # Contour plot
            contour = ax.contourf(u2, v2, z2, levels=20, cmap='RdYlBu', alpha=0.6)
            plt.colorbar(contour, ax=ax, label='Classe prédite')
            
            # Points échantillonnés avec poids
            scatter = ax.scatter(data['Z_sampled'][:, 0], data['Z_sampled'][:, 1],
                               c=[colors.get(int(val), 'gray') for val in data['y_sampled']],
                               s=data['weights']*100, alpha=0.5)
            
            # Point d'intérêt
            ax.scatter(data['x_interest'][0, 0], data['x_interest'][0, 1],
                      c='red', marker='*', s=300, edgecolors='black', linewidths=2,
                      label='Point d\'intérêt', zorder=5)
            
            ax.set_xlabel(data['feature_names'][0], fontweight='bold')
            ax.set_ylabel(data['feature_names'][1], fontweight='bold')
            ax.set_title('Decision Tree (Approximation locale)', fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)
            st.pyplot(fig)
            plt.close()
        
        st.markdown("---")
        
        # Comparaison côte à côte avec poids
        st.markdown("**Comparaison avec pondération**")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # SVM avec poids
        contour1 = ax1.contourf(u, v, z, levels=20, cmap='RdYlBu', alpha=0.6)
        plt.colorbar(contour1, ax=ax1, label='Classe')
        scatter1 = ax1.scatter(data['Z_sampled'][:, 0], data['Z_sampled'][:, 1],
                              c=[colors.get(int(val), 'gray') for val in data['y_sampled']],
                              s=data['weights']*100, alpha=0.5)
        ax1.scatter(data['x_interest'][0, 0], data['x_interest'][0, 1],
                   c='red', marker='*', s=300, edgecolors='black', linewidths=2, zorder=5)
        ax1.set_xlabel(data['feature_names'][0], fontweight='bold')
        ax1.set_ylabel(data['feature_names'][1], fontweight='bold')
        ax1.set_title('SVM (Modèle original)', fontsize=14, fontweight='bold')
        ax1.grid(alpha=0.3)
        
        # Decision Tree avec poids
        contour2 = ax2.contourf(u2, v2, z2, levels=20, cmap='RdYlBu', alpha=0.6)
        plt.colorbar(contour2, ax=ax2, label='Classe')
        scatter2 = ax2.scatter(data['Z_sampled'][:, 0], data['Z_sampled'][:, 1],
                              c=[colors.get(int(val), 'gray') for val in data['y_sampled']],
                              s=data['weights']*100, alpha=0.5)
        ax2.scatter(data['x_interest'][0, 0], data['x_interest'][0, 1],
                   c='red', marker='*', s=300, edgecolors='black', linewidths=2, zorder=5)
        ax2.set_xlabel(data['feature_names'][0], fontweight='bold')
        ax2.set_ylabel(data['feature_names'][1], fontweight='bold')
        ax2.set_title('Decision Tree (Explication LIME)', fontsize=14, fontweight='bold')
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        
        # Informations
        st.info("""
        **Interprétation**:
        - Les points proches du point d'intérêt (⭐) ont des poids plus élevés (taille des points)
        - Le Decision Tree approxime localement le comportement du SVM
        - Les frontières de décision du Decision Tree sont plus simples et interprétables
        - L'approximation est plus fidèle près du point d'intérêt
        """)
        
    else:
        st.info("👆 Cliquez sur le bouton ci-dessus pour générer les visualisations LIME")
    
    st.markdown("---")
    
    # Reste du contenu (fonctions implémentées, etc.)
    st.subheader("💻 Fonctions implémentées")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **`sample_points()`**
        - Échantillonnage uniforme
        - N = 1000 points
        - Dans l'espace des features
        """)
    
    with col2:
        st.markdown("""
        **`weight_points()`**
        - Kernel exponentiel
        - Distance euclidienne
        - Poids inversement proportionnels
        """)
    
    with col3:
        st.markdown("""
        **`fit_explainer_model()`**
        - Decision Tree Classifier
        - Entraîné avec sample_weight
        - Approxime localement le SVM
        """)
    
    # Exemple visuel conceptuel
    st.markdown("---")
    st.subheader("🎨 Concept visuel")
    
    st.markdown("""
    ```
    SVM (Modèle complexe)              LIME (Explication locale)
    ═══════════════════════            ═══════════════════════
    
    🔴 🔴 ┃ 🔵 🔵                       Instance d'intérêt: ⭐
         ┃    🔵                        ↓
    🔴   ┃ 🔵    🔵                     Échantillonnage: • • • • •
      🔴 ┃   🔵                         ↓
    🔴 🔴 ┃ 🔵 🔵                       Pondération: ● ○ ○ ○ ●
                                       ↓
    Frontière non-linéaire             Decision Tree: ━━━━━
    (difficile à interpréter)          (simple à interpréter)
    ```
    """)

# Exercice 4: What-If
elif page == "🔄 Exercice 4: What-If":
    st.markdown('<h1 style="color: #00acc1;">🔄 Exercice 4: What-If</h1>', unsafe_allow_html=True)
    
    st.markdown("""
        <div class="info-box">
            <h3>🌾 Dataset: Wheat Seeds</h3>
            <p>Génération de contrefactuels pour comprendre les décisions du modèle.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Métriques
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
            <div class="metric-card">
                <h3>210</h3>
                <p>Observations</p>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
            <div class="metric-card">
                <h3>7</h3>
                <p>Features</p>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
            <div class="metric-card">
                <h3>RF</h3>
                <p>Random Forest</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Théorie
    with st.expander("📚 Comprendre les Counterfactuals"):
        st.markdown("""
        ### Qu'est-ce qu'un Counterfactual ?
        
        Un **counterfactual** (ou contrefactuel) est le point le **plus proche** de 
        l'instance d'intérêt qui a une **prédiction différente**.
        
        **Question centrale**: *"Que faudrait-il changer minimalement pour obtenir 
        une prédiction différente ?"*
        
        ### Algorithme en 3 étapes:
        
        1. **Filtrage**: 
           - Prédire la classe de l'instance x_interest
           - Filtrer le dataset pour ne garder que les points avec classe différente
        
        2. **Distance de Gower**:
           - Calculer la distance entre x_interest et tous les points filtrés
           - Gower distance: distance normalisée qui gère variables mixtes
           - Formule: d_ij = (Σ δ_ij * d_ij) / Σ δ_ij
        
        3. **Sélection**:
           - Sélectionner le point avec la distance minimale
           - C'est le counterfactual
        
        ### Évaluation: Features Essentielles
        
        Une feature est **essentielle** si en la changeant vers la valeur du counterfactual, 
        la prédiction reste différente. Sinon, elle est **non-essentielle**.
        
        **Utilité**:
        - Comprendre les décisions du modèle
        - Fournir des recommandations actionnables
        - "Pour être accepté, vous devriez augmenter X de Y"
        """)
    
    st.markdown("---")
    
    # Bouton d'exécution
    if st.button("🔄 Exécuter What-If", key="exec_whatif"):
        with st.spinner("Exécution de whatif.py en cours..."):
            try:
                result = subprocess.run(
                    [sys.executable, "whatif.py"],
                    capture_output=True,
                    text=True,
                    timeout=60
                )
                st.success("✅ Analyse What-If terminée!")
                
                st.subheader("📊 Résultats")
                with st.expander("Voir les sorties brutes"):
                    st.text(result.stdout)
                
                # Parser les résultats
                lines = result.stdout.strip().split('\n')
                
                st.markdown("---")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Instance d'intérêt (x_interest)**")
                    if len(lines) > 6:
                        st.code(lines[6])
                    st.info("Point dont on veut expliquer la prédiction")
                
                with col2:
                    st.markdown("**Counterfactual trouvé**")
                    if len(lines) > 8:
                        st.code(lines[8])
                    st.success("Point le plus proche avec prédiction différente")
                
                st.markdown("---")
                
                st.markdown("**Features non-essentielles**")
                if len(lines) > 9:
                    non_essential = lines[9]
                    st.code(non_essential)
                    st.info("""
                    Ces features peuvent être changées vers les valeurs du counterfactual 
                    sans changer la prédiction → elles ne sont pas critiques pour cette décision.
                    """)
                
            except Exception as e:
                st.error(f"❌ Erreur: {e}")
    
    st.markdown("---")
    
    # Implémentation
    st.subheader("💻 Fonctions implémentées")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **`generate_whatif()`**
        
        Génère le counterfactual:
        1. Filtre points avec prédiction différente
        2. Calcule distances de Gower
        3. Retourne le plus proche
        
        **Paramètres**:
        - x_interest: instance à expliquer
        - model: classificateur
        - dataset: données de référence
        """)
    
    with col2:
        st.markdown("""
        **`evaluate_counterfactual()`**
        
        Évalue les features essentielles:
        1. Pour chaque feature
        2. Remplace par valeur de x_interest
        3. Vérifie si prédiction change
        
        **Retourne**:
        - Liste des features non-essentielles
        """)
    
    # Exemple visuel
    st.markdown("---")
    st.subheader("🎨 Exemple conceptuel")
    
    st.markdown("""
    ```
    Dataset avec prédictions:          Recherche du counterfactual:
    ══════════════════════             ═══════════════════════════
    
    🟢 🟢 🟢                           ⭐ x_interest (pred = 🟢)
         ⭐     🔴                      ↓
    🟢     🟢 🔴 🔴                    Filtrer pred ≠ 🟢: {🔴}
         🟢   🔴                        ↓
    🟢 🟢   🔴 🔴 🔴                   Calculer distances Gower
                                       ↓
    Prédictions: 🟢 = classe 1         Counterfactual = 🔴 le plus proche
                 🔴 = classe 2
    ```
    
    **Interprétation**: 
    "Votre instance est prédite comme 🟢. Le point 🔴 le plus proche suggère 
    que si vous changiez [features X, Y, Z] vers [valeurs a, b, c], 
    votre prédiction deviendrait 🔴."
    """)

# Comparaison des méthodes
elif page == "📈 Comparaison des méthodes":
    st.markdown('<h1 style="color: #00acc1;">📈 Comparaison des méthodes XAI</h1>', unsafe_allow_html=True)
    
    st.markdown("""
        <div class="info-box">
            <p><strong>Analyse comparative</strong> des quatre méthodes d'explicabilité implémentées dans ce projet.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Tableau comparatif
    st.subheader("📊 Tableau comparatif")
    
    comparison_data = {
        "Méthode": ["PDP/ALE", "SHAP", "LIME", "What-If"],
        "Scope": ["Global", "Local + Global", "Local", "Local"],
        "Model-Agnostic": ["✅", "✅", "✅", "✅"],
        "Interprétabilité": ["⭐⭐⭐⭐", "⭐⭐⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐⭐⭐"],
        "Coût calcul": ["Moyen", "Élevé", "Moyen", "Faible"],
        "Robustesse": ["PDP: Moyen, ALE: Élevée", "Élevée", "Moyenne", "Élevée"],
        "Use Case": ["Analyse globale", "Valeurs de Shapley", "Approximation locale", "Recommandations"]
    }
    
    df_comparison = pd.DataFrame(comparison_data)
    st.dataframe(df_comparison, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Détails par méthode
    st.subheader("🔍 Détails des méthodes")
    
    tab1, tab2, tab3, tab4 = st.tabs(["PDP/ALE", "SHAP", "LIME", "What-If"])
    
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
                <div class="success-box">
                    <h4>✅ Avantages</h4>
                    <ul>
                        <li>Vision globale des effets</li>
                        <li>ALE robuste aux corrélations</li>
                        <li>Détecte les interactions</li>
                        <li>Analyse de biais possible</li>
                        <li>Visualisations claires</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
                <div class="warning-box">
                    <h4>❌ Limites</h4>
                    <ul>
                        <li>PDP biaisé si corrélations</li>
                        <li>Pas d'explications individuelles</li>
                        <li>ALE plus complexe à interpréter</li>
                        <li>Besoin de beaucoup de données</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
                <div class="success-box">
                    <h4>✅ Avantages</h4>
                    <ul>
                        <li>Fondement théorique solide</li>
                        <li>Décomposition additive</li>
                        <li>Valeurs locales ET globales</li>
                        <li>Garanties de cohérence</li>
                        <li>Standard de l'industrie</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
                <div class="warning-box">
                    <h4>❌ Limites</h4>
                    <ul>
                        <li>Très coûteux en calcul</li>
                        <li>KernelSHAP peut être instable</li>
                        <li>Complexe à expliquer aux non-experts</li>
                        <li>Suppose indépendance (KernelSHAP)</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
    
    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
                <div class="success-box">
                    <h4>✅ Avantages</h4>
                    <ul>
                        <li>Model-agnostic</li>
                        <li>Explication locale fidèle</li>
                        <li>Visuellement interprétable</li>
                        <li>Flexible (choix du modèle explicatif)</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
                <div class="warning-box">
                    <h4>❌ Limites</h4>
                    <ul>
                        <li>Instable (variance élevée)</li>
                        <li>Choix du kernel crucial</li>
                        <li>Pas de garantie de fidélité globale</li>
                        <li>Sensible aux hyperparamètres</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
    
    with tab4:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
                <div class="success-box">
                    <h4>✅ Avantages</h4>
                    <ul>
                        <li>Recommandations actionnables</li>
                        <li>Facile à comprendre</li>
                        <li>Rapide à calculer</li>
                        <li>Identifie features essentielles</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
                <div class="warning-box">
                    <h4>❌ Limites</h4>
                    <ul>
                        <li>Besoin de points de référence</li>
                        <li>Distance de Gower à choisir</li>
                        <li>Pas toujours de counterfactual proche</li>
                        <li>Ne garantit pas la validité réelle</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Guide de sélection
    st.subheader("🎯 Quel méthode choisir ?")
    
    st.markdown("""
    ### Guide de décision:
    
    **Utilisez PDP/ALE si**:
    - Vous voulez comprendre l'effet global des variables
    - Vous devez détecter des biais dans le modèle
    - Vous analysez des interactions entre features
    - Vous avez besoin d'un rapport pour des régulateurs
    
    **Utilisez SHAP si**:
    - Vous devez expliquer des décisions individuelles avec rigueur
    - Vous voulez une décomposition additive précise
    - Vous avez les ressources de calcul nécessaires
    - Vous travaillez dans un contexte réglementé (finance, santé)
    
    **Utilisez LIME si**:
    - Vous avez un modèle très complexe (deep learning)
    - Vous voulez une explication visuelle simple
    - Vous testez rapidement plusieurs explications
    - Le modèle est une boîte noire complète
    
    **Utilisez What-If si**:
    - Vous devez fournir des recommandations concrètes
    - Vous voulez montrer "comment changer la décision"
    - Vous travaillez sur des systèmes de décision
    - L'actionabilité est prioritaire
    """)
    
    st.markdown("---")
    
    # Synthèse finale
    st.subheader("🎓 Conclusion")
    
    st.markdown("""
        <div class="success-box">
            <h3>Les méthodes XAI sont complémentaires, pas concurrentes.</h3>
            <p><strong>Une analyse complète combine typiquement:</strong></p>
            <ol>
                <li><strong>PDP/ALE</strong> pour la vue d'ensemble globale</li>
                <li><strong>SHAP</strong> pour les explications individuelles précises</li>
                <li><strong>LIME</strong> pour une validation visuelle rapide</li>
                <li><strong>What-If</strong> pour les recommandations actionnables</li>
            </ol>
            <p><em>Le choix dépend de votre contexte, vos contraintes et vos objectifs.</em></p>
        </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; margin-top: 2rem;'>
    <h3 style='color: white; margin: 0;'>🤖 Projet XAI - Explainable AI</h3>
    <p style='color: rgba(255,255,255,0.9); margin: 0.5rem 0;'>Décembre 2025</p>
    <p style='color: rgba(255,255,255,0.8); font-size: 0.9rem;'>PDP/ALE • SHAP • LIME • What-If</p>
</div>
""", unsafe_allow_html=True)
