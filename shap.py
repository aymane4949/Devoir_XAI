"""
Exercice 2 : SHAP (Shapley Values) sur le dataset FIFA
Objectif : Implémenter SHAP et KernelSHAP pour expliquer Man of the Match
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import itertools

# ============================================================================
# CHARGEMENT ET PRÉPARATION DES DONNÉES
# ============================================================================

def load_fifa_data():
    """
    (a) Charge le jeu de données FIFA et prépare pour prédire Man of the Match
    """
    print("="*80)
    print("PARTIE (a) : Chargement des données FIFA")
    print("="*80)
    
    # Charger le dataset
    df = pd.read_csv('fifa.csv')
    
    print(f"\nDataset FIFA chargé : {df.shape[0]} matchs, {df.shape[1]} colonnes")
    
    # Afficher les premières lignes
    print("\nPremières lignes :")
    print(df.head())
    
    # Identifier les colonnes numériques avec valeurs manquantes
    print("\nValeurs manquantes par colonne :")
    missing = df.isnull().sum()
    print(missing[missing > 0])
    
    # Préparer les features et target
    # Target : Man of the Match (convertir Yes/No en 1/0)
    df['Man of the Match'] = (df['Man of the Match'] == 'Yes').astype(int)
    
    # Sélectionner les features numériques pertinentes
    numeric_features = [
        'Goal Scored', 'Ball Possession %', 'Attempts', 'On-Target', 
        'Off-Target', 'Blocked', 'Corners', 'Offsides', 'Free Kicks', 
        'Saves', 'Pass Accuracy %', 'Passes', 'Distance Covered (Kms)', 
        'Fouls Committed', 'Yellow Card', 'Yellow & Red', 'Red'
    ]
    
    # Filtrer les colonnes existantes
    numeric_features = [col for col in numeric_features if col in df.columns]
    
    X = df[numeric_features].copy()
    y = df['Man of the Match'].copy()
    
    # Gérer les valeurs manquantes (remplir avec la moyenne)
    print("\nGestion des valeurs manquantes...")
    for col in X.columns:
        if X[col].isnull().any():
            X[col].fillna(X[col].mean(), inplace=True)
    
    print(f"\nFeatures utilisées : {len(numeric_features)}")
    print(numeric_features)
    
    return X, y, df


def train_random_forest(X, y):
    """
    Entraîne une forêt aléatoire pour prédire Man of the Match
    """
    print("\n" + "="*80)
    print("Entraînement du Random Forest")
    print("="*80)
    
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    # Entraîner Random Forest
    classifier_RF = RandomForestClassifier(
        n_estimators=100, 
        random_state=42, 
        max_depth=10
    )
    classifier_RF.fit(X_train, y_train)
    
    # Évaluation
    score = classifier_RF.score(X_test, y_test)
    print(f"\nScore du modèle : {score:.3f}")
    
    # Prédiction de probabilité pour un exemple
    print("\nExemple de prédiction pour le premier test :")
    prob = classifier_RF.predict_proba(X_test.iloc[:1])[0]
    print(f"  Probabilité Man of the Match = No : {prob[0]:.3f}")
    print(f"  Probabilité Man of the Match = Yes : {prob[1]:.3f}")
    
    return classifier_RF, X_train, X_test, y_train, y_test


# ============================================================================
# PARTIE (b) : Implémentation de la fonction de valeur SHAP marginale
# ============================================================================

def m_vfunc(feature_idx, obs, X, predict):
    """
    Calcule la fonction de valeur marginale SHAP pour une caractéristique donnée.
    
    Parameters:
        feature_idx: Index de la caractéristique à évaluer
        obs: Observation à expliquer (1D array)
        X: Dataset de référence (2D array)
        predict: Fonction de prédiction du modèle
    
    Returns:
        marginal_value: Valeur marginale v(j) pour la feature j
    """
    n_samples = len(X)
    
    # v(j) = E[f(x) | x_j = obs_j] - E[f(x)]
    # C'est-à-dire : différence entre la prédiction moyenne quand on fixe x_j
    # et la prédiction moyenne globale
    
    # E[f(x)] : prédiction moyenne sur tout le dataset
    base_predictions = predict(X)
    if len(base_predictions.shape) > 1:  # Si probabilités
        base_predictions = base_predictions[:, 1]  # Classe positive
    expected_value = np.mean(base_predictions)
    
    # E[f(x) | x_j = obs_j] : prédiction moyenne quand feature j = obs[j]
    X_modified = X.copy()
    X_modified[:, feature_idx] = obs[feature_idx]
    
    conditional_predictions = predict(X_modified)
    if len(conditional_predictions.shape) > 1:
        conditional_predictions = conditional_predictions[:, 1]
    conditional_expected = np.mean(conditional_predictions)
    
    # Valeur marginale
    marginal_value = conditional_expected - expected_value
    
    return marginal_value


def compute_all_marginal_values(obs, X, predict):
    """
    (b) Calcule les fonctions de valeur marginales pour toutes les features
    """
    print("\n" + "="*80)
    print("PARTIE (b) : Calcul des valeurs SHAP marginales")
    print("="*80)
    
    n_features = X.shape[1]
    marginal_values = {}
    
    print(f"\nCalcul des valeurs marginales pour {n_features} features...")
    
    for j in range(n_features):
        v_j = m_vfunc(j, obs, X, predict)
        marginal_values[j] = v_j
        print(f"  Feature {j}: v({j}) = {v_j:.4f}")
    
    return marginal_values


def interpret_shap_values(marginal_values, feature_names):
    """
    Questions d'interprétation pour partie (b)
    """
    print("\n" + "-"*80)
    print("QUESTIONS D'INTERPRÉTATION (b)")
    print("-"*80)
    
    # Question 1 : Valeur SHAP positive
    print("\n1. Que signifie une valeur SHAP positive ?")
    print("   Une valeur SHAP positive pour une caractéristique signifie que :")
    print("   - Cette feature AUGMENTE la probabilité de la classe positive (Man of the Match = Yes)")
    print("   - Elle pousse la prédiction au-dessus de la valeur moyenne du modèle")
    print("   - C'est un facteur FAVORABLE pour obtenir le Man of the Match")
    
    # Question 2 : Valeur SHAP négative
    print("\n2. Que signifie une valeur SHAP négative ?")
    print("   Une valeur SHAP négative signifie que :")
    print("   - Cette feature DIMINUE la probabilité de la classe positive")
    print("   - Elle pousse la prédiction en-dessous de la valeur moyenne")
    print("   - C'est un facteur DÉFAVORABLE pour obtenir le Man of the Match")
    
    # Question 3 : Valeur SHAP proche de zéro
    print("\n3. Comment interpréter une valeur SHAP proche de zéro ?")
    print("   Une valeur proche de zéro signifie que :")
    print("   - Cette feature a PEU D'IMPACT sur cette prédiction spécifique")
    print("   - Sa valeur pour cet individu est proche de la moyenne")
    print("   - Elle ne contribue ni positivement ni négativement")
    
    # Question 4 : Classement par importance
    print("\n4. Classement des caractéristiques par importance locale :")
    sorted_features = sorted(
        marginal_values.items(), 
        key=lambda x: abs(x[1]), 
        reverse=True
    )
    for rank, (idx, value) in enumerate(sorted_features, 1):
        feature_name = feature_names[idx] if idx < len(feature_names) else f"Feature_{idx}"
        direction = "↑ AUGMENTE" if value > 0 else "↓ DIMINUE"
        print(f"   {rank}. {feature_name:30s} : {value:+.4f}  {direction}")


# ============================================================================
# PARTIE (c) : Implémentation de KernelSHAP
# ============================================================================

def shap_weights(mask):
    """
    Calcule le poids KernelSHAP associé à un masque binaire.
    
    Formule : w(z) = (M-1) / [C(M,|z|) * |z| * (M-|z|)]
    où M = nombre total de features, |z| = nombre de features présentes dans le masque
    
    Parameters:
        mask: Array binaire (1 = feature présente, 0 = absente)
    
    Returns:
        weight: Poids SHAP pour ce masque
    """
    M = len(mask)
    z = np.sum(mask)  # Nombre de features présentes
    
    # Cas spéciaux : coalition vide ou complète
    if z == 0 or z == M:
        return 10000  # Poids très élevé
    
    # Formule KernelSHAP
    from scipy.special import comb
    weight = (M - 1) / (comb(M, z) * z * (M - z))
    
    return weight


def replace_dataset(obs, X, nr_samples):
    """
    Génère un jeu de données avec nr_samples observations artificielles.
    
    Pour chaque observation :
    - Si masque[j] = 1 : prendre obs[j]
    - Si masque[j] = 0 : prendre une valeur aléatoire depuis X
    
    Parameters:
        obs: Observation à expliquer (1D array)
        X: Dataset de référence (2D array)
        nr_samples: Nombre d'échantillons à générer
    
    Returns:
        masks: Masques binaires générés (nr_samples, n_features)
        X_replaced: Observations dans l'espace original (nr_samples, n_features)
    """
    n_features = X.shape[1]
    
    # Générer des masques binaires aléatoires
    masks = np.random.randint(0, 2, size=(nr_samples, n_features))
    
    # Construire les observations correspondantes
    X_replaced = np.zeros((nr_samples, n_features))
    
    for i in range(nr_samples):
        for j in range(n_features):
            if masks[i, j] == 1:
                # Prendre la valeur de obs
                X_replaced[i, j] = obs[j]
            else:
                # Prendre une valeur aléatoire depuis X
                random_idx = np.random.randint(0, len(X))
                X_replaced[i, j] = X[random_idx, j]
    
    return masks, X_replaced


def shap_data(obs, X, nr_samples, predict):
    """
    Génère les données nécessaires pour KernelSHAP.
    
    1. Génère les masques binaires
    2. Construit les observations correspondantes
    3. Calcule les prédictions du modèle
    4. Calcule les poids KernelSHAP
    
    Parameters:
        obs: Observation à expliquer
        X: Dataset de référence
        nr_samples: Nombre d'échantillons
        predict: Fonction de prédiction
    
    Returns:
        DataFrame avec colonnes : masques, prédictions, poids
    """
    # Générer masques et observations
    masks, X_replaced = replace_dataset(obs, X, nr_samples)
    
    # Calculer les prédictions
    predictions = predict(X_replaced)
    if len(predictions.shape) > 1:
        predictions = predictions[:, 1]  # Classe positive
    
    # Calculer les poids
    weights = np.array([shap_weights(mask) for mask in masks])
    
    # Créer DataFrame
    data = pd.DataFrame(masks, columns=[f'f{i}' for i in range(masks.shape[1])])
    data['prediction'] = predictions
    data['weight'] = weights
    
    return data


def kernel_shap(obs, X, nr_samples, predict):
    """
    (c) Implémentation complète de KernelSHAP.
    
    1. Génère les données (masques, prédictions, poids)
    2. Ajuste un modèle linéaire pondéré
    3. Les coefficients du modèle = valeurs SHAP
    
    Parameters:
        obs: Observation à expliquer (1D array)
        X: Dataset de référence (2D array)
        nr_samples: Nombre d'échantillons pour l'approximation
        predict: Fonction de prédiction
    
    Returns:
        shap_values: Valeurs SHAP pour chaque feature (dict)
    """
    print("\n" + "="*80)
    print("PARTIE (c) : Implémentation de KernelSHAP")
    print("="*80)
    
    print(f"\nGénération de {nr_samples} échantillons...")
    
    # Générer les données
    data = shap_data(obs, X, nr_samples, predict)
    
    # Séparer features (masques) et target (prédictions)
    feature_cols = [col for col in data.columns if col.startswith('f')]
    Z = data[feature_cols].values
    y = data['prediction'].values
    weights = data['weight'].values
    
    # Ajuster un modèle linéaire pondéré
    print("Ajustement du modèle linéaire pondéré...")
    linear_model = LinearRegression()
    linear_model.fit(Z, y, sample_weight=weights)
    
    # Les coefficients sont les valeurs SHAP
    shap_values = {}
    for i, col in enumerate(feature_cols):
        shap_values[i] = linear_model.coef_[i]
    
    # L'intercept est la valeur de base
    base_value = linear_model.intercept_
    
    print(f"Valeur de base (intercept) : {base_value:.4f}")
    print("\nValeurs SHAP calculées :")
    for idx, value in shap_values.items():
        print(f"  Feature {idx}: {value:+.4f}")
    
    return shap_values, base_value


# ============================================================================
# PARTIE (d) : Calcul et interprétation
# ============================================================================

def compute_kernelshap_fifa(X_train, X_test, classifier_RF):
    """
    (d) Calcule kernel_shap(X_test[1, ], X_train, 1000, classifier_RF)
    """
    print("\n" + "="*80)
    print("PARTIE (d) : Calcul KernelSHAP sur FIFA")
    print("="*80)
    
    # Sélectionner l'observation à expliquer (X_test[1])
    obs = X_test.iloc[1].values
    
    print("\nObservation à expliquer (X_test[1]) :")
    for i, (col, val) in enumerate(zip(X_test.columns, obs)):
        print(f"  {col}: {val:.2f}")
    
    # Prédiction pour cette observation
    pred_proba = classifier_RF.predict_proba(obs.reshape(1, -1))[0, 1]
    print(f"\nPrédiction du modèle : P(Man of the Match = Yes) = {pred_proba:.3f}")
    
    # Fonction de prédiction
    def predict_func(X):
        return classifier_RF.predict_proba(X)
    
    # Calculer KernelSHAP
    shap_values, base_value = kernel_shap(
        obs=obs,
        X=X_train.values,
        nr_samples=1000,
        predict=predict_func
    )
    
    return shap_values, base_value, obs, pred_proba


def interpret_kernelshap_results(shap_values, base_value, obs, pred_proba, feature_names):
    """
    Questions d'interprétation pour partie (d)
    """
    print("\n" + "="*80)
    print("QUESTIONS D'INTERPRÉTATION (d)")
    print("="*80)
    
    # Trier par valeur absolue
    sorted_shap = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)
    
    # Question 1
    print("\n1. Quelle caractéristique contribue le plus à AUGMENTER la probabilité ?")
    positive_shap = [(idx, val) for idx, val in sorted_shap if val > 0]
    if positive_shap:
        top_idx, top_val = positive_shap[0]
        top_feature = feature_names[top_idx]
        print(f"   {top_feature} : {top_val:+.4f}")
        print(f"   Valeur observée : {obs[top_idx]:.2f}")
    
    # Question 2
    print("\n2. Quelle caractéristique contribue le plus à DIMINUER la probabilité ?")
    negative_shap = [(idx, val) for idx, val in sorted_shap if val < 0]
    if negative_shap:
        top_idx, top_val = negative_shap[0]
        top_feature = feature_names[top_idx]
        print(f"   {top_feature} : {top_val:+.4f}")
        print(f"   Valeur observée : {obs[top_idx]:.2f}")
    
    # Question 3
    print("\n3. Explication de la somme des valeurs SHAP :")
    sum_shap = sum(shap_values.values())
    print(f"   Valeur de base (moyenne) : {base_value:.4f}")
    print(f"   Somme des SHAP values    : {sum_shap:+.4f}")
    print(f"   Prédiction finale        : {pred_proba:.4f}")
    print(f"   Vérification : {base_value:.4f} + {sum_shap:.4f} ≈ {pred_proba:.4f}")
    print("   La somme des valeurs SHAP permet de décomposer additivement")
    print("   la différence entre la prédiction moyenne et la prédiction finale.")
    
    # Question 4
    print("\n4. En quoi SHAP fournit une explication locale et additive ?")
    print("   LOCALE : les valeurs sont calculées spécifiquement pour CETTE observation")
    print("   ADDITIVE : prédiction = base_value + Σ(shap_values)")
    print("   Chaque feature contribue indépendamment à la prédiction finale")
    
    # Question 5
    print("\n5. Différence entre importance locale et globale ?")
    print("   LOCALE (SHAP) : importance pour CETTE observation spécifique")
    print("   GLOBALE : importance moyenne sur TOUT le dataset")
    print("   Une feature globalement importante peut être peu importante localement")
    print("   si sa valeur est proche de la moyenne pour cet individu")
    
    # Question 6
    print("\n6. Impact de nr_samples sur stabilité et temps de calcul ?")
    print("   nr_samples BAS (ex: 100) :")
    print("     + Rapide à calculer")
    print("     - Instable (variance élevée)")
    print("   nr_samples ÉLEVÉ (ex: 10000) :")
    print("     + Stable et précis")
    print("     - Lent à calculer")
    print("   Compromis typique : 1000-5000 échantillons")
    
    # Question 7
    print("\n7. Deux limites de SHAP pour Random Forest :")
    print("   1. TEMPS DE CALCUL : pour chaque prédiction à expliquer,")
    print("      nécessite des milliers d'évaluations du modèle")
    print("   2. CORRÉLATIONS : KernelSHAP échantillonne indépendamment,")
    print("      peut créer des combinaisons de features irréalistes")
    print("      (Solution : TreeSHAP pour Random Forest, plus rapide et exact)")
    
    # Question 8
    print("\n8. Interprétation métier des deux features les plus influentes :")
    print("\n   Contexte football - Man of the Match :")
    top_2 = sorted_shap[:2]
    for rank, (idx, val) in enumerate(top_2, 1):
        feature = feature_names[idx]
        obs_val = obs[idx]
        direction = "augmente" if val > 0 else "diminue"
        
        print(f"\n   {rank}. {feature} (valeur: {obs_val:.1f}, SHAP: {val:+.4f})")
        print(f"      Cette caractéristique {direction} fortement la probabilité.")
        
        # Interprétations métier possibles
        if 'Goal' in feature:
            print(f"      Métier : Les buts marqués sont évidemment cruciaux pour Man of the Match")
        elif 'Saves' in feature:
            print(f"      Métier : Les arrêts du gardien sont déterminants")
        elif 'Pass' in feature:
            print(f"      Métier : La précision des passes reflète la maîtrise technique")
        elif 'Possession' in feature:
            print(f"      Métier : La possession reflète la domination du match")
        else:
            print(f"      Métier : Cette statistique reflète la contribution au jeu")


# ============================================================================
# VISUALISATIONS
# ============================================================================

def visualize_shap_values(shap_values, feature_names, obs):
    """
    Crée des visualisations des valeurs SHAP
    """
    print("\n" + "="*80)
    print("VISUALISATIONS DES VALEURS SHAP")
    print("="*80)
    
    # Waterfall plot
    sorted_shap = sorted(shap_values.items(), key=lambda x: x[1], reverse=True)
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot 1 : Bar plot des valeurs SHAP
    indices = [idx for idx, _ in sorted_shap]
    values = [val for _, val in sorted_shap]
    labels = [feature_names[idx] for idx in indices]
    colors = ['green' if v > 0 else 'red' for v in values]
    
    axes[0].barh(range(len(values)), values, color=colors, alpha=0.7)
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_xlabel('Valeur SHAP')
    axes[0].set_title('Contribution de chaque feature (SHAP values)')
    axes[0].axvline(x=0, color='black', linestyle='--', linewidth=0.5)
    axes[0].grid(axis='x', alpha=0.3)
    
    # Plot 2 : Valeurs des features pour cette observation
    axes[1].barh(range(len(indices)), [obs[idx] for idx in indices], alpha=0.7)
    axes[1].set_yticks(range(len(labels)))
    axes[1].set_yticklabels(labels, fontsize=8)
    axes[1].set_xlabel('Valeur de la feature')
    axes[1].set_title('Valeurs des features pour cette observation')
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('shap_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Visualisation sauvegardée : shap_visualization.png")


# ============================================================================
# FONCTION PRINCIPALE
# ============================================================================

def main():
    """
    Exécute toutes les parties de l'exercice 2
    """
    print("="*80)
    print("EXERCICE 2 : SHAP sur le dataset FIFA")
    print("="*80)
    
    # Partie (a) : Chargement et entraînement
    X, y, df = load_fifa_data()
    classifier_RF, X_train, X_test, y_train, y_test = train_random_forest(X, y)
    
    feature_names = X.columns.tolist()
    
    # Partie (b) : Valeurs marginales SHAP
    obs = X_test.iloc[1].values
    
    def predict_func(X_input):
        return classifier_RF.predict_proba(X_input)
    
    marginal_values = compute_all_marginal_values(obs, X_train.values, predict_func)
    interpret_shap_values(marginal_values, feature_names)
    
    # Partie (c) & (d) : KernelSHAP
    shap_values, base_value, obs, pred_proba = compute_kernelshap_fifa(
        X_train, X_test, classifier_RF
    )
    
    # Interprétations
    interpret_kernelshap_results(shap_values, base_value, obs, pred_proba, feature_names)
    
    # Visualisations
    visualize_shap_values(shap_values, feature_names, obs)
    
    print("\n" + "="*80)
    print("EXERCICE 2 TERMINÉ")
    print("="*80)


if __name__ == "__main__":
    main()
