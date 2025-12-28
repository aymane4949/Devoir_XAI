"""
Exercice 1 : Analyse des effets locaux et globaux sur le dataset German Credit
Objectif : Interpréter un modèle Random Forest avec PDP et ALE
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.inspection import PartialDependenceDisplay

# Installation si nécessaire : pip install alibi

def load_and_prepare_data():
    """
    Charge et prépare le dataset German Credit
    """
    # Charger le dataset
    df = pd.read_csv('credit.csv')
    
    # Encoder les variables catégorielles
    label_encoders = {}
    categorical_cols = ['credit_history', 'employment_duration', 'personal_status_sex', 'purpose']
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
    
    # Encoder la variable cible
    df['credit_risk'] = (df['credit_risk'] == 'good').astype(int)
    
    # Séparer features et target
    X = df.drop('credit_risk', axis=1)
    y = df['credit_risk']
    
    return X, y, df, label_encoders


def train_model(X, y):
    """
    Entraîne un modèle Random Forest
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    
    score = model.score(X_test, y_test)
    print(f"Score du modèle : {score:.3f}")
    
    return model, X_train, X_test, y_train, y_test


# ============================================================================
# PARTIE 1 : Analyse des variables continues avec PDP et ALE (Questions 1-5)
# ============================================================================

def question_1_pdp_amount(model, X_train):
    """
    Question 1 : Tracer le PDP pour amount et identifier toute non-linéarité
    """
    print("\n=== Question 1 : PDP pour amount ===")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    PartialDependenceDisplay.from_estimator(
        model, X_train, ['amount'],
        ax=ax, kind='average'
    )
    plt.suptitle('PDP pour la variable amount')
    plt.tight_layout()
    plt.savefig('q1_pdp_amount.png')
    plt.show()
    
    print("Interprétation :")
    print("Le PDP montre l'effet marginal moyen de 'amount' sur la probabilité de bon crédit.")
    print("Vérifier si la courbe présente des non-linéarités (changements de pente).")


def question_2_ale_amount(model, X_train):
    """
    Question 2 : Tracer l'ALE pour amount, comparer avec PDP
    """
    print("\n=== Question 2 : ALE pour amount (comparaison avec PDP) ===")
    
    try:
        from alibi.explainers import ALE
        
        # Créer l'explainer ALE
        ale = ALE(model.predict_proba, feature_names=X_train.columns.tolist())
        
        # Calculer ALE pour amount
        ale_exp = ale.explain(X_train.values)
        
        print("ALE calculé avec succès.")
        print("Différences PDP vs ALE :")
        print("- PDP : suppose l'indépendance des features (peut être biaisé)")
        print("- ALE : utilise les effets locaux accumulés (corrige les corrélations)")
        print("- Si les features sont corrélées, ALE est plus fiable que PDP")
        
    except ImportError:
        print("Package 'alibi' non installé. Installer avec : pip install alibi")
        print("ALE corrige les biais du PDP en utilisant les effets conditionnels locaux.")


def question_3_quartiles_analysis(X_train, model):
    """
    Question 3 : Calculer et comparer les effets moyens par tranche (quartiles)
    """
    print("\n=== Question 3 : Effets moyens par quartiles ===")
    
    for var in ['amount', 'duration']:
        # Calculer les quartiles
        quartiles = pd.qcut(X_train[var], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
        
        # Calculer la probabilité moyenne par quartile
        probs = model.predict_proba(X_train)[:, 1]
        quartile_effects = pd.DataFrame({var: X_train[var], 'Quartile': quartiles, 'Prob': probs})
        
        avg_effects = quartile_effects.groupby('Quartile')['Prob'].mean()
        
        print(f"\nEffets moyens pour {var} par quartile :")
        print(avg_effects)
        
        # Visualisation
        plt.figure(figsize=(8, 5))
        avg_effects.plot(kind='bar')
        plt.title(f'Effet moyen de {var} par quartile')
        plt.ylabel('Probabilité moyenne (crédit good)')
        plt.xlabel('Quartile')
        plt.tight_layout()
        plt.savefig(f'q3_quartiles_{var}.png')
        plt.show()


def question_4_interactions_credit_history():
    """
    Question 4 : Comment les interactions avec credit_history pourraient biaiser le PDP
    """
    print("\n=== Question 4 : Biais potentiels des interactions ===")
    print("Les interactions potentielles avec credit_history peuvent biaiser le PDP car :")
    print("1. PDP marginalise sur toutes les autres variables (suppose indépendance)")
    print("2. Si amount et credit_history sont corrélés (ex: montants élevés pour bon historique),")
    print("   le PDP attribue à 'amount' un effet qui provient en partie de 'credit_history'")
    print("3. Solution : utiliser ALE ou PDP conditionnel (PDP 2D)")


def question_5_quantifier_interactions():
    """
    Question 5 : Méthode pour quantifier l'importance des interactions avec ALE
    """
    print("\n=== Question 5 : Quantifier les interactions avec ALE ===")
    print("Méthodes pour quantifier les interactions :")
    print("1. Calculer ALE 2D pour paires de variables (amount, credit_history)")
    print("2. Si ALE 2D != ALE(var1) + ALE(var2), il y a interaction")
    print("3. Mesurer l'écart : Interaction = ALE_2D - (ALE_1 + ALE_2)")
    print("4. Utiliser H-statistic de Friedman pour quantifier l'interaction")
    print("5. Comparer la variance expliquée par les effets principaux vs interactions")


# ============================================================================
# PARTIE 2 : Analyse des variables catégorielles (Questions 6-9)
# ============================================================================

def question_6_pdp_personal_status():
    """
    Question 6 : PDP pour personal_status_sex et limites
    """
    print("\n=== Question 6 : PDP pour personal_status_sex ===")
    print("Limites pour les variables catégorielles avec plusieurs niveaux :")
    print("1. PDP marginalise sur toutes les valeurs (irréaliste pour catégories rares)")
    print("2. Suppose que toutes les combinaisons de catégories sont possibles")
    print("3. Peut créer des points hors distribution (ex: homme enceint)")
    print("4. Sensible au déséquilibre entre catégories")
    print("5. Ne capture pas les interactions entre catégories")


def question_7_ale_personal_status():
    """
    Question 7 : ALE pour personal_status_sex, comparaison avec PDP
    """
    print("\n=== Question 7 : ALE vs PDP pour personal_status_sex ===")
    print("Différences et justifications :")
    print("- ALE calcule les effets locaux (dans chaque catégorie)")
    print("- PDP marginalise globalement (peut extrapoler)")
    print("- ALE respecte mieux la distribution des données")
    print("- Si corrélation entre status et autres variables, ALE est plus fiable")
    print("- ALE évite les points contrefactuels impossibles")


def question_8_purpose_effects(model, X_train, label_encoders):
    """
    Question 8 : Identifier les catégories de purpose avec effet positif/négatif
    """
    print("\n=== Question 8 : Effets de 'purpose' ===")
    
    # Calculer les effets moyens par catégorie de purpose
    probs = model.predict_proba(X_train)[:, 1]
    purpose_effects = pd.DataFrame({
        'purpose': X_train['purpose'],
        'prob': probs
    })
    
    avg_by_purpose = purpose_effects.groupby('purpose')['prob'].mean().sort_values()
    
    print("\nProbabilité moyenne de 'good credit' par purpose :")
    for idx, prob in avg_by_purpose.items():
        # Décoder si possible
        effect = "POSITIF" if prob > 0.5 else "NÉGATIF"
        print(f"Purpose {idx}: {prob:.3f} ({effect})")
    
    # Visualisation
    plt.figure(figsize=(10, 6))
    avg_by_purpose.plot(kind='barh')
    plt.axvline(x=0.5, color='red', linestyle='--', label='Seuil 0.5')
    plt.title('Effet de purpose sur la probabilité de bon crédit')
    plt.xlabel('Probabilité moyenne')
    plt.legend()
    plt.tight_layout()
    plt.savefig('q8_purpose_effects.png')
    plt.show()


def question_9_ale_correction():
    """
    Question 9 : Comment ALE corrige les biais du PDP avec corrélations
    """
    print("\n=== Question 9 : Correction des biais par ALE ===")
    print("ALE corrige les biais du PDP en présence de corrélations :")
    print("1. ALE utilise la distribution conditionnelle au lieu de la marginale")
    print("2. Calcule les effets locaux (dans des intervalles/catégories)")
    print("3. Accumule ces effets locaux (d'où 'Accumulated Local Effects')")
    print("4. Évite d'évaluer le modèle sur des points improbables")
    print("5. Exemple : si 'female' est corrélé avec 'low amount',")
    print("   PDP mélangerait 'female' avec 'high amount' (irréaliste)")
    print("   ALE calculerait l'effet de 'female' dans sa vraie distribution d'amount")


# ============================================================================
# PARTIE 3 : Analyse des interactions (Questions 10-14)
# ============================================================================

def question_10_ale_2d(model, X_train):
    """
    Question 10 : Calculer un ALE 2D pour amount et duration
    """
    print("\n=== Question 10 : ALE 2D pour amount et duration ===")
    print("ALE 2D permet de visualiser les interactions entre deux variables.")
    print("Implémenter avec la bibliothèque alibi ou PyALE.")
    
    # Visualisation PDP 2D comme alternative
    fig, ax = plt.subplots(figsize=(10, 8))
    PartialDependenceDisplay.from_estimator(
        model, X_train, [('amount', 'duration')],
        ax=ax, kind='average'
    )
    plt.suptitle('PDP 2D : Interaction amount x duration')
    plt.tight_layout()
    plt.savefig('q10_pdp_2d_amount_duration.png')
    plt.show()


def question_11_zones_non_additives():
    """
    Question 11 : Interpréter les zones où les effets ne sont pas additifs
    """
    print("\n=== Question 11 : Zones non-additives ===")
    print("Les effets ne sont pas additifs quand :")
    print("1. ALE_2D(x1, x2) ≠ ALE(x1) + ALE(x2)")
    print("2. L'effet de x1 dépend de la valeur de x2")
    print("3. Exemple : effet de 'amount' différent pour courte vs longue 'duration'")
    print("4. Zones à identifier : contours non parallèles dans le plot 2D")
    print("5. Implications : les deux variables agissent ensemble, pas indépendamment")


def question_12_interactions_local_vs_global():
    """
    Question 12 : Interactions pour décisions locales vs globales
    """
    print("\n=== Question 12 : Interactions locales vs globales ===")
    print("L'identification des interactions aide à expliquer :")
    print("DÉCISIONS LOCALES :")
    print("- Pour UN individu : 'votre montant élevé + longue durée = risque élevé'")
    print("- Explique pourquoi la combinaison spécifique mène à cette prédiction")
    print("DÉCISIONS GLOBALES :")
    print("- Pour TOUS : 'généralement, montant et durée interagissent'")
    print("- Révèle les patterns généraux du modèle")
    print("- Aide à comprendre quand le modèle est non-linéaire")


def question_13_combinations_risk(model, X_train):
    """
    Question 13 : Combinaisons credit_history x personal_status_sex
    """
    print("\n=== Question 13 : Combinaisons augmentant le risque ===")
    
    # Calculer probabilités moyennes par combinaison
    probs = model.predict_proba(X_train)[:, 1]
    combinations = pd.DataFrame({
        'credit_history': X_train['credit_history'],
        'personal_status_sex': X_train['personal_status_sex'],
        'prob': probs
    })
    
    avg_by_combination = combinations.groupby(
        ['credit_history', 'personal_status_sex']
    )['prob'].mean().sort_values()
    
    print("\nProbabilité moyenne de 'good credit' par combinaison :")
    print("(valeurs basses = risque 'bad' élevé)")
    print(avg_by_combination.head(10))
    
    # Heatmap
    pivot = combinations.groupby(
        ['credit_history', 'personal_status_sex']
    )['prob'].mean().unstack(fill_value=0)
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn')
    plt.title('Interaction credit_history x personal_status_sex')
    plt.ylabel('credit_history')
    plt.xlabel('personal_status_sex')
    plt.tight_layout()
    plt.savefig('q13_heatmap_interactions.png')
    plt.show()


def question_14_strategie_visualisation():
    """
    Question 14 : Stratégie pour visualiser plusieurs ALE simultanément
    """
    print("\n=== Question 14 : Stratégie de visualisation ===")
    print("Stratégies pour visualiser plusieurs ALE et détecter interactions :")
    print("1. Matrice de heatmaps : ALE 2D pour toutes les paires importantes")
    print("2. Small multiples : grille de subplots avec ALE 2D")
    print("3. H-statistic matrix : matrice montrant force des interactions")
    print("4. Dashboard interactif : sélection dynamique de paires de variables")
    print("5. Hierarchical clustering : regrouper variables avec interactions similaires")
    print("6. Network graph : nœuds=variables, arêtes=force d'interaction")


# ============================================================================
# PARTIE 4 : Analyse des biais et robustesse (Questions 15-18)
# ============================================================================

def question_15_biais_genre_emploi(model, X_train):
    """
    Question 15 : ALE révèle-t-il un biais de genre ou d'emploi ?
    """
    print("\n=== Question 15 : Détection de biais ===")
    
    # Analyser l'effet de personal_status_sex
    probs = model.predict_proba(X_train)[:, 1]
    
    for var in ['personal_status_sex', 'employment_duration']:
        effects = pd.DataFrame({var: X_train[var], 'prob': probs})
        avg_effects = effects.groupby(var)['prob'].mean()
        
        print(f"\nEffet moyen de {var} :")
        print(avg_effects)
        
        # Test statistique de différence
        values = X_train[var].unique()
        if len(values) > 1:
            from scipy.stats import f_oneway
            groups = [probs[X_train[var] == v] for v in values]
            stat, p_value = f_oneway(*groups)
            print(f"Test ANOVA : p-value = {p_value:.4f}")
            if p_value < 0.05:
                print("⚠️  BIAIS POTENTIEL : différences significatives entre groupes")
            else:
                print("✓ Pas de biais évident")


def question_16_robustesse_pdp_ale():
    """
    Question 16 : Comparer PDP et ALE pour robustesse des conclusions
    """
    print("\n=== Question 16 : Robustesse PDP vs ALE ===")
    print("Comparaison de la robustesse :")
    print("PDP :")
    print("  - Plus simple à calculer et interpréter")
    print("  - MAIS : biaisé si corrélations entre features")
    print("  - MAIS : peut extrapoler hors distribution")
    print("ALE :")
    print("  - Plus robuste aux corrélations")
    print("  - Respecte la distribution des données")
    print("  - MAIS : plus complexe à calculer")
    print("  - MAIS : sensible au découpage en intervalles")
    print("\nCONCLUSION :")
    print("- Si features indépendantes : PDP et ALE convergent")
    print("- Si corrélations : faire confiance à ALE")
    print("- Toujours comparer les deux pour validation")


def question_17_variables_masquant_biais():
    """
    Question 17 : Variables pouvant masquer un biais avec seulement PDP
    """
    print("\n=== Question 17 : Variables masquant les biais ===")
    print("Variables pouvant masquer un biais si on utilise seulement PDP :")
    print("1. Variables fortement corrélées avec le groupe protégé")
    print("   Ex: 'purpose=household' corrélé avec 'female'")
    print("2. Variables proxy du genre/âge/ethnie")
    print("   Ex: 'employment_duration' peut être proxy de l'âge")
    print("3. Variables d'interaction")
    print("   Ex: effect de 'amount' différent selon 'personal_status'")
    print("4. Variables avec causalité inverse")
    print("   Ex: 'duration' affecté par le genre dans la vraie vie")
    print("\nSOLUTION : Analyser les corrélations + utiliser ALE + tester fairness")


def question_18_validation_interpretations():
    """
    Question 18 : Validation des interprétations ALE pour décideurs
    """
    print("\n=== Question 18 : Validation pour décideurs bancaires ===")
    print("Méthodes de validation pour contrôleurs/décideurs bancaires :")
    print("1. VALIDATION STATISTIQUE :")
    print("   - Intervalles de confiance (bootstrap)")
    print("   - Tests de stabilité sur plusieurs échantillons")
    print("2. VALIDATION MÉTIER :")
    print("   - Cohérence avec connaissance experte bancaire")
    print("   - Revue par risk managers")
    print("3. VALIDATION RÉGLEMENTAIRE :")
    print("   - Conformité avec régulations (GDPR, EBA guidelines)")
    print("   - Tests de non-discrimination")
    print("4. VALIDATION TECHNIQUE :")
    print("   - Comparer avec autres méthodes XAI (SHAP, LIME)")
    print("   - Analyse de sensibilité aux hyperparamètres")
    print("5. DOCUMENTATION :")
    print("   - Rapport détaillé des hypothèses et limites")
    print("   - Traçabilité des décisions")


# ============================================================================
# PARTIE 5 : Analyse locale (Questions 19-21)
# ============================================================================

def question_19_analyse_locale(model, X_train, y_train):
    """
    Question 19 : Calculer effets ALE et PDP locaux pour individus avec bad credit
    """
    print("\n=== Question 19 : Analyse locale pour individus 'bad' ===")
    
    # Sélectionner 3 individus avec credit_risk = bad (y=0)
    bad_indices = np.where(y_train == 0)[0][:3]
    
    for i, idx in enumerate(bad_indices):
        print(f"\n--- Individu {i+1} (index {idx}) ---")
        individual = X_train.iloc[idx:idx+1]
        
        # Prédiction
        prob = model.predict_proba(individual)[0, 1]
        print(f"Probabilité 'good credit' : {prob:.3f}")
        
        # Afficher les valeurs des features
        print("\nValeurs des features :")
        for col in X_train.columns:
            print(f"  {col}: {individual[col].values[0]}")
        
        # Feature importance locale (contribution de chaque feature)
        # Calculer via différences marginales
        print("\nEffet local approché (différence avec moyenne) :")
        mean_prob = model.predict_proba(X_train).mean(axis=0)[1]
        print(f"  Écart à la moyenne : {prob - mean_prob:+.3f}")


def question_20_local_vs_global():
    """
    Question 20 : Comparer effets locaux et globaux - insights
    """
    print("\n=== Question 20 : Insights locaux vs globaux ===")
    print("Comparaison et insights :")
    print("EFFETS GLOBAUX (PDP/ALE) :")
    print("  - Montrent les tendances générales")
    print("  - Ex: 'généralement, montant élevé = meilleur crédit'")
    print("EFFETS LOCAUX (individu spécifique) :")
    print("  - Expliquent pourquoi CET individu a cette prédiction")
    print("  - Ex: 'votre montant élevé MAIS courte durée = mauvais signal'")
    print("\nINSIGHTS SUR LA DÉCISION INDIVIDUELLE :")
    print("1. Identifier les features qui poussent vers bad/good pour CET individu")
    print("2. Détecter si l'individu est atypique (comportement différent du global)")
    print("3. Proposer des actions concrètes (what-if : 'si vous augmentez duration...')")
    print("4. Valider si le modèle se comporte logiquement pour ce cas")


def question_21_combinaison_methodes():
    """
    Question 21 : Combiner PDP, ALE et Shapley values
    """
    print("\n=== Question 21 : Interprétation complète et hiérarchisée ===")
    print("Stratégie pour combiner PDP, ALE et SHAP :")
    print("\n1. NIVEAU GLOBAL (comprendre le modèle) :")
    print("   - ALE : effets marginaux robustes de chaque feature")
    print("   - PDP 2D : interactions entre features")
    print("   - Feature importance globale : variables les plus importantes")
    print("\n2. NIVEAU LOCAL (expliquer UNE prédiction) :")
    print("   - SHAP : contribution exacte de chaque feature pour cet individu")
    print("   - Waterfall plot : décomposition additive de la prédiction")
    print("\n3. HIÉRARCHIE D'ANALYSE :")
    print("   Étape 1 : ALE global → identifier top features et interactions")
    print("   Étape 2 : PDP 2D → comprendre les interactions importantes")
    print("   Étape 3 : SHAP local → expliquer décisions individuelles")
    print("   Étape 4 : Validation → comparer local vs global (cohérence)")
    print("\n4. RAPPORT COMPLET :")
    print("   - Executive summary : top 3 features (ALE)")
    print("   - Analyse détaillée : effets et interactions (PDP/ALE)")
    print("   - Exemples : cas individuels expliqués (SHAP)")
    print("   - Risques : biais potentiels identifiés")


# ============================================================================
# FONCTION PRINCIPALE
# ============================================================================

def main():
    """
    Exécute toutes les questions de l'exercice 1
    """
    print("="*80)
    print("EXERCICE 1 : Analyse PDP/ALE sur German Credit Dataset")
    print("="*80)
    
    # Chargement des données
    print("\nChargement des données...")
    X, y, df, label_encoders = load_and_prepare_data()
    print(f"Dataset chargé : {X.shape[0]} observations, {X.shape[1]} features")
    
    # Entraînement du modèle
    print("\nEntraînement du Random Forest...")
    model, X_train, X_test, y_train, y_test = train_model(X, y)
    
    # PARTIE 1 : Variables continues
    print("\n" + "="*80)
    print("PARTIE 1 : VARIABLES CONTINUES")
    print("="*80)
    question_1_pdp_amount(model, X_train)
    question_2_ale_amount(model, X_train)
    question_3_quartiles_analysis(X_train, model)
    question_4_interactions_credit_history()
    question_5_quantifier_interactions()
    
    # PARTIE 2 : Variables catégorielles
    print("\n" + "="*80)
    print("PARTIE 2 : VARIABLES CATÉGORIELLES")
    print("="*80)
    question_6_pdp_personal_status()
    question_7_ale_personal_status()
    question_8_purpose_effects(model, X_train, label_encoders)
    question_9_ale_correction()
    
    # PARTIE 3 : Interactions
    print("\n" + "="*80)
    print("PARTIE 3 : ANALYSE DES INTERACTIONS")
    print("="*80)
    question_10_ale_2d(model, X_train)
    question_11_zones_non_additives()
    question_12_interactions_local_vs_global()
    question_13_combinations_risk(model, X_train)
    question_14_strategie_visualisation()
    
    # PARTIE 4 : Biais et robustesse
    print("\n" + "="*80)
    print("PARTIE 4 : BIAIS ET ROBUSTESSE")
    print("="*80)
    question_15_biais_genre_emploi(model, X_train)
    question_16_robustesse_pdp_ale()
    question_17_variables_masquant_biais()
    question_18_validation_interpretations()
    
    # PARTIE 5 : Analyse locale
    print("\n" + "="*80)
    print("PARTIE 5 : ANALYSE LOCALE")
    print("="*80)
    question_19_analyse_locale(model, X_train, y_train)
    question_20_local_vs_global()
    question_21_combinaison_methodes()
    
    print("\n" + "="*80)
    print("EXERCICE 1 TERMINÉ")
    print("="*80)


if __name__ == "__main__":
    main()
