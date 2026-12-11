"""
######################################################
# ce fichier est seulement pour la recherche d'hyperparametres
meme cv et meme critere (F1 macro) que comparaison_modeles.py, train uniquement
"""
from sklearn.model_selection import GridSearchCV
from Datatset_import import X_train, y_train
from comparaison_modeles import cv, mlp ,RForestC,DTreeC,reg_log, boosting, svm, knn
import pandas as pd
import os

"""
def sauv_resultats(recherche, nom):
    res = pd.DataFrame(recherche.cv_results_)
   
    params = [c for c in res.columns if c.startswith("param_")]
    colonnes = ["rank_test_score", "mean_test_score", "std_test_score", "mean_fit_time"] + params
    res = res[colonnes].sort_values("rank_test_score").round(4)
    #jai changer ca pour qui sio on relance ca va mettre directement dans le dossier resultata qui va regrouper tous les resultat
    os.makedirs("resultats", exist_ok=True)
    res.to_csv(f"resultats/hp_{nom}.csv", index=False)
"""


# espace explore pour le mlp toutes les combinaisons sont teste
# MLP tour 3 meilleur F1 0.701 

grille_mlp = {
    "modele__hidden_layer_sizes": [(100,), (100, 50)],
    "modele__alpha": [1.0, 3.0],
    "modele__activation": ["relu", "tanh"],
    "modele__learning_rate_init": [0.0001, 0.001, 0.01],
    "modele__max_iter": [3000],   
}
recherche_mlp = GridSearchCV(mlp, grille_mlp, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_mlp.fit(X_train, y_train)
#sauv_resultats(recherche_mlp, "mlp_t3_3000iter")

print("\n" + "=" * 60)
print("les meilleurs hyperparametres MLP :", recherche_mlp.best_params_)
print(f"la meilleur F1 macro : {recherche_mlp.best_score_:.3f}")


######################################################
# Foret aleatoire
# tour 2  n_estimators=300 etait au bord on teste plus d'arbres et moins de colonnes
grille_foret = {
    "modele__n_estimators": [300, 500],
    "modele__max_features": ["sqrt", "log2"],
}

recherche_foret = GridSearchCV(RForestC, grille_foret, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_foret.fit(X_train, y_train)
#sauv_resultats(recherche_foret, "foret_t2")

print("\n" + "=" * 60)
print("Meilleurs hyperparametres foret :", recherche_foret.best_params_)
print(f"Meilleur F1 macro : {recherche_foret.best_score_:.3f}")

######################################################
#Arbre de décision
param_grid_tree = {
    "modele__criterion": ["gini", "entropy"],
    "modele__max_depth": [3, 4, 5, 6, 7],
    "modele__min_samples_leaf": [15, 25, 40, 60],
    "modele__class_weight": [None, "balanced"],
}

recherche_tree_hp = GridSearchCV(DTreeC, param_grid_tree, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_tree_hp.fit(X_train, y_train)
#sauv_resultats(recherche_tree_hp, "arbre_t2")   

print("\n" + "=" * 60)
print("Meilleurs hyperparametres arbre :", recherche_tree_hp.best_params_)
print(f"Meilleur F1 macro : {recherche_tree_hp.best_score_:.3f}")      


######################################################
# Regression logistique
grille_reg_log = {
    "modele__C": [0.01, 0.1, 1, 10, 100],    
}

recherche_reg_log = GridSearchCV(reg_log, grille_reg_log, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_reg_log.fit(X_train, y_train)
#sauv_resultats(recherche_reg_log, "reg_log")  

print("\n" + "=" * 60)
print("Meilleurs hyperparametres regression logistique :", recherche_reg_log.best_params_)
print(f"Meilleur F1 macro : {recherche_reg_log.best_score_:.3f}")



######################################################
# Gradient boosting
grille_boosting = {
    "modele__learning_rate": [0.01, 0.03, 0.05],
    "modele__max_iter": [50, 100, 200],
    "modele__max_depth": [4, 6, 8],
}

recherche_boosting = GridSearchCV(boosting, grille_boosting, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_boosting.fit(X_train, y_train)
#sauv_resultats(recherche_boosting, "boosting_t2")

print("\n" + "=" * 60)
print("Meilleurs hyperparametres gradient boosting :", recherche_boosting.best_params_)
print(f"Meilleur F1 macro : {recherche_boosting.best_score_:.3f}")


######################################################
# SVM RBF 
grille_svm = {
    "modele__estimator__C": [10, 30, 100],
    "modele__estimator__gamma": [0.0003, 0.001, 0.003],
}

recherche_svm = GridSearchCV(svm, grille_svm, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_svm.fit(X_train, y_train)
#sauv_resultats(recherche_svm, "svm_t3")  

print("\n" + "=" * 60)
print("Meilleurs hyperparametres SVM :", recherche_svm.best_params_)
print(f"Meilleur F1 macro : {recherche_svm.best_score_:.3f}")



######################################################
# KNN
grille_knn = {
    "modele__n_neighbors": [5, 11, 21, 31, 51],    
    "modele__weights": ["uniform", "distance"],     
    "modele__p": [1, 2],                            
}

recherche_knn = GridSearchCV(knn, grille_knn, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_knn.fit(X_train, y_train)
#sauv_resultats(recherche_knn, "knn")   

print("\n" + "=" * 60)
print("Meilleurs hyperparametres KNN :", recherche_knn.best_params_)
print(f"Meilleur F1 macro : {recherche_knn.best_score_:.3f}")