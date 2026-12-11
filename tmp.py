"""
######################################################
# ce fichier est seulement pour la recherche d'hyperparametres
meme cv et meme critere (F1 macro) que comparaison_modeles.py, train uniquement
"""
from sklearn.model_selection import GridSearchCV
from Datatset_import import X_train, y_train
from comparaison_modeles import cv, mlp ,RForestC,DTreeC,reg_log, boosting, svm, knn,model_trad
import pandas as pd
import os.path

File_ = None
best_models = []

if os.path.isfile("./best_models.csv"):
    File_ = pd.read_csv("./best_models.csv")



"""
# espace explore pour le mlp toutes les combinaisons sont teste
# MLP tour 3 meilleur F1 0.701 pour l'instant
grille_mlp = {
    "modele__hidden_layer_sizes": [(100,), (100, 50)],       
    "modele__alpha": [1.0, 3.0],                             
    "modele__activation": ["relu", "tanh"],                   
    "modele__learning_rate_init": [0.0001, 0.001, 0.01],      
}

recherche_mlp = GridSearchCV(mlp, grille_mlp, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_mlp.fit(X_train, y_train)

print("\n" + "=" * 60)
print("les meilleurs hyperparametres MLP :", recherche_mlp.best_params_)
print(f"la meilleur F1 macro : {recherche_mlp.best_score_:.3f}")
"""

######################################################
# Foret aleatoire
# tour 2  n_estimators=300 etait au bord on teste plus d'arbres et moins de colonnes
grille_foret = {
    "modele__n_estimators": [300, 500],
    "modele__max_features": ["sqrt", "log2"],
}

recherche_foret = GridSearchCV(RForestC, grille_foret, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_foret.fit(X_train, y_train)

print("\n" + "=" * 60)
print("Meilleurs hyperparametres foret :", recherche_foret.best_params_)
print(f"Meilleur F1 macro : {recherche_foret.best_score_:.3f}")

######################################################
#Arbre de décision
param_grid_tree = {
    "modele__criterion": ["gini", "entropy"],
    "modele__max_depth": [7, 10, 15,25,30],# 7 10 5 
    "modele__min_samples_leaf": [5, 10, 15,25,30],# 10 5
    "modele__min_samples_split": [2, 18, 19, 20,30],# 2 20
    "modele__max_features": [None, "sqrt", "log2"],
    "modele__class_weight": [None, "balanced"],
}

recherche_tree_hp = GridSearchCV(DTreeC,param_grid=param_grid_tree, cv=cv, scoring="f1_macro",refit=True,n_jobs=-1)
recherche_tree_hp.fit(X= X_train, y= y_train)
print("\n" + "=" * 60)
print("Meilleurs hyperparametres Arbre :",recherche_tree_hp.best_params_)
print(f"Meilleur F1 macro : {recherche_tree_hp.best_score_:.3f}")     

if File_ is not None :
    if len(File_["modele"]=="Arbre de décision") == 0 :
        if File_.loc[File_["modele"]=="Arbre de décision","f1_macro"].item() < recherche_tree_hp.best_score_:
            File_.loc[File_["modele"]=="Arbre de décision","f1_macro"] = pd.Series({
                "modele": model_trad[type(recherche_tree_hp.best_estimator_[1]).__name__],
                "best_params": recherche_tree_hp.best_params_,
                "f1_macro": recherche_tree_hp.best_score_,
        })
else


"""
######################################################
# Regression logistique
grille_reg_log = {
    "modele__C": [0.01, 0.1, 1, 10, 100],     # inverse de la regularisation (petit C = forte regularisation)
}

recherche_reg_log = GridSearchCV(reg_log, grille_reg_log, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_reg_log.fit(X_train, y_train)

print("\n" + "=" * 60)
print("Meilleurs hyperparametres regression logistique :", recherche_reg_log.best_params_)
print(f"Meilleur F1 macro : {recherche_reg_log.best_score_:.3f}")

"""

######################################################
# Gradient boosting
grille_boosting = {
    "modele__learning_rate": [0.01, 0.03, 0.05],
    "modele__max_iter": [50, 100, 200],
    "modele__max_depth": [4, 6, 8],
}

recherche_boosting = GridSearchCV(boosting, grille_boosting, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_boosting.fit(X_train, y_train)

print("\n" + "=" * 60)
print("Meilleurs hyperparametres gradient boosting :", recherche_boosting.best_params_)
print(f"Meilleur F1 macro : {recherche_boosting.best_score_:.3f}")


######################################################
# SVM RBF 
grille_svm = {
    "modele__estimator__C": [10, 30, 100],
    "modele__estimator__gamma": [0.003, 0.01, 0.03],
}

recherche_svm = GridSearchCV(svm, grille_svm, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_svm.fit(X_train, y_train)

print("\n" + "=" * 60)
print("Meilleurs hyperparametres SVM :", recherche_svm.best_params_)
print(f"Meilleur F1 macro : {recherche_svm.best_score_:.3f}")

"""

######################################################
# KNN
grille_knn = {
    "modele__n_neighbors": [5, 11, 21, 31, 51],     # nombre de voisins consultes
    "modele__weights": ["uniform", "distance"],     # voisins egaux, ou les plus proches comptent plus
    "modele__p": [1, 2],                            # distance : 1 = Manhattan, 2 = euclidienne
}

recherche_knn = GridSearchCV(knn, grille_knn, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_knn.fit(X_train, y_train)

print("\n" + "=" * 60)
print("Meilleurs hyperparametres KNN :", recherche_knn.best_params_)
print(f"Meilleur F1 macro : {recherche_knn.best_score_:.3f}")
"""