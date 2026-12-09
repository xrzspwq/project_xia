"""
######################################################
# ce fichier est seulement pour la recherche d'hyperparametres
meme cv et meme critere (F1 macro) que comparaison_modeles.py, train uniquement
"""
from sklearn.model_selection import GridSearchCV
from Datatset_import import X_train, y_train
from comparaison_modeles import cv, mlp ,RForestC,DTreeC 

# espace explore pour le mlp toutes les combinaisons sont teste
# MLP tour 3 meilleur F1 0.701 pour l'instant
grille_mlp = {
    "modele__hidden_layer_sizes": [(100,), (100, 50)],       
    "modele__alpha": [1.0, 3.0],                             
    "modele__activation": ["relu", "tanh"],                   
    "modele__learning_rate_init": [0.0001, 0.001, 0.01],      
}
"""
recherche_mlp = GridSearchCV(mlp, grille_mlp, cv=cv, scoring="f1_macro", n_jobs=-1)
recherche_mlp.fit(X_train, y_train)

print("\n" + "=" * 60)
print("les meilleurs hyperparametres MLP :", recherche_mlp.best_params_)
print(f"la meilleur F1 macro : {recherche_mlp.best_score_:.3f}")

"""
######################################################
# Foret aleatoire
grille_foret = {
    "modele__n_estimators": [100, 300],      
    "modele__max_depth": [None, 10, 20],       
    "modele__min_samples_leaf": [1, 2, 5],    
    "modele__max_features": ["sqrt", 0.3],   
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
print("Meilleurs hyperparametres Arbre :",recherche_tree_hp.best_params_)
print("\n" + "=" * 60)
print(f"Meilleur F1 macro : {recherche_tree_hp.best_score_:.3f}")        
