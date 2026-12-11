"""
######################################################
# STEP-4 : choix du modele final h
#analyse d'equite est ce qyue on peux vraimmentavour tous les decrocheur ou pas 
#toujours sur le train (cross_val_predict), le test n'est pas utilise
"""
import os
import pandas as pd
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import recall_score, f1_score
from Datatset_import import X_train, y_train
from comparaison_modeles import cv, RForestC_hp, reg_log_hp, boosting_hp, svm_hp, mlp_hp, DTreeC_hp, knn_hp, reg_lin

os.makedirs("steps_output", exist_ok=True)

#les 3 candidats pour h
candidats = {
    "Forêt (hp)": RForestC_hp,
    "Logistique (hp)": reg_log_hp,
    "Boosting (hp)": boosting_hp,
    "SVM (hp)": svm_hp,
    "MLP (hp)": mlp_hp,
    "Arbre (hp)": DTreeC_hp,
    "KNN (hp)": knn_hp,
    "Régression linéaire": reg_lin,
}

#groupes a comparer variable binaire 
groupes = {
    "Gender": {0: "femme", 1: "homme"},
    "Scholarship holder": {0: "non boursier", 1: "boursier"},
    "International": {0: "non international", 1: "international"},
    "Displaced": {0: "habite pres", 1: "habite loin"},
}

lignes = []
for nom, pipeline in candidats.items():
    y_pred = pd.Series(cross_val_predict(pipeline, X_train, y_train, cv=cv, n_jobs=-1),
                       index=y_train.index)

    for var, valeurs in groupes.items():
        for code, libelle in valeurs.items():
            masque = X_train[var] == code            
            vrai, pred = y_train[masque], y_pred[masque]
            vrais_dropout = vrai == "Dropout"
            lignes.append({
                "modele": nom,
                "variable": var,
                "groupe": libelle,
                "effectif": int(masque.sum()),
                "nb_dropout": int(vrais_dropout.sum()),
                #parmi les vrais decrocheurs du groupe combien sont retrouves
                "rappel_dropout": recall_score(vrai, pred, labels=["Dropout"], average="macro"),
                #parmi les vrais decrocheurs du groupe combien en vraai passent pour des diplomes
                "dropout_manques": (vrais_dropout & (pred == "Graduate")).sum() / vrais_dropout.sum(),
                "f1_macro": f1_score(vrai, pred, average="macro"),
            })

equite = pd.DataFrame(lignes).round(3)
print(equite.to_string(index=False))
equite.to_csv("steps_output/etape4_equite.csv", index=False)

resume = equite.pivot_table(index=["variable", "groupe"], columns="modele",
                            values="rappel_dropout", sort=False)
print("\n" + "=" * 60)
print(resume.to_string())