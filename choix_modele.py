"""
######################################################
# STEP-4 : choix du modele final h
analyse d'equite est ce qyue on peux vraimmentavour tous les decrocheur ou pas 
tableau de decision tous les critere pour les 3 meilleurs model

"""
import os
import pandas as pd
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import recall_score, f1_score
from Datatset_import import X_train, y_train
from comparaison_modeles import cv, RForestC_hp, reg_log_hp, boosting_hp, svm_hp, mlp_hp, DTreeC_hp, knn_hp, reg_lin

os.makedirs("steps_output", exist_ok=True)

#cest meiux de faire avec tous les models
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
#cest la paertie des perssone qui decroche mais qui sont predit comme si ils avaient graduated
manques_global = {}

lignes = []
for nom, pipeline in candidats.items():
    y_pred = pd.Series(cross_val_predict(pipeline, X_train, y_train, cv=cv, n_jobs=-1),
                       index=y_train.index)
    vrais = y_train == "Dropout"
    manques_global[nom] = round((vrais & (y_pred == "Graduate")).sum() / vrais.sum(), 3)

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
                #parmi les vrais decrocheurs du groupe combien ont arrive retrouves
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

######################################################
#tableau de decision tous les criteres pour les 3 candidats
#on reli les resultats deja calcules a l'etape 3 au lieu de les recalculer
perf = pd.read_csv("steps_output/etape3_hp_comp.csv").set_index("modele")
calib = pd.read_csv("steps_output/etape3_calibration.csv").set_index("modele")

# les noms ne sont pas ecrits pareil dans etape3_hp_comp.csv
noms_perf = {"Forêt (hp)": "Forêt aleatoire (hp)",
             "Logistique (hp)": "regression logistique (hp)",
             "Boosting (hp)": "Gradient boosting (hp)"}
#criteres qualitatif
xai = {"Forêt (hp)": "TreeSHAP exact", "Logistique (hp)": "SHAP lineaire exact",
       "Boosting (hp)": "TreeSHAP exact"}
llm = {"Forêt (hp)": "difficile (300 arbres)", "Logistique (hp)": "facile (1 coefficient par variable)",
       "Boosting (hp)": "difficile (100 arbres)"}

decision = []
for nom in ["Forêt (hp)", "Logistique (hp)", "Boosting (hp)"]:
    p = perf.loc[noms_perf[nom]]
    boursiers = equite[(equite["modele"] == nom) & (equite["groupe"] == "boursier")].iloc[0]
    decision.append({
        "modele": nom,
        "f1_macro": p["f1_macro"],
        "stabilite_ecart_type": p["f1_ecart_type"],
        "rappel_dropout": p["rappel_dropout"],
        "dropout_manques": manques_global[nom],
        "brier_dropout": calib.loc[nom, "brier_dropout"],
        "boursiers_manques": boursiers["dropout_manques"],
        "temps_entrainement_s": p["temps_entrainement_s"],
        "compatibilite_xai": xai[nom],
        "description_llm": llm[nom],
    })

tab_decision = pd.DataFrame(decision).round(3)
print("\n" + "=" * 60)
print(tab_decision.to_string(index=False))
tab_decision.to_csv("steps_output/etape4_decision.csv", index=False)