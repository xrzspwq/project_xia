"""
######################################################
# STEP-5 : instances a expliquer
# h = reg log reglee entrainee sur tout le train
# 15 instances du testet 3 pour la mise au point des prompts
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from Datatset_import import X_train, y_train, X_test, y_test
from comparaison_modeles import reg_log_hp, Ordre
from sklearn.metrics import f1_score, recall_score
from decodage import decoder

os.makedirs("modeles", exist_ok=True)
os.makedirs("steps_output", exist_ok=True)

#on va coder les classe en nombre le meme ordre que on a utiliser avant 0 pour dropout ainssi de suite
code = {c: i for i, c in enumerate(Ordre)}
y_train_num = y_train.map(code).astype(int)

# h entraine sur tout le train pas que 4/5 de train puis sauvegarde et on a clone juste pour nepas modifier le papline dans comparaison_modeles
h = clone(reg_log_hp).fit(X_train, y_train_num)
joblib.dump(h, "modeles/h.joblib")

# on utilise enfin le test on utilise predict_proaba qui va donner pour chaque etudiant 3 proba dont la somme est 1 
proba = h.predict_proba(X_test)
#un tab quui a une ligne par etudiant et on les index pour pouvoir les retrouver apres en utilisant dice et shap
#la classse predite  cest celle qui aura la plus rande proba
res = pd.DataFrame(proba, columns=[f"p_{c}" for c in Ordre], index=X_test.index)
res.insert(0, "vraie", y_test)
res.insert(1, "predite", [Ordre[i] for i in proba.argmax(axis=1)])
res["p_max"] = proba.max(axis=1)
res["erreur"] = res["vraie"] != res["predite"]
res["incertaine"] = res["p_max"] < 0.6

rng = np.random.default_rng(42)

#on prend 5 etudaint pour une classe 1 erreur 1 incertaine 3 cas typiques 
#
def tirer(classe):
    groupe = res[res["vraie"] == classe]
    typiques = groupe[~groupe["erreur"] & ~groupe["incertaine"]]
    choisis = list(rng.choice(groupe[groupe["erreur"]].index, size=1))
    dispo = groupe[groupe["incertaine"]].index.difference(choisis)
    choisis += list(rng.choice(dispo, size=1))
    dispo = typiques.index.difference(choisis)
    choisis += list(rng.choice(dispo, size=3, replace=False))
    return choisis

ids = [i for c in Ordre for i in tirer(c)]
instances = res.loc[ids].round(3)

# 3 instance de mise au point une par classe differentes des 15
autres = res.drop(index=ids)
ids_mp = [rng.choice(autres[autres["vraie"] == c].index) for c in Ordre]
mise_au_point = res.loc[ids_mp].round(3)

instances.to_csv("steps_output/etape5_instances.csv", index_label="id")
mise_au_point.to_csv("steps_output/etape5_mise_au_point.csv", index_label="id")

print(f"exactitude de h sur le test : {(~res['erreur']).mean():.3f}")
print("\n15 instances :")
print(instances.to_string())
print("\npar classe :", instances["vraie"].value_counts().to_dict())
print("erreurs :", int(instances["erreur"].sum()), "| incertaines :", int(instances["incertaine"].sum()))
print("\nmise au point :")
print(mise_au_point.to_string())

# scores de h sur le test
y_test_num = y_test.map(code).astype(int)
pred = h.predict(X_test)
manques = ((y_test_num == 0) & (pred == 2)).sum() / (y_test_num == 0).sum()
print(f"h sur le test : F1 macro {f1_score(y_test_num, pred, average='macro'):.3f} | "
      f"rappel Dropout {recall_score(y_test_num, pred, labels=[0], average='macro'):.3f} | "
      f"decrocheurs predits Graduate {manques:.1%}")

#la partie de 5.3 pour avoir tableau lisible
cols = ["vraie", "predite", "p_Dropout", "p_Enrolled", "p_Graduate"]
lisible = pd.concat([instances[cols], decoder(X_test.loc[ids])], axis=1)
lisible_mp = pd.concat([mise_au_point[cols], decoder(X_test.loc[ids_mp])], axis=1)
lisible.to_csv("steps_output/etape5_instances_decodees.csv", index_label="id")
lisible_mp.to_csv("steps_output/etape5_mise_au_point_decodees.csv", index_label="id")
print(lisible.T.to_string())  