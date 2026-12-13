"""
######################################################
# STEP-6 : explications XAI
# 6.1 SHAP top 7 des variables pour la classe predite de chaque instance
"""
import joblib
import numpy as np
import pandas as pd
import shap
import dice_ml
from Datatset_import import X_train, X_test, datamean, numeriques, y_train
from comparaison_modeles import Ordre
from decodage import decoder
from anchor import anchor_tabular
from decodage import libelles
from instance import pred 

h = joblib.load("modeles/h.joblib")
#on fait one-hot et la normalisation
pre = h.named_steps["pretraitement"]   
# regression logistique 
reg_log = h.named_steps["modele"]           

# les 3 etudiant de mise au point d'abord puis les 15
mp = pd.read_csv("steps_output/etape5_mise_au_point.csv", index_col="id")
inst = pd.read_csv("steps_output/etape5_instances.csv", index_col="id")
ids = list(mp.index) + list(inst.index)

#SHAP travaille sur les 117 colonnes apres encodage
Xt_train = pre.transform(X_train)
Xt = pre.transform(X_test.loc[ids])
masker = shap.maskers.Independent(Xt_train, max_samples=len(Xt_train))
explainer = shap.LinearExplainer(reg_log, masker)
sv = np.array(explainer.shap_values(Xt))
if sv.shape[0] == len(Ordre):                   
    sv = sv.transpose(1, 2, 0)

#verification base  somme des contributions score du modele 
score = reg_log.decision_function(Xt)
ecart = np.abs(np.array(explainer.expected_value) + sv.sum(axis=1) - score).max()
print(f"verification SHAP (doit etre ~0) : {ecart:.2e}")

#a quelle variable d'origine appartient chaque colonne
noms = [n.split("__")[-1] for n in pre.get_feature_names_out()]
def origine(n):
    return max([c for c in X_train.columns if n == c or n.startswith(c + "_")], key=len)
groupe = [origine(n) for n in noms]

lisible = decoder(X_test.loc[ids])
lignes = []
 #on fait lexplication de la classe predite
for i, id_ in enumerate(ids):
    #donc pour letudiant la classe preite est soit 0 , 1 ou 2 
    k = int(reg_log.predict(Xt[i:i + 1])[0])  
    # on additionne les colonnes one-hot d'une meme variable 36 contributions
    contrib = pd.Series(sv[i, :, k], index=groupe).groupby(level=0).sum()
    contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
    for rang, (col, val) in enumerate(contrib.head(7).items(), 1):
        nom = datamean[col][4]
        v = lisible.loc[id_, nom]
        lignes.append({"id": id_, "classe_expliquee": Ordre[k], "rang": rang, "variable": nom,
                       "valeur": round(v, 2) if isinstance(v, float) else v,
                       "contribution": round(val, 3)})
    lignes.append({"id": id_, "classe_expliquee": Ordre[k], "rang": 8,
                   "variable": "autres variables", "valeur": "", "contribution": round(contrib.iloc[7:].sum(), 3)})

shap_tab = pd.DataFrame(lignes)
shap_tab.to_csv("steps_output/etape6_shap.csv", index=False)
print(shap_tab[shap_tab["id"].isin(mp.index)].to_string(index=False))

######################################################
# 6.2on on va faire lancrage pour une regle simple que on puisse lire et comprendre pourquoi nos model on pris certte decision 
# et on va utiliser anchor-exp parceque alibi ne s'installe pas cuz la verssion de python es trop avence 
# anchor tire des etudiants au hasard etant donne que on a la eme grainedonc on a les memes regles a chaque fois
cols = list(X_train.columns)
np.random.seed(42) 
#variables categorielles et binaires 
cat = list(libelles)  
#on fait une numerotation incrementale 
X_tout = pd.concat([X_train, X_test])
#enfaite codes_cat ca va permetre de passer des codes de base vers lindexation incrmentale 
codes_cat = {c: sorted(X_tout[c].unique()) for c in cat}
#on va transformer en tab de nombre numpy classique vu que anchor ne peut pas lire direct quand cest de type pandas
def vers_numeros(X):
    X = X.copy()
    for c in cat:
        X[c] = X[c].map({code: i for i, code in enumerate(codes_cat[c])})
    return X.to_numpy(dtype=float)

#noms lisibles des categories pour les regle
noms_cat = {cols.index(c): [str(libelles[c].get(int(code), code)) for code in codes_cat[c]] for c in cat}

#h recoit des numero on remet les vrais codes avant de predire donc en soit on fait exactement le cpontraire de vers_numeros
def predire(arr):
    df = pd.DataFrame(arr, columns=cols)
    for c in cat:
        df[c] = [codes_cat[c][int(i)] for i in df[c]]
    return h.predict(df.astype(X_train.dtypes.to_dict()))
#en va donner le nom des classe des nom de var des nom de categorie ect pour que explain instance puisse faire la regle pour chque etudiant
anchor_exp = anchor_tabular.AnchorTabularExplainer(
    Ordre, [datamean[c][4] for c in cols], vers_numeros(X_train), noms_cat)

X_num = vers_numeros(X_test.loc[ids])
regles = []
for i, id_ in enumerate(ids):
    exp = anchor_exp.explain_instance(X_num[i], predire, threshold=0.95)
    regles.append({"id": id_,
                   "classe": Ordre[int(predire(X_num[i:i + 1])[0])],
                   "regle": " ET ".join(exp.names()),
                   "precision": round(exp.precision(), 3),
                   "couverture": round(exp.coverage(), 3),
                   "nb_conditions": len(exp.names())})
    print(id_, "fait")

anchors_tab = pd.DataFrame(regles)
#on enregistre le tous dans un csv
anchors_tab.to_csv("steps_output/etape6_anchors.csv", index=False)
print(anchors_tab.to_string(index=False))

classe_visee = { 0: 2,
                 1:2,
                 2:0,
            }

actionable = [
            "Previous qualification (grade)",
            "Admission grade",
            "Tuition fees up to date",
            "Curricular units 1st sem (approved)",
            "Curricular units 1st sem (grade)",
            "Curricular units 2nd sem (approved)",
            "Curricular units 2nd sem (grade)",
            ]

train_df = X_train.copy()
train_df["Target"] = y_train.map({"Dropout": 0, "Enrolled": 1, "Graduate": 2})

d = dice_ml.Data(dataframe = train_df , continuous_features= numeriques , outcome_name="Target")
m = dice_ml.Model(model=h, backend="sklearn")
dice = dice_ml.Dice(data_interface=d,model_interface=m,method="random")


cf_list = []
for i in range(len(pred)) : 
    cf_list.append(dice.generate_counterfactuals(X_test.iloc[[i]],total_CFs=1,desired_class=classe_visee[pred[i]],features_to_vary=actionable))

for c in cf_list :
    c.visualize_as_dataframe(show_only_changes=True)