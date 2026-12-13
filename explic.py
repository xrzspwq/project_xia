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
import json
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

###############################################################################################3
#6.3 DICE on veux savoir on change quoi pour que le model predise autre chose 
classe_visee = { 0: 2,
                 1:2,
                 2:0,
            }

actionable = [
            "Debtor",
            "Tuition fees up to date",
            "Curricular units 1st sem (approved)",
            "Curricular units 1st sem (grade)",
            "Curricular units 2nd sem (approved)",
            "Curricular units 2nd sem (grade)",
            ]

train_df = X_train.copy()
train_df["Target"] = y_train.map({"Dropout": 0, "Enrolled": 1, "Graduate": 2})

#on prend toutes les collone not just les var numerique 
d = dice_ml.Data(dataframe = train_df , continuous_features= cols , outcome_name="Target")
m = dice_ml.Model(model=h, backend="sklearn")
dice = dice_ml.Dice(data_interface=d,model_interface=m,method="random")


resultats = []

#variables qui sont meiux quand elles montent pour passe graduate 
monter = ["Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
          "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
          "Tuition fees up to date"]
#unites validees unites inscrites du meme semestre 
inscrites = {"Curricular units 1st sem (approved)": "Curricular units 1st sem (enrolled)",
             "Curricular units 2nd sem (approved)": "Curricular units 2nd sem (enrolled)"}
maxi = {"Curricular units 1st sem (grade)": 20, "Curricular units 2nd sem (grade)": 20,
        "Tuition fees up to date": 1, "Debtor": 1}

#on prend chaque x et on regarde ce que h predit 
for id_ in ids:
    x = X_test.loc[[id_]]
    p = int(h.predict(x)[0])
    visee = classe_visee[p]

    #theorie du domaine pour graduate on ne peut que sameliorer pour dropout que se degrader
    limites = {}
    #du coup pour chque var actionnable 
    for c in actionable:
        actuel = x[c].iloc[0]
        #la notion de max pour la var enfaite ca se comprend differementpour chaque varriable 
        haut = x[inscrites[c]].iloc[0] if c in inscrites else maxi[c]
        if (c in monter) == (visee == 2):  
            limites[c] = [actuel, haut]
        else:
            limites[c] = [0, actuel]

    try:
        cf = dice.generate_counterfactuals(x, total_CFs=1, desired_class=visee,
                                           features_to_vary=actionable,
                                           permitted_range=limites, random_seed=42)
        x2 = cf.cf_examples_list[0].final_cfs_df[cols].astype(X_train.dtypes.to_dict())
        
        changes = []
        for c in actionable:
            avant = round(float(x[c].iloc[0]), 2)
            apres = round(float(x2[c].iloc[0]), 2)
            if avant != apres:
                changes.append(f"{datamean[c][4]} : {avant} -> {apres}")
        nouvelle = Ordre[int(h.predict(x2)[0])]
    except Exception:
        #aucun contrefactuel realiste trouve dans les limite cest aussi un resultat
        changes = []
        nouvelle = "aucun contrefactuel realiste"

    resultats.append({"id": id_, "classe_predite": Ordre[p], "classe_visee": Ordre[visee],
                      "changements": " ; ".join(changes), "nouvelle_prediction": nouvelle})
#on enregistre tous dans un csv 
dice_tab = pd.DataFrame(resultats)
dice_tab.to_csv("steps_output/etape6_dice.csv", index=False)
print(dice_tab.to_string(index=False))


#verification pour ceux sans contrefactuel est ce vraiment impossible 
#on met chaque etudiant dans le meilleur cas permis 
sans_cf = dice_tab[dice_tab["nouvelle_prediction"] == "aucun contrefactuel realiste"]["id"]
for id_ in sans_cf:
    meilleur = X_test.loc[[id_]].copy()
    for c in inscrites:
        meilleur[c] = meilleur[inscrites[c]]            
    meilleur["Curricular units 1st sem (grade)"] = 20
    meilleur["Curricular units 2nd sem (grade)"] = 20
    meilleur["Tuition fees up to date"] = 1
    meilleur["Debtor"] = 0
    proba = h.predict_proba(meilleur)[0]
    print(id_, "meilleur cas ->", Ordre[int(h.predict(meilleur)[0])], "| p_Graduate =", round(proba[2], 3))

#s'il y a des probleme de format pour le json
def good_format(x):
    if isinstance(x,np.floating): 
        return float(x)
    elif isinstance(x,np.integer):
        return round(int(x),3)

"""
######################################################
# STEP-6.4 : serialisation des explications en texte structure
#les memes textes serviront poir le N1, N2, N3 et a tous les LLM plus tard
"""

#on relit les csv dont on a besoins 
shap_tab = pd.read_csv("steps_output/etape6_shap.csv")
anchors_tab = pd.read_csv("steps_output/etape6_anchors.csv")
dice_tab = pd.read_csv("steps_output/etape6_dice.csv")
mp = pd.read_csv("steps_output/etape5_mise_au_point_decodees.csv")
inst = pd.read_csv("steps_output/etape5_instances_decodees.csv")


#l'etudiant avec ses valeurs lisibles enfaite on ne donnera pas la vrai classe au LLM
def texte_instance(ligne):
    lignes = [f'<instance id="{ligne["id"]}">']
    for col in ligne.index:
        if col in ["id", "vraie", "predite", "p_Dropout", "p_Enrolled", "p_Graduate"]:
            continue
        valeur = ligne[col]
        if isinstance(valeur, float):
            valeur = round(valeur, 2)
        lignes.append(f"{col} = {valeur}")
    lignes.append("</instance>")
    return "\n".join(lignes)


# la prediction de h avec ces proba
def texte_prediction(ligne):
    texte = '<prediction classe="' + ligne["predite"] + '">\n'
    for classe in ["Dropout", "Enrolled", "Graduate"]:
        proba = round(ligne["p_" + classe], 3)
        texte = texte + "P(" + classe + ") = " + str(proba) + "\n"
    texte = texte + "</prediction>"
    return texte

# pour sahp on prend les 7 variables et la ligne autres variables avec le sens de chaque contribution
def texte_shap(id_):
    # les 8 lignes de cet etudiant dans le tableau SHAP
    t = shap_tab[shap_tab["id"] == id_]
    classe = t["classe_expliquee"].iloc[0]

    texte = '<explication_xai methode="SHAP" classe="' + classe + '">\n'

    for i in range(len(t)):
        variable = t["variable"].iloc[i]
        valeur = t["valeur"].iloc[i]
        contribution = round(t["contribution"].iloc[i], 3)

        if variable == "autres variables":
            texte = texte + "autres variables : contribution totale " + str(contribution) + "\n"
        else:
            if contribution > 0:
                sens = "augmente"
            else:
                sens = "diminue"
            texte = texte + str(contribution) + " " + variable + " = " + str(valeur) + " (" + sens + " le score de " + classe + ")\n"

    texte = texte + "</explication_xai>"
    return texte


#pour lancre on met la regle sa precision et sa couverture
def texte_anchors(id_):
    # on recupere la regle de l'etudiant
    r = anchors_tab[anchors_tab["id"] == id_].iloc[0]

    texte = '<explication_xai methode="Anchors" classe="' + r["classe"] + '">\n'
    texte += "SI " + r["regle"] + " ALORS " + r["classe"] + "\n"
    texte += "precision : " + str(r["precision"]) + "\n"
    texte += "couverture : " + str(r["couverture"]) + "\n"
    texte += "</explication_xai>"
    return texte


#pour dice on met les changements ou l'absence de contrefactuel realiste
def texte_dice(id_):
    #on recupere le contrefactuel de chaque etudiant
    r = dice_tab[dice_tab["id"] == id_].iloc[0]

    texte = '<explication_xai methode="Contrefactuel" classe_predite="' + r["classe_predite"]
    texte += '" classe_visee="' + r["classe_visee"] + '">\n'

    if r["nouvelle_prediction"] == "aucun contrefactuel realiste":
        texte += "aucun contrefactuel realiste trouve\n"
    else:
       
        for changement in r["changements"].split(" ; "):
            texte += "- " + changement + "\n"
        texte += "nouvelle prediction : " + r["nouvelle_prediction"] + "\n"

    texte += "</explication_xai>"
    return texte


#on va faire un dico par etudiant 
def tous_les_textes(ligne, groupe):
    id_ = int(ligne["id"])
    return {
        "groupe": groupe,
        "instance": texte_instance(ligne),
        "prediction": texte_prediction(ligne),
        "SHAP": texte_shap(id_),
        "Anchors": texte_anchors(id_),
        "Contrefactuel": texte_dice(id_),
    }

sorties = {}

#les 3 etudiant pour mise au point
for i in range(len(mp)):
    ligne = mp.iloc[i]
    sorties[int(ligne["id"])] = tous_les_textes(ligne, "mise_au_point")

#les 15 de levaluation
for i in range(len(inst)):
    ligne = inst.iloc[i]
    sorties[int(ligne["id"])] = tous_les_textes(ligne, "evaluation")

# le json pour les llm a leptape dapres
fichier = open("steps_output/etape6_serialisation.json", "w", encoding="utf-8")
json.dump(sorties, fichier, ensure_ascii=False, indent=2)
fichier.close()


# un fichier texte pour relire facilement
fichier = open("steps_output/etape6_serialisation.txt", "w", encoding="utf-8")

for id_ in sorties:
    blocs = sorties[id_]
    fichier.write("===== etudiant " + str(id_) + " (" + blocs["groupe"] + ") =====\n")
    fichier.write(blocs["instance"] + "\n\n")
    fichier.write(blocs["prediction"] + "\n\n")
    fichier.write(blocs["SHAP"] + "\n\n")
    fichier.write(blocs["Anchors"] + "\n\n")
    fichier.write(blocs["Contrefactuel"] + "\n\n")

fichier.close()

