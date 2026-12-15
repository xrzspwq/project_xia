"""
######################################################
# STEP-3: Comparaison de modèles




LISER LES COMMENTAIRE AVANT D"AJOUTER D"AUTRE MODELES SVPPPPPPPPPP

N'UTILISER PAS X ET Y_TESTT

SI VOUS UTILISER UN MODEL OU IL FAUT DES DONNES NORMLALISER UTILISER encodeur_normalise plutot que encodeur

UTILISER class_weight="balanced" quand  desequilibre des donees 

utiliser un random_state qui est a 42 ne changer pas pur vos models le prof l'a dit dans le sujet 
ET jai mis une var de cross valiation directement cest cv  voius la reutiliser directement pour vos modeles donc vous avez meme pas loccas de le changer 

DOCN SI VOUS VOULER AJOUTER UN MODLES JUSTE VOUS FAITE VOTRE IMPORT VOUS AJOUTER UN PIPLINE ET VOUS UTILISEER LA FONCTION EVALUER DIRECT  
"""
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.linear_model import LogisticRegression , LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from Datatset_import import X_train, y_train, encodeur, encodeur_normalise
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV ,CalibrationDisplay
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import make_scorer, recall_score, confusion_matrix, ConfusionMatrixDisplay
import pandas as pd
from sklearn.base import clone
import matplotlib.pyplot as plt
import os
import ast

#validation croise stratifie 5 folds mme graine 42 
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

#on calcule le rappel pour chauqe class detudiant donc parmis les etudiant de chaque de chaque classe combien nos modeles retrouve 
scorers = {
    "f1_macro": "f1_macro",
    "accuracy": "accuracy",
    "rappel_dropout":  make_scorer(recall_score, labels=["Dropout"],  average="macro"),
    "rappel_enrolled": make_scorer(recall_score, labels=["Enrolled"], average="macro"),
    "rappel_graduate": make_scorer(recall_score, labels=["Graduate"], average="macro"),
}

#liste qui va stocker les resultat a chaque appel a evaluer 
resultats = []
# ordre des classe on la besoin pour les matrice de confusion donc on lenleve de reglincalssifieur 
Ordre = ["Dropout", "Enrolled", "Graduate"]
#ca cest pour la regression lineaire 
#alr laregression lineaire ne predit pas une classe mais plutot un nbr donc 
#on traduit la cible en nombre soit 0 1 2  puis fait un arondit la prediction pour retrouver une classe
class RegLinClassifieur(ClassifierMixin, BaseEstimator):
    ordre = Ordre 
    #dropout =0 enrolled =1 graduate =2 
    def fit(self, X, y):
        self.classes_ = np.array(self.ordre)
        y_num = np.array([self.ordre.index(c) for c in y])  
        self.reg_ = LinearRegression().fit(X, y_num)
        return self

    def predict(self, X):
        y_num = np.round(self.reg_.predict(X))        
        y_num = np.clip(y_num, 0, 2).astype(int)    
        return self.classes_[y_num]                  


model_trad = {
    "LogisticRegression":"regression logistique",
    "DecisionTreeClassifier":"Arbre de décision",
    "MLPClassifier":"Reseau de neurone",
    "KNeighborsClassifier":"Les k plus proche voisin",
    "CalibratedClassifierCV": "SVM a noyeau RBF",
    "RandomForestClassifier":"Forêt aléatoire",
    "HistGradientBoostingClassifier": "Gradient boosting",
    "RegLinClassifieur": "Régression linéaire",
}

""" AJOUTER LE PIPLINE DE VOTRE MODLES ICI """
#regression logistique
reg_log = Pipeline([
    ("pretraitement", encodeur_normalise),
    ("modele", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)),
])
#reseau de neurone 
mlp = Pipeline([("pretraitement", encodeur_normalise), 
                ("modele",MLPClassifier(max_iter=1000, random_state=42))])
#les k plus proche voisin
knn = Pipeline([("pretraitement", encodeur_normalise), 
                ("modele", KNeighborsClassifier())])
#svm a noyeau RBF
svm = Pipeline([("pretraitement", encodeur_normalise),
                ("modele", CalibratedClassifierCV(
                    SVC(kernel="rbf", class_weight="balanced", random_state=42),
                    ensemble=False))])
#Arbre de décision
DTreeC = Pipeline([
    ("pretraitement", encodeur),
    ("modele", DecisionTreeClassifier(class_weight="balanced",random_state=42)),
])

#Forêt aléatoire
RForestC = Pipeline([
    ("pretraitement", encodeur),
    ("modele",RandomForestClassifier(class_weight="balanced",random_state=42)),
])

#gradient boosting 
boosting = Pipeline([
    ("pretraitement", encodeur),
    ("modele", HistGradientBoostingClassifier(class_weight="balanced", random_state=42)),
])

#regression lineaire
reg_lin = Pipeline([("pretraitement", encodeur_normalise),
                     ("modele", RegLinClassifieur())])


#reg_log_hp : Pipeline
#mlp_hp : Pipeline
#knn_hp : Pipeline
#svm_hp : Pipeline
#DTreeC_hp : Pipeline
#RForestC_hp : Pipeline
#boosting_hp : Pipeline


Path = os.path.isfile("./best_param_models.csv")
if Path == True :
    #on mets les meilleur hyperparametre trouve par recherche_hp
    bpm = pd.read_csv("./best_param_models.csv")
    for i,j in bpm[["modele","best_params"]].iterrows():
        print(j["modele"],"----",j["best_params"])
        tmp = ast.literal_eval(j["best_params"])
        print(type(tmp),tmp)
        if j["modele"] == "Forêt aléatoire":
            RForestC_hp = clone(RForestC).set_params(**tmp)
        elif j["modele"] == "Gradient boosting":
            boosting_hp = clone(boosting).set_params(**tmp)
        elif j["modele"] == "SVM a noyeau RBF":
            svm_hp      = clone(svm).set_params(**tmp)
        elif j["modele"] == "regression logistique":
            reg_log_hp  = clone(reg_log).set_params(**tmp)
        elif j["modele"] == "Reseau de neurone":
            mlp_hp      = clone(mlp).set_params(**tmp)
        elif j["modele"] == "Arbre de décision":
            DTreeC_hp   = clone(DTreeC).set_params(**tmp)
        elif j["modele"] == "Les k plus proche voisin":
            knn_hp      = clone(knn).set_params(**tmp)
else:
    #Meilleur hp trouvée
    reg_log_hp  = clone(reg_log).set_params(modele__C=0.1)
    mlp_hp      = clone(mlp).set_params(modele__activation="tanh", modele__alpha=1.0,
                                           modele__hidden_layer_sizes=(100,),
                                           modele__learning_rate_init=0.001, modele__max_iter=3000)
    knn_hp      = clone(knn).set_params(modele__n_neighbors=5, modele__weights="distance", modele__p=2)
    svm_hp      = clone(svm).set_params(modele__estimator__C=30, modele__estimator__gamma=0.001)
    DTreeC_hp   = clone(DTreeC).set_params(modele__criterion="entropy", modele__max_depth=7,
                                              modele__min_samples_leaf=25, modele__class_weight=None)
    RForestC_hp = clone(RForestC).set_params(modele__n_estimators=300, modele__max_features="sqrt")
    boosting_hp = clone(boosting).set_params(modele__learning_rate=0.05, modele__max_depth=6,
                                            modele__max_iter=100)


#evaluation par validation croisee ON FAIT CA juste sur le train 
"""Évalue un modele par validation croise  et affiche les score"""
def evaluer(pipeline, nom=None):
    global model_trad
    # on modifie la liste des veriffication a chaque pli par un dictionnaire scorrers pour pouvoir aussi 
    # verrifier le rappel de chaque classe 
    #cest meiux que lancienne version dimpression du nom vu que certin model si on les ajoute on le meme type donc avec la methode davant il auront le meme nom 
    if nom is None :
        nom =  model_trad[type(pipeline.steps[1][1]).__name__]
    score = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scorers)
    print("\n" + "=" * 60)
    print(nom)
    print("F1 macro par pli :", score["test_f1_macro"].round(3))
    print(f"F1 macro moyen : {score['test_f1_macro'].mean():.3f} (± {score['test_f1_macro'].std():.3f})")
    print(f"Exactitude moyenne : {score['test_accuracy'].mean():.3f}")
    # rappel par class moyenne pour les 5 pli
    print(f"Rappel Dropout  : {score['test_rappel_dropout'].mean():.3f}")
    print(f"Rappel Enrolled : {score['test_rappel_enrolled'].mean():.3f}")
    print(f"Rappel Graduate : {score['test_rappel_graduate'].mean():.3f}")
    #temps moyen que ca prend par pli en seconde sur mon pc 
    print(f"Temps entrainement : {score['fit_time'].mean():.3f} s")
    print(f"Temps inference    : {score['score_time'].mean():.3f} s")
    # on range les moyennes dans la liste pour le recap
    resultats.append({
        "modele": nom,
        "f1_macro": score["test_f1_macro"].mean(),
        "f1_ecart_type": score["test_f1_macro"].std(),
        "exactitude": score["test_accuracy"].mean(),
        "rappel_dropout": score["test_rappel_dropout"].mean(),
        "rappel_enrolled": score["test_rappel_enrolled"].mean(),
        "rappel_graduate": score["test_rappel_graduate"].mean(),
        "temps_entrainement_s": score["fit_time"].mean(),
        "temps_inference_s": score["score_time"].mean(),
    })
    return score

#dossier pour mettre toute les image 
os.makedirs("figures", exist_ok=True)
os.makedirs("steps_output", exist_ok=True)
# matrice de confusion par validation croisee chaque etudiant du train est predit
#on utilise le cross_val_predict pour que on puisse entrainer les modles sur le 4 pli et on fait la prediction sur le 5emme pli
# vu que si on test sur tout le d_train bah le modle a deja vu les donnee 
def matrice_confusion(pipeline, nom, fichier):
    y_pred = cross_val_predict(pipeline, X_train, y_train, cv=cv, n_jobs=-1)

    # en nombre d'etudiants la ligne cest la vrai classe la collone est la classe predite
    mat = confusion_matrix(y_train, y_pred, labels=Ordre)
    print("\n" + "=" * 60)
    print("Matrice de confusion :", nom)
    print(pd.DataFrame(mat,
                       index=["vrai " + c for c in Ordre],
                       columns=["predit " + c for c in Ordre]))

    # en proportion de chaque vraie classe la diagonale est le rappelle
    ConfusionMatrixDisplay.from_predictions(y_train, y_pred, labels=Ordre,
                                            normalize="true", values_format=".2f", cmap="Blues")
    plt.title(f"Matrice de confusion : {nom}")
    plt.tight_layout()
    plt.savefig(f"figures/confusion_{fichier}.png", dpi=150)
    plt.close()
    return y_pred


#liste qui stocke le score de Brier de chaque modele
resultats_calib = []

#alr on va voirsi les proba annance par le modlesn sont vraiment les meme
#meme principe que pour la matrice de confusion chaque etudiant est predit par un modele qui ne l'a jamais vu
def calibration(pipeline, nom, ax):
    # probabilites pour chaque classe 
    proba = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)

    #on transforme la vrai classe en 3 collone de 0 et 1 comme ca ca sera plus facile de comparer les proba case par case et c
    # cest dans le meme ordre Dropout ,enrolled , graduate
    y_vrai = pd.get_dummies(y_train)[Ordre].to_numpy(dtype=int)

    # score de Brier ecart moyen au carre entre proba et realite  donc si cest 0 cest pas decart donc cest le meme resultat
    brier = np.mean(np.sum((proba - y_vrai) ** 2, axis=1))       # sur les 3 classes (entre 0 et 2)
    brier_dropout = np.mean((proba[:, 0] - y_vrai[:, 0]) ** 2)   # seulement la classe Dropout
    print(f"{nom} : Brier = {brier:.3f} | Brier Dropout = {brier_dropout:.3f}")
    resultats_calib.append({"modele": nom, "brier": brier, "brier_dropout": brier_dropout})

    # courbe de calibration de la classe Dropout on lajoute sur le graphique 
    CalibrationDisplay.from_predictions(y_vrai[:, 0], proba[:, 0], n_bins=10, name=nom, ax=ax)


"""UTILISER DIRRECTEMENT LA FONCTION AVEC VOS MODELEDS a MOIN QUE VOUS VOULER AJOUTER DAUTRE PRINT MAIS BON"""
if __name__ == "__main__":
    #evaluations des modles 
    #alr on a desactiver levaluation classic une fois que on a choisis les hyperparametre pour evter de les relancer
    """
    evaluer( reg_log)
    evaluer(mlp)
    evaluer(knn)
    evaluer(svm)
    evaluer(DTreeC)
    evaluer(RForestC)
    evaluer(boosting)
    evaluer(reg_lin)
    """
    """
    evaluer(reg_log_hp,  "regression logistique (hp)")
    evaluer(mlp_hp,      "Reseau de neurone (hp)")
    evaluer(knn_hp,      "Les k plus proche voisin (hp)")
    evaluer(svm_hp,      "SVM a noyeau RBF (hp)")
    evaluer(DTreeC_hp,   "Arbre de decision (hp)")
    evaluer(RForestC_hp, "Forêt aleatoire (hp)")
    evaluer(boosting_hp, "Gradient boosting (hp)")
    evaluer(reg_lin, "Régression linéaire")
    #tab recap trie du meilleur f1 au moins bien
    tableau = pd.DataFrame(resultats).sort_values("f1_macro", ascending=False).round(3)
    print("\n" + "=" * 60)
    print(tableau.to_string(index=False))
    #jai modifier ca pour que on mette tuts les csv dans un dossier cest mieux
    tableau.to_csv("steps_output/etape3_hp_comp.csv", index=False)
    # matrices de confusion pour chqque modeles 
    matrice_confusion(RForestC_hp, "Forêt aléatoire (hp)", "foret")
    matrice_confusion(boosting_hp, "Gradient boosting (hp)", "boosting")
    matrice_confusion(svm_hp, "SVM RBF (hp)", "svm")
    matrice_confusion(reg_log_hp, "Régression logistique (hp)", "reg_log")
    matrice_confusion(mlp_hp, "Réseau de neurones (hp)", "mlp")
    matrice_confusion(DTreeC_hp, "Arbre de décision (hp)", "arbre")
    matrice_confusion(knn_hp, "KNN (hp)", "knn")
    matrice_confusion(reg_lin, "Régression linéaire", "reg_lin")
    """

    #calibration de tous les modeles qui donnent des probabilite
    fig, ax = plt.subplots(figsize=(8, 7))
    calibration(RForestC_hp, "Forêt (hp)", ax)
    calibration(boosting_hp, "Boosting (hp)", ax)
    calibration(svm_hp, "SVM (hp)", ax)
    calibration(reg_log_hp, "Logistique (hp)", ax)
    calibration(mlp_hp, "MLP (hp)", ax)
    calibration(DTreeC_hp, "Arbre (hp)", ax)
    calibration(knn_hp, "KNN (hp)", ax)
    ax.set_title("Courbes de calibration (classe Dropout)")
    plt.tight_layout()
    plt.savefig("figures/calibration_dropout.png", dpi=150)
    plt.close()

    #tableau des scores de berier du mieux calibre au pire
    tab_calib = pd.DataFrame(resultats_calib).sort_values("brier").round(3)
    print("\n" + "=" * 60)
    print(tab_calib.to_string(index=False))
    tab_calib.to_csv("steps_output/etape3_calibration.csv", index=False)