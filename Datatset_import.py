from ucimlrepo import fetch_ucirepo 
import pandas as pd 
import numpy as np 

# fetch dataset 
predict_students_dropout_and_academic_success = fetch_ucirepo(id=697) 
  
# data (as pandas dataframes) 
df : pd.DataFrame =  predict_students_dropout_and_academic_success.data.original

# metadata 
#print(predict_students_dropout_and_academic_success.metadata) 
  
# variable information 
#print(predict_students_dropout_and_academic_success.variables) 

"""
######################################################
# STEP-1: Comprendre les données / Understand the data
"""
print(f'{" ":3}Name{" ":46}Type{" ":14}Min{" ":10}Max{" ":10}Name_Tanslate')
dash = '-' * 150
print(dash)
trad =["Situation matrimoniale", "Mode d'inscription", "Ordre d'inscription", "Filière",
       "Fréquentation en journée/en soirée", "Diplôme antérieur",
       "Diplôme antérieur (niveau)", "Nationalité",
       "Diplôme de la mère", "Diplôme du père",
       "Profession de la mère", "Profession du père", "Note d'admission",
       "Personne déplacée", "Besoins éducatifs particuliers", "Débiteur",
       "Frais de scolarité à jour", "Sexe", "Boursier",
       "Âge à l'inscription", "Étudiant international",
       "Unités d'enseignement 1er semestre (valorisées)",
       "Unités d'enseignement 1er semestre (inscrites)",
       "Unités d'enseignement du 1er semestre (évaluations)",
       "Unités d'enseignement du 1er semestre (validées)",
       "Unités d'enseignement du 1er semestre (note)",
       "Unités d'enseignement du 1er semestre (sans évaluations)",
       "Unités d'enseignement du 2e semestre (valorisées)",
       "Unités d'enseignement du 2e semestre (inscriptions)",
       "Unités d'enseignement du 2e semestre (évaluations)",
       "Unités d'enseignement du 2e semestre (approuvées)",
       "Unités d'enseignement du 2e semestre (notes)",
       "Unités d'enseignement du 2e semestre (sans évaluations)", "Taux de chômage",
       "Taux d'inflation", "PIB", "Objectif"]
j=0
for i in df.columns :
    print(f'{" ":3}{i:50}{(df[i].dtype)}{" ":10}{df[i].min():5}{" ":8}{df[i].max():5}{" ":^10}{trad[j]}')
    j = j+1

print("\n\n\n")

"""
RESULT :
   Name                                              Type              Min          Max          Name_Tanslate
------------------------------------------------------------------------------------------------------------------------------------------------------
   Marital Status                                    int64              1            6          Situation matrimoniale
   Application mode                                  int64              1           57          Mode d'inscription
   Application order                                 int64              0            9          Ordre d'inscription
   Course                                            int64             33         9991          Filière
   Daytime/evening attendance                        int64              0            1          Fréquentation en journée/en soirée
   Previous qualification                            int64              1           43          Diplôme antérieur
   Previous qualification (grade)                    float64           95.0        190.0          Diplôme antérieur (niveau)
   Nacionality                                       int64              1          109          Nationalité
   Mother's qualification                            int64              1           44          Diplôme de la mère
   Father's qualification                            int64              1           44          Diplôme du père
   Mother's occupation                               int64              0          194          Profession de la mère
   Father's occupation                               int64              0          195          Profession du père
   Admission grade                                   float64           95.0        190.0          Note d'admission
   Displaced                                         int64              0            1          Personne déplacée
   Educational special needs                         int64              0            1          Besoins éducatifs particuliers
   Debtor                                            int64              0            1          Débiteur
   Tuition fees up to date                           int64              0            1          Frais de scolarité à jour
   Gender                                            int64              0            1          Sexe
   Scholarship holder                                int64              0            1          Boursier
   Age at enrollment                                 int64             17           70          Âge à l'inscription
   International                                     int64              0            1          Étudiant international
   Curricular units 1st sem (credited)               int64              0           20          Unités d'enseignement 1er semestre (valorisées)
   Curricular units 1st sem (enrolled)               int64              0           26          Unités d'enseignement 1er semestre (inscrites)
   Curricular units 1st sem (evaluations)            int64              0           45          Unités d'enseignement du 1er semestre (évaluations)
   Curricular units 1st sem (approved)               int64              0           26          Unités d'enseignement du 1er semestre (validées)
   Curricular units 1st sem (grade)                  float64            0.0        18.875          Unités d'enseignement du 1er semestre (note)
   Curricular units 1st sem (without evaluations)    int64              0           12          Unités d'enseignement du 1er semestre (sans évaluations)
   Curricular units 2nd sem (credited)               int64              0           19          Unités d'enseignement du 2e semestre (valorisées)
   Curricular units 2nd sem (enrolled)               int64              0           23          Unités d'enseignement du 2e semestre (inscriptions)
   Curricular units 2nd sem (evaluations)            int64              0           33          Unités d'enseignement du 2e semestre (évaluations)
   Curricular units 2nd sem (approved)               int64              0           20          Unités d'enseignement du 2e semestre (approuvées)
   Curricular units 2nd sem (grade)                  float64            0.0        18.57142857          Unités d'enseignement du 2e semestre (notes)
   Curricular units 2nd sem (without evaluations)    int64              0           12          Unités d'enseignement du 2e semestre (sans évaluations)
   Unemployment rate                                 float64            7.6         16.2          Taux de chômage
   Inflation rate                                    float64           -0.8          3.7          Taux d'inflation
   GDP                                               float64          -4.06         3.51          PIB
   Target                                            str          Dropout        Graduate          Objectif
"""

"""
######################################################
# STEP-2.1: Analyse exploratoire
"""

print(df["Target"].value_counts(),"\n")

for i in df.columns:
    print(i,"\n",df[i].describe(),"\n")

