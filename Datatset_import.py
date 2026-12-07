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
#print(f'{" ":3}Name{","}Type{", "}Min{", "}Max{","}Name_Tanslate')
dash = '-' * 150
print(dash)

datamean = {
    "Marital Status": ["1-célibataire 2-marié(e) 3-veuf/veuve 4-divorcé(e) 5-union de fait 6-séparé(e) légalement", "int64", "1", "6", "Situation matrimoniale"],
    "Application mode": ["1-1ère phase - contingent général 2-Ordonnance n° 612/93 5-1ère phase - contingent spécial (île des Açores) 7-Titulaires d'autres formations supérieures 10-Ordonnance n° 854-B/99 15-Étudiant international (licence) 16-1ère phase - contingent spécial (île de Madère) 17-2ème phase - contingent général 18-3ème phase - contingent général 26-Ordonnance n° 533-A/99, point b2) (Plan différent) 27-Ordonnance n° 533-A/99, point b3 (Autre établissement) 39-Plus de 23 ans 42-Transfert 43-Changement de filière 44-Titulaires d'un diplôme de spécialisation technologique 51-Changement d'établissement/de filière 53-Titulaires d'un diplôme de cycle court 57-Changement d'établissement/de filière (International)", "int64", "1", "57", "Mode d'inscription"],
    "Application order": ["Ordre de candidature (entre 0-premier choix ; et 9 dernier choix)", "int64", "0", "9", "Ordre d'inscription"],
    "Course": ["33-Technologies de production de biocarburants 171-Animation et design multimédia 8014-Service social (soirée) 9003-Agronomie 9070-Design de communication 9085-Soins vétérinaires 9119-Ingénierie informatique 9130-Équiculture 9147-Gestion 9238-Service social 9254-Tourisme 9500-Soins infirmiers 9556-Hygiène bucco-dentaire 9670-Publicité et gestion marketing 9773-Journalisme et communication 9853-Éducation de base 9991-Gestion (soirée)", "int64", "33", "9991", "Filière"],
    "Daytime/evening attendance": ["1-journée 0-soirée", "int64", "0", "1", "Fréquentation en journée/en soirée"],
    "Previous qualification": ["1-Enseignement secondaire 2-Enseignement supérieur - licence 3-Enseignement supérieur - degree 4-Enseignement supérieur - master 5-Enseignement supérieur - doctorat 6-Fréquentation de l'enseignement supérieur 9-12e année de scolarité - non terminée 10-11e année de scolarité - non terminée 12-Autre - 11e année de scolarité 14-10e année de scolarité 15-10e année de scolarité - non terminée 19-Enseignement de base 3e cycle (9e/10e/11e année) ou équiv. 38-Enseignement de base 2e cycle (6e/7e/8e année) ou équiv. 39-Cours de spécialisation technologique 40-Enseignement supérieur - degree (1er cycle) 42-Cours technique supérieur professionnel 43-Enseignement supérieur - master (2e cycle)", "int64", "1", "43", "Diplôme antérieur"],
    "Previous qualification (grade)": ["Note du diplôme antérieur (entre 0 et 200)", "float64", "95.0", "190.0", "Diplôme antérieur (niveau)"],
    "Nacionality": ["1-Portugaise ; 2-Allemande ; 6-Espagnole ; 11-Italienne ; 13-Néerlandaise ; 14-Anglaise ; 17-Lituanienne ; 21-Angolaise ; 22-Cap-verdienne ; 24-Guinéenne ; 25-Mozambicaine ; 26-Santoméenne ; 32-Turque ; 41-Brésilienne ; 62-Roumaine ; 100-Moldave (République de) ; 101-Mexicaine ; 103-Ukrainienne ; 105-Russe ; 108-Cubaine ; 109-Colombienne", "int64", "1", "109", "Nationalité"],
    "Mother's qualification": ["1-Enseignement secondaire - 12e année de scolarité ou équiv. 2-Enseignement supérieur - licence 3-Enseignement supérieur - degree 4-Enseignement supérieur - master 5-Enseignement supérieur - doctorat 6-Fréquentation de l'enseignement supérieur 9-12e année de scolarité - non terminée 10-11e année de scolarité - non terminée 11-7e année (ancien système) 12-Autre - 11e année de scolarité 14-10e année de scolarité 18-Cours général de commerce 19-Enseignement de base 3e cycle (9e/10e/11e année) ou équiv. 22-Cours technico-professionnel 26-7e année de scolarité 27-2e cycle du cours général secondaire 29-9e année de scolarité - non terminée 30-8e année de scolarité 34-Inconnu 35-Ne sait ni lire ni écrire 36-Sait lire sans avoir fait la 4e année de scolarité 37-Enseignement de base 1er cycle (4e/5e année) ou équiv. 38-Enseignement de base 2e cycle (6e/7e/8e année) ou équiv. 39-Cours de spécialisation technologique 40-Enseignement supérieur - degree (1er cycle) 41-Cours d'études supérieures spécialisées 42-Cours technique supérieur professionnel 43-Enseignement supérieur - master (2e cycle) 44-Enseignement supérieur - doctorat (3e cycle)", "int64", "1", "44", "Diplôme de la mère"],
    "Father's qualification": ["1-Enseignement secondaire - 12e année de scolarité ou équiv. 2-Enseignement supérieur - licence 3-Enseignement supérieur - degree 4-Enseignement supérieur - master 5-Enseignement supérieur - doctorat 6-Fréquentation de l'enseignement supérieur 9-12e année de scolarité - non terminée 10-11e année de scolarité - non terminée 11-7e année (ancien système) 12-Autre - 11e année de scolarité 13-2e année du cours secondaire complémentaire 14-10e année de scolarité 18-Cours général de commerce 19-Enseignement de base 3e cycle (9e/10e/11e année) ou équiv. 20-Cours secondaire complémentaire 22-Cours technico-professionnel 25-Cours secondaire complémentaire - non terminé 26-7e année de scolarité 27-2e cycle du cours général secondaire 29-9e année de scolarité - non terminée 30-8e année de scolarité 31-Cours général d'administration et de commerce 33-Comptabilité et administration complémentaires 34-Inconnu 35-Ne sait ni lire ni écrire 36-Sait lire sans avoir fait la 4e année de scolarité 37-Enseignement de base 1er cycle (4e/5e année) ou équiv. 38-Enseignement de base 2e cycle (6e/7e/8e année) ou équiv. 39-Cours de spécialisation technologique 40-Enseignement supérieur - degree (1er cycle) 41-Cours d'études supérieures spécialisées 42-Cours technique supérieur professionnel 43-Enseignement supérieur - master (2e cycle) 44-Enseignement supérieur - doctorat (3e cycle)", "int64", "1", "44", "Diplôme du père"],
    "Mother's occupation": ["0-Étudiante 1-Représentantes du pouvoir législatif et d'organes exécutifs, directrices et cadres dirigeants 2-Spécialistes des activités intellectuelles et scientifiques 3-Techniciennes et professions de niveau intermédiaire 4-Personnel administratif 5-Personnel des services directs aux particuliers, de la sécurité et vendeuses 6-Agricultrices et travailleuses qualifiées de l'agriculture, de la pêche et de la forêt 7-Travailleuses qualifiées de l'industrie, de la construction et artisanes 8-Opératrices d'installations et de machines et ouvrières de l'assemblage 9-Travailleuses non qualifiées 10-Professions des forces armées 90-Autre situation 99-(vide) 122-Professionnelles de la santé 123-enseignantes 125-Spécialistes des technologies de l'information et de la communication (TIC) 131-Techniciennes de niveau intermédiaire en sciences et ingénierie 132-Techniciennes et professionnelles de santé de niveau intermédiaire 134-Techniciennes de niveau intermédiaire des services juridiques, sociaux, sportifs, culturels et assimilés 141-Employées de bureau, secrétaires et opératrices de traitement de données 143-Opératrices de services de données, comptables, statistiques, financiers et d'enregistrement 144-Autre personnel de soutien administratif 151-travailleuses des services à la personne 152-vendeuses 153-Travailleuses des soins personnels et assimilés 171-Ouvrières qualifiées du bâtiment et assimilées, sauf électriciennes 173-Ouvrières qualifiées de l'imprimerie, de la fabrication d'instruments de précision, bijoutières, artisanes et assimilées 175-Travailleuses de la transformation alimentaire, du travail du bois, de l'habillement et d'autres industries et métiers 191-agentes de nettoyage 192-Travailleuses non qualifiées de l'agriculture, de l'élevage, de la pêche et de la forêt 193-Travailleuses non qualifiées de l'industrie extractive, de la construction, de la fabrication et des transports 194-Aides à la préparation des repas", "int64", "0", "194", "Profession de la mère"],
    "Father's occupation": ["0-Étudiant 1-Représentants du pouvoir législatif et d'organes exécutifs, directeurs et cadres dirigeants 2-Spécialistes des activités intellectuelles et scientifiques 3-Techniciens et professions de niveau intermédiaire 4-Personnel administratif 5-Personnel des services directs aux particuliers, de la sécurité et vendeurs 6-Agriculteurs et travailleurs qualifiés de l'agriculture, de la pêche et de la forêt 7-Travailleurs qualifiés de l'industrie, de la construction et artisans 8-Opérateurs d'installations et de machines et ouvriers de l'assemblage 9-Travailleurs non qualifiés 10-Professions des forces armées 90-Autre situation 99-(vide) 101-Officiers des forces armées 102-Sergents des forces armées 103-Autre personnel des forces armées 112-Directeurs des services administratifs et commerciaux 114-Directeurs de l'hôtellerie, de la restauration, du commerce et d'autres services 121-Spécialistes des sciences physiques, des mathématiques, de l'ingénierie et techniques connexes 122-Professionnels de la santé 123-enseignants 124-Spécialistes de la finance, de la comptabilité, de l'organisation administrative, des relations publiques et commerciales 131-Techniciens de niveau intermédiaire en sciences et ingénierie 132-Techniciens et professionnels de santé de niveau intermédiaire 134-Techniciens de niveau intermédiaire des services juridiques, sociaux, sportifs, culturels et assimilés 135-Techniciens des technologies de l'information et de la communication 141-Employés de bureau, secrétaires et opérateurs de traitement de données 143-Opérateurs de services de données, comptables, statistiques, financiers et d'enregistrement 144-Autre personnel de soutien administratif 151-travailleurs des services à la personne 152-vendeurs 153-Travailleurs des soins personnels et assimilés 154-Personnel des services de protection et de sécurité 161-Agriculteurs orientés vers le marché et travailleurs qualifiés de l'agriculture et de l'élevage 163-Agriculteurs, éleveurs, pêcheurs, chasseurs et cueilleurs, de subsistance 171-Ouvriers qualifiés du bâtiment et assimilés, sauf électriciens 172-Ouvriers qualifiés de la métallurgie, de la métallerie et assimilés 174-Ouvriers qualifiés de l'électricité et de l'électronique 175-Travailleurs de la transformation alimentaire, du travail du bois, de l'habillement et d'autres industries et métiers 181-Opérateurs d'installations fixes et de machines 182-ouvriers de l'assemblage 183-Conducteurs de véhicules et opérateurs d'équipements mobiles 192-Travailleurs non qualifiés de l'agriculture, de l'élevage, de la pêche et de la forêt 193-Travailleurs non qualifiés de l'industrie extractive, de la construction, de la fabrication et des transports 194-Aides à la préparation des repas 195-Vendeurs ambulants (hors alimentation) et prestataires de services ambulants", "int64", "0", "195", "Profession du père"],
    "Admission grade": ["Note d'admission (entre 0 et 200)", "float64", "95.0", "190.0", "Note d'admission"],
    "Displaced": ["1-oui 0-non", "int64", "0", "1", "Personne déplacée"],
    "Educational special needs": ["1-oui 0-non", "int64", "0", "1", "Besoins éducatifs particuliers"],
    "Debtor": ["1-oui 0-non", "int64", "0", "1", "Débiteur"],
    "Tuition fees up to date": ["1-oui 0-non", "int64", "0", "1", "Frais de scolarité à jour"],
    "Gender": ["1-homme 0-femme", "int64", "0", "1", "Sexe"],
    "Scholarship holder": ["1-oui 0-non", "int64", "0", "1", "Boursier"],
    "Age at enrollment": ["Âge de l'étudiant à l'inscription", "int64", "17", "70", "Âge à l'inscription"],
    "International": ["1-oui 0-non", "int64", "0", "1", "Étudiant international"],
    "Curricular units 1st sem (credited)": ["Nombre d'unités d'enseignement validées par équivalence au 1er semestre", "int64", "0", "20", "Unités d'enseignement 1er semestre (valorisées)"],
    "Curricular units 1st sem (enrolled)": ["Nombre d'unités d'enseignement inscrites au 1er semestre", "int64", "0", "26", "Unités d'enseignement 1er semestre (inscrites)"],
    "Curricular units 1st sem (evaluations)": ["Nombre d'évaluations des unités d'enseignement au 1er semestre", "int64", "0", "45", "Unités d'enseignement du 1er semestre (évaluations)"],
    "Curricular units 1st sem (approved)": ["Nombre d'unités d'enseignement validées au 1er semestre", "int64", "0", "26", "Unités d'enseignement du 1er semestre (validées)"],
    "Curricular units 1st sem (grade)": ["Moyenne des notes au 1er semestre (entre 0 et 20)", "float64", "0.0", "18.875", "Unités d'enseignement du 1er semestre (note)"],
    "Curricular units 1st sem (without evaluations)": ["Nombre d'unités d'enseignement sans évaluation au 1er semestre", "int64", "0", "12", "Unités d'enseignement du 1er semestre (sans évaluations)"],
    "Curricular units 2nd sem (credited)": ["Nombre d'unités d'enseignement validées par équivalence au 2e semestre", "int64", "0", "19", "Unités d'enseignement du 2e semestre (valorisées)"],
    "Curricular units 2nd sem (enrolled)": ["Nombre d'unités d'enseignement inscrites au 2e semestre", "int64", "0", "23", "Unités d'enseignement du 2e semestre (inscriptions)"],
    "Curricular units 2nd sem (evaluations)": ["Nombre d'évaluations des unités d'enseignement au 2e semestre", "int64", "0", "33", "Unités d'enseignement du 2e semestre (évaluations)"],
    "Curricular units 2nd sem (approved)": ["Nombre d'unités d'enseignement validées au 2e semestre", "int64", "0", "20", "Unités d'enseignement du 2e semestre (approuvées)"],
    "Curricular units 2nd sem (grade)": ["Moyenne des notes au 2e semestre (entre 0 et 20)", "float64", "0.0", "18.57142857", "Unités d'enseignement du 2e semestre (notes)"],
    "Curricular units 2nd sem (without evaluations)": ["Nombre d'unités d'enseignement sans évaluation au 2e semestre", "int64", "0", "12", "Unités d'enseignement du 2e semestre (sans évaluations)"],
    "Unemployment rate": ["Taux de chômage (%)", "float64", "7.6", "16.2", "Taux de chômage"],
    "Inflation rate": ["Taux d'inflation (%)", "float64", "-0.8", "3.7", "Taux d'inflation"],
    "GDP": ["PIB", "float64", "-4.06", "3.51", "PIB"],
    "Target": ["Objectif. Le problème est formulé comme une tâche de classification à trois catégories (abandon, inscrit, diplômé) à la fin de la durée normale de la formation", "str", "Dropout", "Graduate", "Objectif"],
}


#j=0
#for i in df.columns :
#    print(f'{" ":3}{i}{", "}{(datamean[i][0])}{",":10}{datamean[i][1]:5}{" ":8}{datamean[i][2]:5}{" ":^10}{datamean[i][3]}')
#    j = j+1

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

