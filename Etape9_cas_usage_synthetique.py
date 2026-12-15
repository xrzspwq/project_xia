#############################################################################################
#              Étape 9 – Cas d’usage synthétique
# Cette étape utilise les données de l'étape 5 et 6 et génère un page html avec les résultats
#############################################################################################



from pathlib import Path  # Gère les chemins des fichiers.
import pandas as pd  # Lit les classeurs Excel.
import html  # Protège le texte inséré dans le rapport HTML.

BASE = Path(__file__).resolve().parent  # Dossier où se trouve ce script.
F5 = next(BASE.rglob("Selection_15_instances_Etape5.xlsx"))  # Classeur des 15 instances.
F6 = next(BASE.rglob("Explications_XAI_Etape6_serialise.xlsx"))  # Prédictions et explications XAI.
ID = 628  # Instance choisie.
TRAD = {  # Traduction française des variables et des classes.
    "Tuition fees up to date": "Frais de scolarité à jour",
    "Curricular units 2nd sem (approved)": "Unités validées au 2e semestre",
    "Curricular units 1st sem (approved)": "Unités validées au 1er semestre",
    "Curricular units 2nd sem (grade)": "Moyenne au 2e semestre",
    "Curricular units 1st sem (grade)": "Moyenne au 1er semestre",
    "Curricular units 2nd sem (evaluations)": "Évaluations au 2e semestre",
    "Curricular units 1st sem (evaluations)": "Évaluations au 1er semestre",
    "Curricular units 2nd sem (enrolled)": "Unités inscrites au 2e semestre",
    "Curricular units 1st sem (enrolled)": "Unités inscrites au 1er semestre",
    "Application mode": "Mode de candidature", "Application order": "Ordre de candidature",
    "Scholarship holder": "Bénéficiaire d'une bourse", "Age at enrollment": "Âge à l'inscription",
    "Course": "Formation", "Gender": "Genre", "Debtor": "En situation de dette",
    "Admission grade": "Note d'admission", "Previous qualification": "Diplôme antérieur",
    "Previous qualification (grade)": "Note du diplôme antérieur",
    "Daytime/evening attendance": "Cours en journée ou en soirée",
    "Marital status": "Situation matrimoniale", "Displaced": "Étudiant éloigné de son domicile",
    "Educational special needs": "Besoins éducatifs particuliers",
    "Unemployment rate": "Taux de chômage", "Inflation rate": "Taux d'inflation",
    "GDP": "Produit intérieur brut (PIB)",
    "Dropout": "Décrochage", "Enrolled": "Inscrit", "Graduate": "Diplômé",
}
def fr(x): return TRAD.get(str(x), str(x))  # Traduit un libellé connu.

inst = pd.read_excel(F5, sheet_name="15_instances").query("ID_test == @ID").iloc[0]  # Profil de l'instance.
pred = pd.read_excel(F6, sheet_name="Predictions_15").query("ID_test == @ID").iloc[0]  # Prédiction et probabilités.
shap = pd.read_excel(F6, sheet_name="SHAP_top7").query("ID_test == @ID").head(7)  # Sept facteurs SHAP principaux.
anchor = pd.read_excel(F6, sheet_name="Anchors").query("ID_test == @ID").iloc[0]  # Règle locale Anchors.
dice = pd.read_excel(F6, sheet_name="Contrefactuels_DiCE").query("ID_test == @ID").iloc[0]  # Résultat DiCE.

def txt(x): return html.escape(str(x))  # Convertit une valeur en texte HTML sûr.
def pct(x): return f"{float(x):.1%}"  # Affiche une probabilité en pourcentage.

nom = "Inès (personnage fictif)"  # Prénom
age = int(inst["Age at enrollment"])  # Âge
classe = pred["Classe prédite"]  # Classe prédite.
risque = pct(pred["P(Dropout)"])  # Probabilité de décrochage.
facteurs = ", ".join(fr(x) for x in shap["Variable"].astype(str).head(3))  # Trois variables SHAP.
lignes = "".join(f"<tr><td>{txt(fr(r.Variable))}</td><td>{txt(r['Valeur observée'])}</td><td>{r['Contribution SHAP']:.4f}</td><td>{txt(r.Sens)}</td></tr>" for _, r in shap.iterrows())  # Tableau SHAP.
regle_brute = str(anchor["Règle Anchor"])  # Récupère la règle Anchors.
for anglais, francais in sorted(TRAD.items(), key=lambda x: len(x[0]), reverse=True): regle_brute = regle_brute.replace(anglais, francais)  # Traduit les variables dans la règle.
regle = txt(regle_brute)  # Prépare la règle traduite pour le HTML.
dice_texte = txt(dice["Contrefactuel obtenu"]) if pd.notna(dice["Contrefactuel obtenu"]) else "Aucun contrefactuel."  # Résultat DiCE réel.

questions = {  # Questions et réponses.
"Étudiante": [  
("Pourquoi Est-ce que j'ai été choisi ?", f"Le modèle concerne surtout {facteurs}. Il donne un estimation sur le décrochage à {risque}. Cela permet de voir  des liens dans les données."),
("Quel changement dois-je faire ?", f"Les facteurs concernés sont {facteurs}. Ils ne permettent pas de confirmer qu'une action  changera son résultat. Parles avec un référent sur ta situation."),
("Vais-je rater mes examens ?", f"Non, le modèle ne permet pas de prédire ton avenir. {risque} est une estimation. Si tu discutes avec l'établissement cela permettra de voir ta situation.")],
"Parents": [  # Questions de la famille.
("Comment a-t-elle obtenu ce résultat ?", f"Le modèle la classe  « {classe} » et estime le risque de décrochage à {risque}. Il faut examiner le signal."),
("Comment l'aider ?", "Écoutez Inès , demandez-lui de quoi elle a besoin et proposez une discussion avec un référent  ou le service social."),
("À qui doit-on parler ?", "L'enseignant  ou le service de scolarité peut préparer un première conversation et montrer les services adaptés.")],
"Enseignant": [  # Questions de l'enseignant.
("Quels éléments doivent être vérifier ?", f"Examiner les données associées à {facteurs}, vérifier si ils sont exact et leur contexte avec l'étudiante."),
("Quelles actions sont à prévoir ?", "Proposer un entretien, voir quelles sont les unités validées et les obstacles rencontrés, puis se mettre d'accords avec l'étudiante d'un accompagnement."),
("Que dois-je prendre comme précaution ?", "Présenter une probabilité ; Dites que SHAP ne montre pas de causalité ; préserver la confidentialité.")]}  # Fin des questions.

sections = ""  # Contiendra les trois parcours.
for destinataire, qa in questions.items():  # Parcourt l'étudiante, les parents et l'enseignant.
    sections += f"<h2>{txt(destinataire)}</h2>"  # Ajoute le titre du destinataire.
    for q, a in qa: sections += f"<h3>{txt(q)}</h3><p>{txt(a)}</p>"  # Ajoute chaque question et sa réponse.

rapport = f"""<!doctype html><html lang="fr"><meta charset="utf-8"><title>Étape 9</title>
<style>body{{font:16px Arial;max-width:900px;margin:35px auto;line-height:1.5}}h1,h2{{color:#21476b}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbb;padding:7px;text-align:left}}th{{background:#eee}}</style>
<h1>Étape 9 — Cas d'usage synthétique</h1>
<p><b>{nom}, {age} ans</b> : personnage fictif construit à partir de l'instance {ID}.</p>
<h2>I. Prédiction</h2><p>Classe prédite : <b>{txt(fr(classe))}</b> — Probabilité de décrochage : <b>{risque}</b>.</p>
<p>Classe réelle du jeu de test : {txt(fr(pred['Classe réelle']))}. Cette information sert à l'évaluation rétrospective, pas à l'accompagnement en temps réel.</p>
<h2>II. Analyse SHAP</h2><table><tr><th>Facteur explicatif</th><th>Valeur observée</th><th>Contribution SHAP</th><th>Influence</th></tr>{lignes}</table>
<h2>III. Analyse Anchors</h2><p>{regle}</p><p>Précision : {pct(anchor['Précision'])} ; couverture : {pct(anchor['Couverture'])}.</p>
<h2>IV. Contrefactuel DiCE</h2><p>{dice_texte}</p><p>Un contrefactuel est une simulation du modèle, pas une promesse de résultat réel.</p>
{sections}
<h2>Ce qui change selon le destinataire</h2><p>Le vocabulaire, le ton et les recommandations : soutien sans jugement pour l'étudiante et sa famille ; vérifications et accompagnement pédagogique pour l'enseignant.</p>
<h2>Ce qui doit rester identique</h2><p>Les données, la prédiction, les probabilités et le sens des explications. Une contribution n'est pas une cause ; une probabilité n'est pas une certitude. La décision reste humaine.</p>
<p><i>Sources : classeurs des étapes 5 et 6. Personnage fictif ; données scolaires issues de l'instance sélectionnée.</i></p></html>"""  # Assemble le rapport HTML complet.

sortie = BASE / "Etape9_cas_usage_synthetique.html"  # Nom et emplacement du rapport.
sortie.write_text(rapport, encoding="utf-8")  # Enregistre le rapport en UTF-8.
print(f"Rapport créé : {sortie}")  # Affiche le chemin du rapport créé.
