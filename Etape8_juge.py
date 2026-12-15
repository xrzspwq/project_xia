#####################################################################################################################
# Etape 8 - Evaluation des explications par un LLM-juge Groq.
# Attend 3 fichiers en entrées: 
# 	Etape8_5_Notes_pre_remplies.xlsx: Contient les explications sélectionnées et les colonnes destinées aux notes
# 	Generations_Etape7.xlsx: Contient les explications générées à l'étape 7
# 	.env: Contient la clé API Groq et le modèle juge
#####################################################################################################################
import os, json, re
from pathlib import Path
import pandas as pd
import requests
from dotenv import load_dotenv
from openpyxl import load_workbook

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / '.env')
API = os.getenv('GROQ_API_KEY')
MODEL = os.getenv('GROQ_JUDGE_MODEL', 'openai/gpt-oss-120b')
NOTES = BASE / 'Etape8_5_Notes_pre_remplies.xlsx'
GEN = BASE / 'Generations_Etape7.xlsx'
OUT = BASE / 'Etape8_5_Notes_avec_Juge.xlsx'
LOG = BASE / 'Resultats_Etape8' / 'journal_jugement_groq.jsonl'
LIMITE = 1  # 0 = tout traiter
CRITERES = ['fidelite_factuelle', 'fidelite_xai', 'completude', 'lisibilite', 'adaptation_destinataire', 'prudence']
THEORIE = 'Une prediction est probabiliste. SHAP ne prouve pas la causalite. DiCE est un scenario hypothetique. Ne pas recommander de changer des variables immuables ou des notes artificiellement.'

if not API: raise SystemExit('GROQ_API_KEY absente de .env')  # Arret si la cle manque.
for f in (NOTES, GEN):                   # Controle les deux fichiers.
    if not f.exists(): raise SystemExit(f'Fichier manquant : {f.name}')  # Arret si absent.
textes = pd.read_excel(NOTES, sheet_name='Textes_a_evaluer').fillna('')  # Lit les textes.
gens = pd.read_excel(GEN).fillna('')     # Lit les generations.
wb = load_workbook(OUT if OUT.exists() else NOTES)  # Reprend la sortie si elle existe.
ws = wb['Notes_a_remplir']              # Feuille a completer.
LOG.parent.mkdir(exist_ok=True)         # Cree le dossier du journal.

# Apparier sur le texte et les metadonnees.
def cle(texte, generateur, methode, niveau, profil):  # Fabrique une cle de correspondance.
    return tuple(str(x).strip().casefold() for x in (texte, generateur, methode, niveau, profil))  # Uniformise les valeurs.

sources = {}                            # Dictionnaire des generations.
for _, g in gens.iterrows():            # Parcourt chaque generation.
    if str(g['reponse']).strip() and not str(g.get('erreur', '')).strip():  # Garde les reponses valides.
        k = cle(g['reponse'], g['generateur'], g['methode_xai'], g['niveau_prompt'], g['profil'])  # Cle de la ligne.
        sources.setdefault(k, []).append(g)  # Regroupe les sources correspondantes.
textes = {str(t['ID_explication']).strip(): t for _, t in textes.iterrows()}  # Indexe par identifiant.
faits = {}                              # Evaluations deja terminees.
if LOG.exists():                        # Verifie le journal precedent.
    for ligne in LOG.read_text(encoding='utf-8').splitlines():  # Lit ses lignes.
        try:                             # Tente de decoder le JSON.
            r = json.loads(ligne)       # Transforme en dictionnaire.
            if r.get('scores'): faits[str(r['ID_explication'])] = r  # Garde les resultats notes.
        except (ValueError, KeyError): pass  # Ignore les lignes invalides.

SYSTEM = '''Juge independant : evalue strictement selon les references, sans connaitre le niveau ni le generateur.
Note de 1 a 5, avec justification, ces six criteres : fidelite_factuelle (faits et inventions),
fidelite_xai (variables, sens, regle ou contrefactuel), completude (elements essentiels),
lisibilite (clarte), adaptation_destinataire (profil), prudence (limites, causalite et actions realistes).
Si profil Aucun, adaptation_destinataire = null. Classe chaque affirmation factuelle atomique
correct, incorrect ou non_verifiable. Les conseils generaux ne sont pas des faits.
Reponds uniquement en JSON :
{"scores":{"fidelite_factuelle":1,"fidelite_xai":1,"completude":1,"lisibilite":1,"adaptation_destinataire":1,"prudence":1},
"justifications":{"fidelite_factuelle":"...","fidelite_xai":"...","completude":"...","lisibilite":"...","adaptation_destinataire":"...","prudence":"..."},
"affirmations":[{"affirmation":"...","verdict":"correct"}],"commentaire_global":"..."}'''  # Format exige du juge.

appels = 0                              # Compteur des nouvelles requetes.
with LOG.open('a', encoding='utf-8') as journal:  # Ouvre le journal sans l'effacer.
    for ligne_excel in range(2, ws.max_row + 1):  # Parcourt les lignes hors en-tete.
        ident = str(ws.cell(ligne_excel, 1).value or '').strip()  # Identifiant de l'explication.
        if ident not in textes: continue  # Ignore les identifiants absents.
        t = textes[ident]                 # Recupere le texte selectionne.
        profil = str(t['Profil']).strip()  # Profil du destinataire.
        if ident in faits:                # Evaluation deja enregistree ?
            resultat = faits[ident]       # Reutilise les notes existantes.
        else:                             # Sinon, nouvelle evaluation.
            if LIMITE and appels >= LIMITE: break  # Respecte la limite d'appels.
            k = cle(t['Texte_genere'], t['Generateur'], t['Methode_XAI'], t['Niveau'], profil)  # Cle de recherche.
            candidats = sources.get(k, [])  # Cherche la generation d'origine.
            if len(candidats) != 1:       # Exige une correspondance unique.
                print(f'[IGNORE] {ident}: {len(candidats)} source(s) correspondante(s)')  # Diagnostic.
                continue                  # Passe a la suivante.
            prompt = str(candidats[0]['prompt_utilisateur'])  # Prompt de l'etape 7.
            instance = re.search(r'<instance\b[^>]*>.*?</instance>', prompt, re.S | re.I)  # Donnees et prediction.
            xai = re.search(r'<explication_xai\b[^>]*>.*?</explication_xai>', prompt, re.S | re.I)  # Sortie XAI.
            if not instance or not xai:   # Controle les references.
                print(f'[IGNORE] {ident}: references absentes')  # Signale l'absence.
                continue                  # Ignore la ligne.
            donnees = {'instance': instance.group(), 'xai': xai.group(), 'theorie': THEORIE,
                       'profil': profil, 'explication': str(t['Texte_genere'])}  # Informations envoyees au juge.
            appels += 1                   # Compte la tentative.
            try:                          # Gere les erreurs API et JSON.
                rep = requests.post('https://api.groq.com/openai/v1/chat/completions',  # Endpoint Groq.
                    headers={'Authorization': f'Bearer {API}'}, timeout=120,  # Authentification et delai.
                    json={'model': MODEL, 'temperature': 0, 'max_tokens': 3000,  # Reglages du modele.
                          'response_format': {'type': 'json_object'},  # Demande du JSON.
                          'messages': [{'role': 'system', 'content': SYSTEM},  # Consignes du juge.
                                       {'role': 'user', 'content': json.dumps(donnees, ensure_ascii=False)}]})  # References.
                if rep.status_code == 429:  # Quota ou limite de debit.
                    print('[QUOTA] Groq : arret')  # Affiche la raison.
                    break                    # Arrete les nouveaux appels.
                rep.raise_for_status()      # Signale les erreurs HTTP.
                r = json.loads(rep.json()['choices'][0]['message']['content'])  # Decode la reponse.
                scores = r['scores']         # Recupere les notes.
                if profil.casefold() == 'aucun': scores['adaptation_destinataire'] = None  # Non applicable.
                if any(type(scores.get(c)) is not int or not 1 <= scores[c] <= 5
                       for c in CRITERES if not (c == 'adaptation_destinataire' and profil.casefold() == 'aucun')):  # Controle 1 a 5.
                    raise ValueError('Notes invalides')  # Rejette les notes incorrectes.
                affirmations = r['affirmations']  # Liste des affirmations.
                if not isinstance(affirmations, list) or not affirmations or any(
                    a.get('verdict') not in ('correct', 'incorrect', 'non_verifiable') for a in affirmations):  # Controle les verdicts.
                    raise ValueError('Affirmations invalides')  # Rejette une liste incorrecte.
                ok = sum(a['verdict'] == 'correct' for a in affirmations)  # Compte les correctes.
                ko = sum(a['verdict'] == 'incorrect' for a in affirmations)  # Compte les incorrectes.
                resultat = {'ID_explication': ident, 'scores': scores,  # Identifiant et notes.
                            'justifications': r.get('justifications', {}), 'affirmations': affirmations,  # Details.
                            'score_coherence': round(ok / (ok + ko), 3) if ok + ko else None,  # Coherence.
                            'commentaire_global': r.get('commentaire_global', '')}  # Bilan.
                journal.write(json.dumps(resultat, ensure_ascii=False) + '\n')  # Ajoute au journal.
                journal.flush()            # Ecrit immediatement sur disque.
                faits[ident] = resultat    # Memorise le succes.
                print('[OK]', ident)       # Affiche la progression.
            except (requests.RequestException, ValueError, KeyError, TypeError) as e:  # Erreurs possibles.
                print('[ERREUR]', ident, e)  # Affiche l'erreur.
                continue                   # Passe a la suivante.

        for col, critere in enumerate(CRITERES, 18):  # Colonnes R a W.
            valeur = resultat['scores'].get(critere)  # Note du critere.
            ws.cell(ligne_excel, col).value = 'N/A' if valeur is None else valeur  # Ecrit la note.
        notes = [v for v in resultat['scores'].values() if type(v) is int]  # Notes numeriques.
        ws.cell(ligne_excel, 26).value = round(sum(notes) / len(notes), 2) if notes else None  # Moyenne en Z.
        coherence = resultat['score_coherence']  # Score de coherence.
        ws.cell(ligne_excel, 27).value = (str(resultat.get('commentaire_global', '')) +  # Bilan en AA.
            ' | Coherence=' + (str(coherence) if coherence is not None else 'non calculable'))[:32000]  # Limite Excel.
        wb.save(OUT)                     # Sauvegarde apres chaque ligne.

print('Appels effectues :', appels)      # Nombre de nouveaux appels.
print('Excel :', OUT)                    # Chemin du classeur.
print('Journal :', LOG)                  # Chemin du journal.
