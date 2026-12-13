

############################################################################# 
# ETAPE 7 : Démocratisation par LLM
# Fichiers attendus a cote du script : 
# 	.env
# 	Fichier généré par l'étape 6: Explications_XAI_Etape6_serialise.xlsx 
# 	test_brut.csv (fichier contenant les données de départ)
# Installer : python3 -m pip install pandas openpyxl requests python-dotenv
#############################################################################


################################### 
# PARTIE IMPORT DES BIBLIOTHEQUES
################################### 


import argparse  # Lit --limit et --generateur pour les tests
import hashlib  # Génère un identifiant stable pour le cache
import json  # Encodage des données
import os  # Lit les cles API du fichier .env
import re  # Retrouve les blocs SHAP, Anchors et DiCE
import time  # Attend entre les appels
from datetime import datetime, timezone
from pathlib import Path  # Gestion des chemins
import pandas as pd  # Permet la lecture et l'écriture des fichiers Excel/CSV
import requests  # Appelle les trois API
from dotenv import load_dotenv  # Charge le fichier .env


#################### 
# PARTIE PARAMETRAGE
#################### 

BASE = Path(__file__).resolve().parent  # Dossier du script
SORTIE = BASE / 'Resultats_Etape7'  # Dossier de sortie
CACHE = SORTIE / 'cache_simple'  # Reponses reussies seulement
JOURNAL = SORTIE / 'journal_simple.jsonl'  # Une ligne par tentative
EXCEL = SORTIE / 'Generations_Etape7_simple.xlsx'  # Tableau final
TEMPERATURE = 0.2  # Parametre fixe pour comparer les LLM. Une temperature faible implique des formulations stables
MAX_TOKENS = 1800  # Plafond modifiable par --max-tokens pour des tests unitaire avec chaque fournisseurs
VERSION = 'etape7-simple-v1'  # Changer si les prompts changent. Cette valeur est lié au cache. Son changement force de nouveaux appels


################# 
# PARTIE CONSIGNE
#################

BASE_PROMPT = ("On veut une explication en francais à propos d'une prediction de decrochage avec les elements XAI fournis. "
               "Soit fidele aux donnees. "
               "Pas de recalculation. "
               "SHAP n'est pas une preuve causale, Anchors est une regle locale, "
               "DiCE est un scenario hypothetique")
# EXPLICATION : Cette consigne supplementaire est envoyee aux niveaux N2 et N3 uniquement
THEORIE = ("Connaissances du domaine de décrochage scolaire : age, cursus, "
           "ne peuvent etre modifies. "
           "Ne pas modifier des notes ou des evaluations. "
           "Les aides administratives dependent des services competents.")
# EXPLICATION : Chaque cle designe un public ; la valeur adapte le vocabulaire.
PROFILS = {
    'etudiant': 'Destinataire etudiant : vocabulaire simple et facile à comprendre.',
    'famille': 'Destinataire famille : langage vulgarise, sans vocabulaire technique.',
    'enseignant': 'Destinataire enseignant : langage professionnel, technique et precis.',
}
# EXPLICATION : Cette liste contient exactement cinq couples niveau/profil par methode et fournisseur.
TACHES = [('N1', 'aucun'), ('N2', 'aucun')] + [('N3', p) for p in PROFILS]  # 5 textes distincts.

###################### 
# PARTIE DES FONCTIONS
######################


def configurer():  # Cette fonction est lancée une seule au début pour preparer les chemins et les modeles
    SORTIE.mkdir(exist_ok=True)  # Creer le dossier de resultats
    CACHE.mkdir(exist_ok=True)  # Creer le dossier du cache
    load_dotenv(BASE / '.env')  # Charger les clés dans les variables d'environnement sans affichage par sécurité

    return {  # Lit les noms des modeles dans .env.
        'gemini': os.getenv('GEMINI_MODEL', 'gemini-3.5-flash'),
        'openrouter': os.getenv('OPENROUTER_MODEL', 'openrouter/free'),
        'qwen': os.getenv('CLOUDFLARE_MODEL', '@cf/qwen/qwen3.8-27b'),
    } # On n'oublie pas de modifier ici si le fournisseur d'API est changé


def bloc_xai(texte, methode):  # Cherche un bloc XML pour la methode demandee : isole le contenu XML d'une méthode explicative
    blocs = re.findall(r'<explication_xai\b[^>]*>.*?</explication_xai>', texte, re.S)  # Tous les blocs
    for bloc in blocs:  # Parcourt les blocs trouves
        debut = bloc.split('>', 1)[0]  # Lit seulement la balise d'ouverture
        if re.search(r'methode\s*=\s*[\'\"]' + methode + r'[\'\"]', debut):  # Compare la methode : On execute le bloc si la condition est vraie
            return bloc  # Renvoie le bloc correspondant à l'appelant
    return None  # Signale un bloc absent.


def envoyer(generateur, modele, systeme, demande, max_tokens, session):  # Un appel = une explication. On effectue une generation et renvoie son texte et ses statistiques.
    headers = {'Content-Type': 'application/json'}  # Format JSON commun : l'entête donne le format de donnée à envoyer
    messages = [{'role': 'system', 'content': systeme}, {'role': 'user', 'content': demande}]  # Prompts : Les roles system et user separent les regles de la demande
    if generateur == 'gemini':  # Configuration de Google Gemini
        cle = os.getenv('GEMINI_API_KEY')  # Cle Gemini : La cle API est lue depuis l'environnement
        if not cle: raise ValueError('GEMINI_API_KEY absente')  # Arrêt si clé non reconnue
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{modele}:generateContent'  # Endpoint de l'API
        headers['x-goog-api-key'] = cle  # Authentification Gemini
        data = {'systemInstruction': {'parts': [{'text': systeme}]},  # Consigne systeme
                'contents': [{'role': 'user', 'parts': [{'text': demande}]}],  # Texte utilisateur
                'generationConfig': {'temperature': TEMPERATURE, 'maxOutputTokens': max_tokens, 'thinkingConfig': {'thinkingBudget': 0}}}  # Parametres. Ici c'est l'objet de la requête http
    # Traitement des autres cas de fournisseurs:
    else:  # OpenRouter et Cloudflare utilisent le format chat/completions
        cle = os.getenv('OPENROUTER_API_KEY' if generateur == 'openrouter' else 'CLOUDFLARE_API_TOKEN')  # Token
        if not cle: raise ValueError(f'Cle API absente pour {generateur}')  # Arrêt si clé non reconnue
        if generateur == 'openrouter':  # URL OpenRouter
            url = 'https://openrouter.ai/api/v1/chat/completions'  # Endpoint OpenRouter
        else:  # URL Cloudflare.
            compte = os.getenv('CLOUDFLARE_ACCOUNT_ID')  # Identifiant de compte.
            if not compte: raise ValueError('CLOUDFLARE_ACCOUNT_ID absent')  # Arrêt si clé non reconnue
            url = f'https://api.cloudflare.com/client/v4/accounts/{compte}/ai/v1/chat/completions'  # Endpoint
        headers['Authorization'] = f'Bearer {cle}'  # Authentification Bearer
        data = {'model': modele, 'messages': messages, 'temperature': TEMPERATURE,
                'max_tokens': max_tokens}  # Pas de parametre reasoning non verifie
    # On repete le bloc pour chaque element de la sequence
    for tentative in range(2):  # Un seul nouvel essai pour erreur temporaire
        try:  # Gere les erreurs reseau
            r = session.post(url, headers=headers, json=data, timeout=120)  # Envoie la requete
        except requests.RequestException as exc:  # Erreur de connexion
            if tentative == 0: time.sleep(3); continue  # Une seconde chance
            raise RuntimeError(f'Reseau : {exc}') from exc  # Signale l'echec si erreur
        if r.status_code in (429, 500, 502, 503, 504) and tentative == 0:  # Erreur temporaire
            try: pause = min(30, max(3, float(r.headers.get('Retry-After', '3'))))  # Respecte Retry-After
            # Ce bloc intercepte l erreur indiquee sans perdre tout le traitement
            except ValueError: pause = 3  # Valeur de secours
            time.sleep(pause)  # Attend avant le nouvel essai
            # On passe a l iteration suivante de la boucle
            continue  # Recommence une seule fois
        if not r.ok: raise RuntimeError(f'HTTP {r.status_code} : {r.text[:350]}')  # Pas de retry si erreur 401/403.
        resultat = r.json()  # Decode la reponse: On convertit la reponse JSON du serveur en dictionnaire Python.
        if generateur == 'gemini':  # Format de sortie Gemini
            # On recupere les propositions de reponse du modele
            choix = resultat.get('candidates', [])  # Candidats
            if not choix: raise RuntimeError('Gemini : aucun candidat')  # Reponse absente
            # On rassemble les fragments de texte produits par le modele
            texte = '\n'.join(p.get('text', '') for p in choix[0].get('content', {}).get('parts', []))  # Texte
            fin = choix[0].get('finishReason')  # Motif de fin : on indique si le modele s est arrete normalement ou faute de tokens
            # Contrôle la fin et la consommation et affichage d'information de suivi
            print('Gemini fin :', fin, '| tokens :', resultat.get('usageMetadata', {}))
            usage = resultat.get('usageMetadata', {})  # Statistiques de tokens eventuels si fourni par le fournisseur
        else:  # Format de sortie OpenRouter / Cloudflare
            choix = resultat.get('choices', [])  # Choix renvoyes : On recupere les propositions de reponse du modele
            if not choix: raise RuntimeError('Aucun choix renvoye')  # Reponse absente
            contenu = choix[0].get('message', {}).get('content', '')  # Texte brut : on récupère le text
            texte = '\n'.join(x.get('text', '') if isinstance(x, dict) else str(x) for x in contenu) if isinstance(contenu, list) else str(contenu or '')  # Normalisation du text
            fin = choix[0].get('finish_reason')  # Motif de fin : arrêt normal ou faute de token
            usage = resultat.get('usage', {})  # Statistiques de tokens eventuels si fourni par le fournisseur
        if fin in ('length', 'MAX_TOKENS'): raise RuntimeError('Reponse tronquee : augmenter --max-tokens')  # On evite les textes incomplets
        if len(texte.strip()) < 100: raise RuntimeError('Reponse vide ou trop courte')  # Controle minimal
        return texte.strip(), usage  # Renvoie le texte et les statistiques
    raise RuntimeError('Echec apres deux tentatives')  # Erreur finale


################## 
# PARTIE DU MAIN()
##################


def main():  # Traitement des 675 generations
    p = argparse.ArgumentParser(description='Etape 7 : 675 generations independantes')  # argparse decrit les options que l utilisateur peut fournir au lancement
    
    # Option en entrée
    p.add_argument('--limit', type=int, default=15, help='Nombre d instances (15 par defaut)')  # Filtre limit
    p.add_argument('--generateur', choices=['tous', 'gemini', 'openrouter', 'qwen'], default='tous')  # Filtre générateur
    p.add_argument('--max-tokens', type=int, default=MAX_TOKENS)  # Filtre token max

    p.add_argument('--delay', type=float, default=1.0)  # Pause entre appels
    args = p.parse_args()  # Lit les arguments
    if args.limit < 1 or args.max_tokens < 100 or args.delay < 0: p.error('Arguments invalides')  # Validité des arguments
    modeles = configurer()  # Charge le .env et les modeles
    fichier = BASE / 'Explications_XAI_Etape6_serialise.xlsx'  # Source etape 6
    predictions = pd.read_excel(fichier, sheet_name='Predictions_15').head(args.limit)  # 15 instances
    serial = pd.read_excel(fichier, sheet_name='Serialisation_6_4')  # Explications XML: chargement des explications XAI (étape 6)
    test = pd.read_csv(BASE / 'test_brut.csv', sep=';')  # Donnees des etudiants
    def identifiant(x): return str(int(float(x)))  # Conversion de valeurs numériques
    textes = {identifiant(k): str(v) for k, v in zip(serial['ID_test'], serial['Explication sérialisée'].fillna(''))}  # Index: creation de dico pour retrouver la serialisation par ID
    generateurs = list(modeles) if args.generateur == 'tous' else [args.generateur]  # Fournisseurs choisis.
    with requests.Session() as session, JOURNAL.open('a', encoding='utf-8') as journal:  # Connexion et journal
        for _, ligne in predictions.iterrows():  # Parcourt les instances.
            id_test = identifiant(ligne['ID_test'])  # Identifiant de l'étudiant
            position = int(id_test) - 1  # Hypothese du script initial : ID = numero de ligne CSV + 1
            if not 0 <= position < len(test): print(f'ID {id_test} hors CSV'); continue  # Securite: On execute si seulement la condition est vraie
            if not textes.get(id_test): print(f'ID {id_test} sans serialisation'); continue  # Securite: On execute si seulement la condition est vraie
            instance = test.iloc[position].to_dict()  # Variables de l'etudiant: On transforme la ligne de donnees en dictionnaire pour le prompt
            instance.update({'ID_test': int(id_test), 'Classe réelle': ligne.get('Classe réelle'),
                             'Classe prédite': ligne.get('Classe prédite'), 'P(Dropout)': ligne.get('P(Dropout)'),
                             'P(Enrolled)': ligne.get('P(Enrolled)'), 'P(Graduate)': ligne.get('P(Graduate)')})  # Prediction: On ajoute la classe et les probabilites de prediction aux variables brutes
            for methode in ('SHAP', 'Anchors', 'DiCE'):  # Trois methodes XAI
                bloc = bloc_xai(textes[id_test], methode)  # Extrait le bloc pertinent
                if not bloc: print(f'ID {id_test} : {methode} absent'); continue  # Pas d'appel sans XAI.
                demande = ('Explique en francais : (1) prediction et probabilites, (2) elements XAI, '
                           '(3) interpretation prudente, (4) pistes de suivi, (5) limites.\n'
                           f'<instance>{json.dumps(instance, ensure_ascii=False, default=str)}</instance>\n'
                           f'{bloc}')  # Donnees identiques entre N1, N2 et N3. On assemble la question et les donnees a transmettre au LLM.
                for generateur in generateurs:  # Trois LLM
                    modele = modeles[generateur]  # Modele exact. On prend le modele configure pour ce fournisseur
                    for niveau, profil in TACHES:  # Cinq appels independants
                        systeme = BASE_PROMPT  # N1 : uniquement la base
                        if niveau in ('N2', 'N3'): systeme += '\n' + THEORIE  # N2 ajoute la theorie
                        if niveau == 'N3': systeme += '\n' + PROFILS[profil]  # N3 ajoute le profil
                        signature = json.dumps([VERSION, generateur, modele, systeme, demande,
                                                TEMPERATURE, args.max_tokens], ensure_ascii=False)  # Cache exact: La signature contient les elements qui doivent rester identiques pour reutiliser le cache
                        nom = hashlib.sha256(signature.encode('utf-8')).hexdigest()  # Empreinte SHA256: SHA-256 transforme la signature en nom de fichier stable
                        cache = CACHE / f'{nom}.json'  # Chemin de la reponse: Le fichier cache est propre a cette combinaison de prompt et parametres
                        erreur, usage, reponse, depuis_cache = None, {}, '', cache.exists()  # Initialisation des variables de résultat avant chaque tentative
                        try:  # Capture une erreur sans arreter tout le traitement.
                            if depuis_cache:  # Reponse deja obtenue.
                                ancien = json.loads(cache.read_text(encoding='utf-8'))  # Relit le cache: On lit une reponse deja validee dans le cache
                                reponse, usage = ancien['reponse'], ancien.get('usage', {})  # Evite l'API.
                            else:  # Nouvelle generation: Ce bloc traite les autres cas
                                reponse, usage = envoyer(generateur, modele, systeme, demande, args.max_tokens, session)  # API: On appelle le fournisseur seulement si la reponse manque dans le cache
                                cache.write_text(json.dumps({'reponse': reponse, 'usage': usage}, ensure_ascii=False), encoding='utf-8')  # Cache le succes: On memorise la reponse reussie pour ne plus relancer l'appel
                        except Exception as exc:  # Erreur API ou fichier: Ce bloc intercepte l erreur indiquee sans perdre tout le traitement
                            erreur = str(exc)  # Enregistre l'erreur.
                        resultat = {'id_test': id_test, 'methode_xai': methode, 'niveau_prompt': niveau,
                                    'profil': profil, 'generateur': generateur, 'fournisseur': generateur,
                                    'modele': modele, 'date_utc': datetime.now(timezone.utc).isoformat(),
                                    'temperature': TEMPERATURE, 'max_tokens': args.max_tokens,
                                    'version_prompt': VERSION, 'cache_hit': depuis_cache,
                                    'prompt_systeme': systeme, 'prompt_utilisateur': demande,
                                    'reponse': reponse, 'erreur': erreur,
                                    'usage': json.dumps(usage, ensure_ascii=False)}  # Journal complet: On convertit la reponse JSON du serveur en dictionnaire Python
                        journal.write(json.dumps(resultat, ensure_ascii=False, default=str) + '\n')  # Une ligne: On ajoute une ligne JSONL au journal sans effacer les anciennes
                        journal.flush()  # Sauvegarde immediate.
                        print(f'ID {id_test} | {methode} | {niveau} {profil} | {generateur} | '
                              f'{"ERREUR: " + erreur if erreur else "cache" if depuis_cache else "OK"}', flush=True)  # Suivi.
                        if not depuis_cache and args.delay: time.sleep(args.delay)  # Pause entre appels: On affiche une information de suivi dans le terminal
    lignes = [json.loads(l) for l in JOURNAL.read_text(encoding='utf-8').splitlines() if l.strip()]  # Relit le journal.
    tableau = pd.DataFrame(lignes)  # Cree le tableau final.
    tableau['_ok'] = tableau['erreur'].isna() & tableau['reponse'].fillna('').ne('')  # Marque les succes: On marque les reponses non vides et sans erreur comme reussies.
    tableau = tableau.sort_values('_ok', kind='stable').drop_duplicates(
        subset=['id_test', 'methode_xai', 'niveau_prompt', 'profil', 'generateur', 'modele', 'version_prompt'],
        keep='last').drop(columns='_ok')  # Conserve un succes plutot qu'un echec: On conserve une ligne par combinaison et on privilegie une reponse reussie
    tableau.to_excel(EXCEL, index=False)  # Exporte l'Excel: On ecrit le tableau final dans un classeur Excel
    print(f'\nTermine : {int(tableau["reponse"].fillna("").ne("").sum())} reponses dans {EXCEL}')  # Bilan.

if __name__ == '__main__':  # Lance le programme seulement en execution directe.
    main()  # Point d'entree: Cette condition evite de lancer main() si le fichier est importe par un autre programme
