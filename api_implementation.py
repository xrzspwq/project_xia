"""
######################################################
# ETAPE 7 : Démocratisation par LLM (N1 / N2 / N3, 3 générateurs)

Entrées:
  steps_output/etape6_serialisation.json   
  steps_output/etape4_decision.csv         
  prompts/*.txt                            
  .env                                     

Sorties :
  Resultats_Etape7/journal_<jeu>.jsonl     journal complet des appels (1 ligne par appel)
  Resultats_Etape7/cache/                  réponses réussies (clé = hachage prompt+modèle+paramètres)
  steps_output/etape7_generations.jsonl           table finale lue par le tableau de bord (jeu "evaluation")
  Resultats_Etape7/generations_<jeu>.csv   même table au format CSV

Exemples  :
  python api_implementation.py --jeu mise_au_point --generateur gemini     mise au point des prompts (3 instances)
  python api_implementation.py --dry-run --limit 1                         voir les prompts sans appeler d'API
  python api_implementation.py --generateur gemini --max-appels 150        
"""
import argparse
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

###################
# PARAMETRAGE
###################

BASE = Path(__file__).resolve().parent
STEPS = BASE / 'steps_output'
PROMPTS = BASE / 'prompts'
SORTIE = BASE / 'Resultats_Etape7'
CACHE = SORTIE / 'cache'

TEMPERATURE = 0.2          # identique pour tous les générateurs (principe P7)
MAX_TOKENS = 1800
MAX_TENTATIVES = 5         # retries exponentiels sur 429 / 5xx / erreurs réseau
PAUSE_MAX = 90             # secondes, plafond d'attente entre deux tentatives

# Libellé utilisé partout (tableau de bord) -> clé dans etape6_serialisation.json
METHODES = {'SHAP': 'SHAP', 'Anchors': 'Anchors', 'DiCE': 'Contrefactuel'}

FICHIERS_PROFILS = {
    'etudiant': '20_profil_etudiant.txt',
    'famille': '21_profil_famille.txt',
    'enseignant': '22_profil_enseignant.txt',
}
# 5 appels par (instance, méthode, générateur) : 1 x N1, 1 x N2, 3 x N3 (un par profil)
TACHES = [('N1', 'aucun'), ('N2', 'aucun')] + [('N3', p) for p in FICHIERS_PROFILS]


DRY_RUN = '--dry-run' in __import__('sys').argv


class Plafond(Exception):
    """Plafond --max-appels atteint : arrêt propre de la campagne."""


class QuotaEpuise(RuntimeError):
    """Quota atteint après tous les retries : on arrête ce générateur pour la session."""


###################
# PROMPTS
###################

def lire(nom):
    return (PROMPTS / nom).read_text(encoding='utf-8').strip()


def charger_prompts():
    p = {
        'base': lire('00_systeme_base.txt'),
        'theorie': lire('10_theorie_domaine.txt'),
        'demande': lire('30_demande.txt'),
        'profils': {nom: lire(f) for nom, f in FICHIERS_PROFILS.items()},
    }
    # La version = numéro du fichier VERSION.txt + empreinte du contenu de tous les prompts :
    # modifier un prompt sans changer VERSION.txt change quand même l'empreinte.
    contenu = json.dumps([p['base'], p['theorie'], p['demande'], p['profils']], ensure_ascii=False, sort_keys=True)
    p['version'] = f"{lire('VERSION.txt')}+{hashlib.sha256(contenu.encode('utf-8')).hexdigest()[:8]}"
    return p


def construire_systeme(prompts, niveau, profil):
    """P5 : N2 = N1 + théorie ; N3 = N2 + fiche profil. Rien d'autre ne varie."""
    systeme = prompts['base']
    if niveau in ('N2', 'N3'):
        systeme += '\n\n' + prompts['theorie']
    if niveau == 'N3':
        systeme += '\n\n' + prompts['profils'][profil]
    return systeme


def description_modele():
    """Description de h pour le LLM, avec les performances lues dans le tableau de décision de l'étape 4."""
    texte = ("Modèle h : régression logistique multinomiale (scikit-learn), régularisation L2 avec C = 0,1, "
             "poids de classes équilibrés. Variables catégorielles encodées en one-hot puis variables standardisées "
             "(117 colonnes après encodage). Classes prédites : Dropout, Enrolled, Graduate. "
             "Chaque classe reçoit un score linéaire ; les scores sont convertis en probabilités (softmax).")
    chemin = STEPS / 'etape4_decision.csv'
    if chemin.exists():
        t = pd.read_csv(chemin)
        ligne = t[t['modele'].str.contains('Logistique', na=False)]
        if not ligne.empty:
            r = ligne.iloc[0]
            texte += (f" Performances en validation croisée (entraînement) : F1 macro = {r['f1_macro']:.3f}, "
                      f"rappel de la classe Dropout = {r['rappel_dropout']:.3f}.")
    return texte


def nettoyer(texte):
    """Retire l'artefact ' ;' laissé par le décodage des libellés (ex. 'Nationalité = Portugaise ;')."""
    return re.sub(r'[ \t]*;[ \t]*$', '', texte, flags=re.M)


def construire_demande(prompts, modele_h, fiche, methode):
    xai = fiche.get(METHODES[methode], '')
    if not xai.strip():
        return None
    return (prompts['demande']
            .replace('{modele}', modele_h)
            .replace('{instance}', nettoyer(fiche['instance']))
            .replace('{prediction}', fiche['prediction'])
            .replace('{xai}', xai))


###################
# APPEL API
###################

# Fournisseurs compatibles OpenAI (chat/completions). Gemini a son propre format (voir preparer_requete).
FOURNISSEURS = {
    'gemini': {'cle': 'GEMINI_API_KEY', 'modele': 'GEMINI_MODEL'},
    'groq': {'cle': 'GROQ_API_KEY', 'modele': 'GROQ_MODEL',
             'url': 'https://api.groq.com/openai/v1/chat/completions'},
    'openrouter': {'cle': 'OPENROUTER_API_KEY', 'modele': 'OPENROUTER_MODEL',
                   'url': 'https://openrouter.ai/api/v1/chat/completions'},
}


def configurer(generateurs):
    SORTIE.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    load_dotenv(BASE / '.env')
    modeles = {}
    for g in generateurs:
        f = FOURNISSEURS[g]
        if not os.getenv(f['cle']) and not DRY_RUN:
            raise SystemExit(f"{f['cle']} absente de .env (voir .env.example)")
        if not os.getenv(f['modele']) and not DRY_RUN:
            raise SystemExit(f"{f['modele']} absent de .env : lancer 'python lister_modeles.py' pour voir les modèles disponibles")
        modeles[g] = os.getenv(f['modele']) or '(non défini)'
        if g == 'openrouter' and modeles[g] in ('openrouter/free', 'openrouter/auto'):
            print("ATTENTION : ce modèle est un routeur qui change de modèle selon les appels ; "
                  "choisir un identifiant précis se terminant par ':free' (voir lister_modeles.py).")
    return modeles


def preparer_requete(generateur, modele, systeme, demande, max_tokens):
    """Renvoie (url, headers, data) pour le fournisseur demandé."""
    headers = {'Content-Type': 'application/json'}
    if generateur == 'gemini':
        cle = os.getenv('GEMINI_API_KEY')
        if not cle:
            raise ValueError('GEMINI_API_KEY absente')
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{modele}:generateContent'
        headers['x-goog-api-key'] = cle
        config = {'temperature': TEMPERATURE, 'maxOutputTokens': max_tokens}
        budget = os.getenv('GEMINI_THINKING_BUDGET', '0')
        if budget.lower() not in ('off', 'none', ''):
            config['thinkingConfig'] = {'thinkingBudget': int(budget)}
        data = {'systemInstruction': {'parts': [{'text': systeme}]},
                'contents': [{'role': 'user', 'parts': [{'text': demande}]}],
                'generationConfig': config}
        return url, headers, data
    # Groq et OpenRouter : format chat/completions
    f = FOURNISSEURS[generateur]
    cle = os.getenv(f['cle'])
    if not cle:
        raise ValueError(f"{f['cle']} absente")
    headers['Authorization'] = f'Bearer {cle}'
    data = {'model': modele,
            'messages': [{'role': 'system', 'content': systeme}, {'role': 'user', 'content': demande}],
            'temperature': TEMPERATURE, 'max_tokens': max_tokens}
    if generateur == 'openrouter' and os.getenv('OPENROUTER_REASONING', '').lower() == 'off':
        data['reasoning'] = {'enabled': False}      # sans effet si le modèle ne raisonne pas
    return f['url'], headers, data


def extraire_reponse(generateur, resultat):
    """Renvoie (texte, motif_de_fin, usage, modele_reel)."""
    if generateur == 'gemini':
        candidats = resultat.get('candidates', [])
        if not candidats:
            raise RuntimeError(f"Gemini : aucun candidat ({resultat.get('promptFeedback', '')})")
        c = candidats[0]
        texte = '\n'.join(p.get('text', '') for p in c.get('content', {}).get('parts', []))
        return texte, c.get('finishReason'), resultat.get('usageMetadata', {}), resultat.get('modelVersion')
    choix = resultat.get('choices', [])
    if not choix:
        raise RuntimeError(f"Aucun choix renvoyé : {str(resultat)[:200]}")
    contenu = choix[0].get('message', {}).get('content', '')
    if isinstance(contenu, list):
        contenu = '\n'.join(x.get('text', '') if isinstance(x, dict) else str(x) for x in contenu)
    texte = str(contenu or '')
    # Certains modèles de raisonnement renvoient leur réflexion dans <think>...</think> : on l'enlève.
    texte = re.sub(r'<think>.*?</think>', '', texte, flags=re.S)
    return texte, choix[0].get('finish_reason'), resultat.get('usage', {}), resultat.get('model')


def envoyer(generateur, modele, systeme, demande, max_tokens, session):
    """Un appel = une génération. Retries exponentiels sur 429, 5xx et erreurs réseau."""
    url, headers, data = preparer_requete(generateur, modele, systeme, demande, max_tokens)
    derniere = ''
    for tentative in range(MAX_TENTATIVES):
        attente = min(PAUSE_MAX, 3 * 2 ** tentative)            # 3, 6, 12, 24, 48 s
        try:
            r = session.post(url, headers=headers, json=data, timeout=120)
        except requests.RequestException as exc:
            derniere = f'Réseau : {exc}'
            time.sleep(attente)
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            derniere = f'HTTP {r.status_code} : {r.text[:200]}'
            try:
                attente = min(PAUSE_MAX, max(attente, float(r.headers.get('Retry-After', 0))))
            except ValueError:
                pass
            time.sleep(attente)
            continue
        if not r.ok:                                            # 400/401/403/404 : inutile de réessayer
            raise RuntimeError(f'HTTP {r.status_code} : {r.text[:350]}')
        texte, fin, usage, modele_reel = extraire_reponse(generateur, r.json())
        if fin in ('length', 'MAX_TOKENS'):
            raise RuntimeError(f'Réponse tronquée (fin={fin}, {len(texte.strip())} caractères visibles, usage={usage}). '
                               "Si 'usage' montre beaucoup de tokens de réflexion (reasoning), le modèle est un modèle "
                               "de raisonnement : choisir un autre modèle ou mettre OPENROUTER_REASONING=off dans .env")
        if len(texte.strip()) < 100:
            raise RuntimeError('Réponse vide ou trop courte')
        return texte.strip(), usage, modele_reel
    if '429' in derniere:
        raise QuotaEpuise(derniere)
    raise RuntimeError(f'Échec après {MAX_TENTATIVES} tentatives : {derniere}')


###################
# MAIN
###################

def cle_cache(version, generateur, modele, systeme, demande, max_tokens):
    signature = json.dumps([version, generateur, modele, systeme, demande, TEMPERATURE, max_tokens],
                           ensure_ascii=False)
    return hashlib.sha256(signature.encode('utf-8')).hexdigest()


def exporter(journal_path, jeu, version, ids_tous):
    """Construit la table finale (une ligne par combinaison, succès uniquement, version de prompt courante).

    Le nombre attendu ne dépend PAS des options de l'exécution (--generateur, --limit, --methodes) :
    c'est toujours toutes les instances du jeu x toutes les méthodes x tous les fournisseurs x tous les niveaux/profils.
    """
    # Modèle courant de chaque fournisseur, lu dans .env : les anciennes réponses d'un autre modèle sont ignorées.
    courants = {g: os.getenv(f['modele']) for g, f in FOURNISSEURS.items()}
    lignes = [json.loads(l) for l in journal_path.read_text(encoding='utf-8').splitlines() if l.strip()]
    ok = [l for l in lignes
          if not l.get('erreur') and l.get('reponse') and l.get('version_prompt') == version
          and l.get('generateur') in FOURNISSEURS
          and (not courants[l['generateur']] or l.get('modele') == courants[l['generateur']])]
    table = {}
    for l in ok:                                                # la dernière réponse réussie gagne
        k = (l['id_test'], l['methode_xai'], l['niveau'], l['profil'], l['generateur'], l['modele'])
        table[k] = l
    finales = list(table.values())
    if jeu == 'evaluation':
        cible = STEPS / 'etape7_generations.jsonl'
    else:
        cible = SORTIE / f'generations_{jeu}.jsonl'
    with cible.open('w', encoding='utf-8') as f:
        for l in finales:
            f.write(json.dumps(l, ensure_ascii=False, default=str) + '\n')
    pd.DataFrame(finales).to_csv(SORTIE / f'generations_{jeu}.csv', index=False, encoding='utf-8-sig')

    par_fournisseur = len(ids_tous) * len(METHODES) * len(TACHES)       # 15 x 3 x 5 = 225
    attendu = par_fournisseur * len(FOURNISSEURS)                       # 225 x 3 = 675
    print(f'\nExport : {len(finales)} / {attendu} générations réussies -> {cible}')
    for g in FOURNISSEURS:
        n = sum(1 for l in finales if l['generateur'] == g)
        print(f'   {g:<11} {n:>4} / {par_fournisseur}   ({courants[g] or "modèle non défini"})')
    manquantes = attendu - len(finales)
    if manquantes > 0:
        print(f'{manquantes} manquantes : relancer le script (le cache évite de refaire les appels réussis).')
    else:
        print('Campagne terminée : toutes les générations sont présentes.')


def main():
    ap = argparse.ArgumentParser(description='Etape 7 : démocratisation par LLM')
    ap.add_argument('--jeu', choices=['evaluation', 'mise_au_point'], default='evaluation',
                    help="'mise_au_point' = les 3 instances de réglage des prompts (jamais pour l'évaluation finale)")
    ap.add_argument('--limit', type=int, default=None, help="Nombre d'instances (toutes par défaut)")
    ap.add_argument('--generateur', choices=['tous'] + list(FOURNISSEURS), default='tous')
    ap.add_argument('--methodes', nargs='+', choices=list(METHODES), default=list(METHODES))
    ap.add_argument('--max-tokens', type=int, default=MAX_TOKENS)
    ap.add_argument('--max-appels', type=int, default=None,
                    help="Plafond d'appels API réels pour cette exécution (quota journalier ; le cache ne compte pas)")
    ap.add_argument('--delay', type=float, default=1.0, help='Pause (s) après chaque appel API réel')
    ap.add_argument('--dry-run', action='store_true', help="Affiche le premier prompt et le nombre d'appels, sans API")
    args = ap.parse_args()
    if args.max_tokens < 100 or args.delay < 0 or (args.limit is not None and args.limit < 1):
        ap.error('Arguments invalides')

    generateurs = list(FOURNISSEURS) if args.generateur == 'tous' else [args.generateur]
    modeles = configurer(generateurs)
    prompts = charger_prompts()
    version = prompts['version']
    modele_h = description_modele()

    serial = json.loads((STEPS / 'etape6_serialisation.json').read_text(encoding='utf-8'))
    ids = [k for k, v in serial.items()
           if (v.get('groupe') == 'mise_au_point') == (args.jeu == 'mise_au_point')]
    ids_tous = list(ids)                                        # toutes les instances du jeu, pour le total attendu
    if args.limit:
        ids = ids[:args.limit]
    if not ids:
        raise SystemExit(f"Aucune instance pour le jeu '{args.jeu}' dans etape6_serialisation.json")

    journal_path = SORTIE / f'journal_{args.jeu}.jsonl'
    journal_path.touch(exist_ok=True)
    deja_journalise = set()
    for l in journal_path.read_text(encoding='utf-8').splitlines():
        if l.strip():
            r = json.loads(l)
            if not r.get('erreur') and r.get('cle_cache'):
                deja_journalise.add(r['cle_cache'])

    total = len(ids) * len(args.methodes) * len(generateurs) * len(TACHES)
    print(f"Jeu '{args.jeu}' : {len(ids)} instances x {len(args.methodes)} méthodes x "
          f"{len(generateurs)} générateurs x {len(TACHES)} niveaux/profils = {total} générations")
    print(f'Version des prompts : {version}')
    if args.dry_run:
        id0 = ids[0]
        for niveau, profil in (('N1', 'aucun'), ('N3', 'etudiant')):
            print(f"\n=========== SYSTEME {niveau} {profil} ===========\n{construire_systeme(prompts, niveau, profil)}")
        print(f"\n=========== UTILISATEUR (instance {id0}, SHAP) ===========\n"
              f"{construire_demande(prompts, modele_h, serial[id0], 'SHAP')}")
        return

    epuises, appels = set(), 0
    with requests.Session() as session, journal_path.open('a', encoding='utf-8') as journal:
        try:
            for id_test in ids:
                fiche = serial[id_test]
                for methode in args.methodes:
                    demande = construire_demande(prompts, modele_h, fiche, methode)
                    if not demande:
                        print(f'ID {id_test} : {methode} absent, ignoré')
                        continue
                    for generateur in generateurs:
                        if generateur in epuises:
                            continue
                        modele = modeles[generateur]
                        for niveau, profil in TACHES:
                            if args.max_appels is not None and appels >= args.max_appels:
                                raise Plafond()
                            systeme = construire_systeme(prompts, niveau, profil)
                            cle = cle_cache(version, generateur, modele, systeme, demande, args.max_tokens)
                            fichier = CACHE / f'{cle}.json'
                            erreur, usage, reponse, modele_reel = None, {}, '', None
                            depuis_cache = fichier.exists()
                            try:
                                if depuis_cache:
                                    ancien = json.loads(fichier.read_text(encoding='utf-8'))
                                    reponse, usage = ancien['reponse'], ancien.get('usage', {})
                                    modele_reel = ancien.get('modele_reel')
                                else:
                                    reponse, usage, modele_reel = envoyer(generateur, modele, systeme, demande,
                                                                          args.max_tokens, session)
                                    appels += 1
                                    fichier.write_text(json.dumps({'reponse': reponse, 'usage': usage,
                                                                   'modele_reel': modele_reel}, ensure_ascii=False),
                                                       encoding='utf-8')
                            except QuotaEpuise as exc:
                                erreur = str(exc)
                                epuises.add(generateur)
                                print(f'*** Quota épuisé pour {generateur} : arrêt de ce générateur ({exc})')
                            except Exception as exc:
                                erreur = str(exc)

                            # Journal : tous les appels réels (succès et échecs). Un succès venant du cache
                            # n'est réécrit que s'il n'est pas déjà dans le journal.
                            if not (depuis_cache and cle in deja_journalise and not erreur):
                                journal.write(json.dumps({
                                    'id_test': int(id_test), 'methode_xai': methode, 'niveau': niveau, 'profil': profil,
                                    'generateur': generateur, 'fournisseur': generateur, 'modele': modele,
                                    'modele_reel': modele_reel, 'date_utc': datetime.now(timezone.utc).isoformat(),
                                    'temperature': TEMPERATURE, 'max_tokens': args.max_tokens,
                                    'version_prompt': version, 'jeu': args.jeu, 'cache_hit': depuis_cache,
                                    'cle_cache': cle, 'prompt_systeme': systeme, 'prompt_utilisateur': demande,
                                    'reponse': reponse, 'erreur': erreur, 'usage': usage,
                                }, ensure_ascii=False, default=str) + '\n')
                                journal.flush()
                                if not erreur:
                                    deja_journalise.add(cle)
                            etat = f'ERREUR : {erreur[:120]}' if erreur else ('cache' if depuis_cache else 'OK')
                            print(f'ID {id_test} | {methode} | {niveau} {profil} | {generateur} | {etat}', flush=True)
                            if generateur in epuises:
                                break
                            if not depuis_cache and args.delay:
                                time.sleep(args.delay)
        except Plafond:
            print(f'Plafond de {args.max_appels} appels atteint : arrêt.')

    exporter(journal_path, args.jeu, version, ids_tous)


if __name__ == '__main__':
    main()
