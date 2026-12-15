#####################################################################################################################
<<<<<<< HEAD
# ETAPE 8 : Évaluation des explications par un LLM-juge indépendant
#
# Entrées (rien à convertir en Excel) :
#   steps_output/etape7_generations.jsonl   les 675 explications de l'étape 7
#   prompts/40_juge_systeme.txt, 41_juge_demande.txt, JUGE_VERSION.txt   prompts du juge (versionnés)
#   prompts/10_theorie_domaine.txt, 20_/21_/22_profil_*.txt              théorie et profils (ceux de l'étape 7)
#   .env                                    clé API et modèle du juge (voir .env.Template)
#
# Sorties :
#   steps_output/evaluations.jsonl          évaluations lues par le tableau de bord
#   Resultats_Etape8/journal_juge.jsonl     journal complet des appels (prompt, réponse brute, modèle, date, ...)
#   Resultats_Etape8/cache/                 réponses valides déjà obtenues (aucun appel refait)
#   Resultats_Etape8/evaluations.csv        même table à plat, pour Excel
#
# Exemples :
#   python Etape8_juge.py --dry-run --limit 1                       # voir le prompt, sans appel
#   python Etape8_juge.py --echantillon Etape8_5_Notes_pre_remplies.xlsx   # juger d'abord les 30 explications annotées
#   python Etape8_juge.py --max-appels 100                          # campagne du jour (le cache évite les doublons)
#
# Le juge ne reçoit jamais le niveau (N1/N2/N3) ni le générateur : seulement la référence, la théorie du domaine,
# le profil du destinataire et le texte à évaluer. Chaque appel est indépendant (aucun historique).
#####################################################################################################################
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

from Etape8_commun import (BASE, EVALUATIONS, GENERATIONS, associer_echantillon, charger_generations, cle_gen)

PROMPTS = BASE / 'prompts'
SORTIE = BASE / 'Resultats_Etape8'
CACHE = SORTIE / 'cache'
JOURNAL = SORTIE / 'journal_juge.jsonl'

TEMPERATURE = 0                 # principe P7 : 0 pour le juge
MAX_TOKENS = 6000               # large : un modèle de raisonnement dépense des tokens avant d'écrire le JSON
MAX_TENTATIVES = 5              # retries exponentiels sur 429 / 5xx / erreurs réseau
PAUSE_MAX = 90

# Le juge doit être un fournisseur compatible OpenAI. Mettre JUDGE_PROVIDER dans .env (par défaut : groq).
FOURNISSEURS = {
    'groq': {'cle': 'GROQ_API_KEY', 'url': 'https://api.groq.com/openai/v1/chat/completions',
             'modele_defaut': 'openai/gpt-oss-120b'},
    'mistral': {'cle': 'MISTRAL_API_KEY', 'url': 'https://api.mistral.ai/v1/chat/completions',
                'modele_defaut': None},
    'openrouter': {'cle': 'OPENROUTER_API_KEY', 'url': 'https://openrouter.ai/api/v1/chat/completions',
                   'modele_defaut': None},
}
# Familles de modèles, pour vérifier l'indépendance du juge (avertissement, non bloquant).
FAMILLES = [('gpt-oss', 'openai'), ('gemini', 'google'), ('gemma', 'google'), ('qwen', 'alibaba'), ('glm', 'zhipu'),
            ('llama', 'meta'), ('muse', 'meta'), ('mixtral', 'mistral'), ('mistral', 'mistral'),
            ('ministral', 'mistral'), ('deepseek', 'deepseek'), ('nemotron', 'nvidia')]

NOTES_REQUISES = ['fidelite', 'absence_hallucination', 'respect_domaine', 'adequation_profil', 'actionnabilite']
NOTES_COMPL = ['completude', 'lisibilite', 'prudence']


class QuotaEpuise(RuntimeError):
    """Quota atteint après tous les retries : on arrête proprement la campagne."""


class Plafond(Exception):
    """Plafond --max-appels atteint."""


###################
# PROMPTS
###################

def lire(nom):
    return (PROMPTS / nom).read_text(encoding='utf-8').strip()


def charger_prompts():
    p = {'systeme': lire('40_juge_systeme.txt'), 'demande': lire('41_juge_demande.txt'),
         'theorie': lire('10_theorie_domaine.txt'),
         'profils': {'etudiant': lire('20_profil_etudiant.txt'), 'famille': lire('21_profil_famille.txt'),
                     'enseignant': lire('22_profil_enseignant.txt')}}
    contenu = json.dumps([p['systeme'], p['demande'], p['theorie'], p['profils']], ensure_ascii=False, sort_keys=True)
    p['version'] = f"{lire('JUGE_VERSION.txt')}+{hashlib.sha256(contenu.encode('utf-8')).hexdigest()[:8]}"
    return p


def extraire_reference(prompt_etape7):
    """Reprend dans le prompt de l'étape 7 les trois blocs de référence : instance, prédiction ET sortie XAI."""
    blocs = []
    for balise in ('instance', 'prediction', 'explication_xai'):
        m = re.search(rf'<{balise}\b[^>]*>.*?</{balise}>', prompt_etape7, re.S | re.I)
        if not m:
            return None
        blocs.append(re.sub(r'[ \t]*;[ \t]*$', '', m.group(), flags=re.M))   # retire le ' ;' laissé par le décodage
    return blocs


def message_utilisateur(prompts, gen):
    ref = extraire_reference(gen['prompt_utilisateur'])
    if ref is None:
        return None
    profil = str(gen['profil']).strip().casefold()
    if profil == 'aucun':
        texte_profil = 'Aucun : explication générale, sans destinataire précis.'
    else:
        texte_profil = prompts['profils'].get(profil, f'Profil : {gen["profil"]}')
    return (prompts['demande'].replace('{instance}', ref[0]).replace('{prediction}', ref[1])
            .replace('{xai}', ref[2]).replace('{theorie}', prompts['theorie'])
            .replace('{profil}', texte_profil).replace('{explication}', str(gen['reponse']).strip()))


###################
# APPEL API
###################

def famille(modele):
    m = str(modele).casefold()
    for mot, fam in FAMILLES:
        if mot in m:
            return fam
    return None


def configurer():
    load_dotenv(BASE / '.env')
    fournisseur = os.getenv('JUDGE_PROVIDER', 'groq').strip().casefold()
    if fournisseur not in FOURNISSEURS:
        raise SystemExit(f"JUDGE_PROVIDER doit valoir : {', '.join(FOURNISSEURS)}")
    f = FOURNISSEURS[fournisseur]
    modele = (os.getenv('JUDGE_MODEL') or os.getenv(f'{fournisseur.upper()}_JUDGE_MODEL') or f['modele_defaut'])
    if not modele:
        raise SystemExit(f'Modèle du juge absent : définir JUDGE_MODEL (ou {fournisseur.upper()}_JUDGE_MODEL) dans .env')
    return fournisseur, modele


def verifier_independance(fournisseur, modele, gens):
    """Le juge doit être un modèle différent de tous les générateurs ; on signale aussi une famille identique."""
    modeles_gen = {g.get('modele') for g in gens} | {g.get('modele_reel') for g in gens}
    if modele in modeles_gen:
        raise SystemExit(f"Le juge ({modele}) est aussi un générateur : le sujet l'interdit. Choisir un autre modèle.")
    fam_juge = famille(modele)
    for g in {g.get('modele') for g in gens}:
        if fam_juge and famille(g) == fam_juge:
            print(f"ATTENTION : le juge ({modele}) et le générateur {g} semblent de la même famille ({fam_juge}). "
                  "Le sujet demande, si possible, une autre famille.")
    fournisseurs_gen = {g.get('fournisseur') for g in gens}
    if fournisseur in fournisseurs_gen:
        print(f"Remarque : le juge utilise le même fournisseur ({fournisseur}) qu'un générateur, mais un autre modèle. "
              "À justifier dans le rapport.")


def appeler(fournisseur, modele, systeme, utilisateur, max_tokens, session, desactives):
    """Un appel = une évaluation. Retries exponentiels ; retire un paramètre que le modèle refuse (400)."""
    f = FOURNISSEURS[fournisseur]
    cle = os.getenv(f['cle'])
    if not cle:
        raise SystemExit(f"{f['cle']} absente de .env")
    headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {cle}'}
    derniere = ''
    for tentative in range(MAX_TENTATIVES + 2):
        data = {'model': modele, 'temperature': TEMPERATURE, 'max_tokens': max_tokens,
                'messages': [{'role': 'system', 'content': systeme}, {'role': 'user', 'content': utilisateur}]}
        if 'json_object' not in desactives:
            data['response_format'] = {'type': 'json_object'}
        if fournisseur == 'groq' and 'gpt-oss' in modele.casefold() and 'reasoning_effort' not in desactives:
            data['reasoning_effort'] = os.getenv('JUDGE_REASONING_EFFORT', 'low')
        attente = min(PAUSE_MAX, 3 * 2 ** min(tentative, 5))
        try:
            r = session.post(f['url'], headers=headers, json=data, timeout=180)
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
        if r.status_code == 400:
            texte = r.text.casefold()
            if 'response_format' in texte and 'json_object' not in desactives:
                desactives.add('json_object')
                print("   (ce modèle refuse response_format : on continue sans, le JSON est extrait du texte)")
                continue
            if 'reasoning_effort' in texte and 'reasoning_effort' not in desactives:
                desactives.add('reasoning_effort')
                continue
        if not r.ok:
            raise RuntimeError(f'HTTP {r.status_code} : {r.text[:350]}')
        j = r.json()
        choix = j.get('choices') or []
        if not choix:
            raise RuntimeError(f'Aucun choix renvoyé : {str(j)[:200]}')
        contenu = choix[0].get('message', {}).get('content') or ''
        if choix[0].get('finish_reason') == 'length':
            raise RuntimeError(f"Réponse tronquée (usage={j.get('usage')}) : augmenter --max-tokens "
                               "ou baisser JUDGE_REASONING_EFFORT")
        return contenu, j.get('usage', {}), j.get('model')
    if '429' in derniere:
        raise QuotaEpuise(derniere)
    raise RuntimeError(f'Échec après {MAX_TENTATIVES} tentatives : {derniere}')


###################
# VALIDATION DE LA SORTIE DU JUGE
###################

def extraire_json(texte):
    texte = re.sub(r'<think>.*?</think>', '', texte, flags=re.S).strip()
    texte = re.sub(r'^```(?:json)?\s*|\s*```$', '', texte, flags=re.I).strip()
    try:
        return json.loads(texte)
    except ValueError:
        a, b = texte.find('{'), texte.rfind('}')
        if a < 0 or b <= a:
            raise ValueError('aucun objet JSON dans la réponse')
        return json.loads(texte[a:b + 1])


def note(valeur, nom, nullable=False):
    if valeur is None or (isinstance(valeur, str) and valeur.strip().casefold() in ('', 'null', 'n/a', 'na', 'none')):
        if nullable:
            return None
        raise ValueError(f'note manquante : {nom}')
    if isinstance(valeur, bool):
        raise ValueError(f'note invalide : {nom}')
    try:
        v = float(str(valeur).replace(',', '.'))
    except ValueError:
        raise ValueError(f'note invalide : {nom}={valeur!r}')
    if not v.is_integer() or not 1 <= v <= 5:
        raise ValueError(f'note hors de 1 à 5 : {nom}={valeur!r}')
    return int(v)


VERDICTS = {'correcte': 'correcte', 'correct': 'correcte', 'incorrecte': 'incorrecte', 'incorrect': 'incorrecte',
            'non_verifiable': 'non_verifiable', 'non verifiable': 'non_verifiable',
            'non vérifiable': 'non_verifiable', 'non-verifiable': 'non_verifiable'}


def valider(contenu, profil):
    """Contrôle strict du JSON du juge. Lève ValueError si la sortie est inutilisable."""
    r = extraire_json(contenu)
    if not isinstance(r, dict):
        raise ValueError('la réponse n\'est pas un objet JSON')
    aucun = str(profil).strip().casefold() == 'aucun'
    notes_brutes = r.get('notes')
    compl_brutes = r.get('notes_complementaires')
    if not isinstance(notes_brutes, dict) or not isinstance(compl_brutes, dict):
        raise ValueError('blocs notes / notes_complementaires absents')
    notes = {}
    for c in NOTES_REQUISES:
        if c == 'adequation_profil':
            v = note(notes_brutes.get(c), c, nullable=True)
            if aucun:
                v = None                                  # pas de destinataire : critère non applicable
            elif v is None:
                raise ValueError('adequation_profil manquante pour un profil défini')
            notes[c] = v
        else:
            notes[c] = note(notes_brutes.get(c), c)
    compl = {c: note(compl_brutes.get(c), c) for c in NOTES_COMPL}
    aff = r.get('affirmations')
    if not isinstance(aff, list) or not aff:
        raise ValueError('liste d\'affirmations vide ou absente')
    affirmations = []
    for a in aff:
        if not isinstance(a, dict):
            raise ValueError('affirmation mal formée')
        texte = str(a.get('texte') or a.get('affirmation') or '').strip()
        verdict = VERDICTS.get(str(a.get('verdict', '')).strip().casefold())
        if not texte or verdict is None:
            raise ValueError(f"affirmation invalide : {a!r}"[:200])
        affirmations.append({'texte': texte, 'verdict': verdict})
    erreurs = r.get('erreurs_graves', [])
    if not isinstance(erreurs, list):
        raise ValueError('erreurs_graves doit être une liste')
    just = r.get('justifications') if isinstance(r.get('justifications'), dict) else {}
    ok = sum(a['verdict'] == 'correcte' for a in affirmations)
    ko = sum(a['verdict'] == 'incorrecte' for a in affirmations)
    return {'notes': notes, 'notes_complementaires': compl, 'affirmations': affirmations,
            'erreurs_graves': [str(e).strip() for e in erreurs if str(e).strip()],
            'justifications': {k: str(v)[:600] for k, v in just.items()},
            'commentaire': str(r.get('commentaire', ''))[:1000],
            # Score de cohérence calculé par nous (et non par le juge) : correctes / (correctes + incorrectes)
            'coherence': round(ok / (ok + ko), 4) if ok + ko else None}


###################
# EXPORT
###################

def exporter(generations, fournisseur, modele, version):
    """Table finale : une évaluation par génération, uniquement avec la version et le modèle courants du juge."""
    attendues = {cle_gen(g) for g in generations}
    lignes = ([json.loads(l) for l in JOURNAL.read_text(encoding='utf-8').splitlines() if l.strip()]
              if JOURNAL.exists() else [])
    table = {}
    for l in lignes:
        if (not l.get('erreur') and l.get('resultat') and l.get('version_juge') == version
                and l.get('modele_juge') == modele):
            k = (l['id_test'], l['methode_xai'], l['generateur'], l['niveau'], l['profil'])
            if k in attendues:
                table[k] = l                                  # la dernière évaluation valide l'emporte
    finales = []
    for l in table.values():
        finales.append({'id_test': l['id_test'], 'methode_xai': l['methode_xai'], 'niveau': l['niveau'],
                        'profil': l['profil'], 'generateur': l['generateur'], **l['resultat'],
                        'juge': {'fournisseur': l['fournisseur_juge'], 'modele': l['modele_juge'],
                                 'version_prompt': l['version_juge'], 'date_utc': l['date_utc']}})
    with EVALUATIONS.open('w', encoding='utf-8') as f:
        for e in finales:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')
    plat = []
    for e in finales:
        v = [a['verdict'] for a in e['affirmations']]
        plat.append({'id_test': e['id_test'], 'methode_xai': e['methode_xai'], 'niveau': e['niveau'],
                     'profil': e['profil'], 'generateur': e['generateur'], **e['notes'], **e['notes_complementaires'],
                     'coherence': e['coherence'], 'n_affirmations': len(v), 'n_correctes': v.count('correcte'),
                     'n_incorrectes': v.count('incorrecte'), 'n_non_verifiables': v.count('non_verifiable'),
                     'n_erreurs_graves': len(e['erreurs_graves'])})
    pd.DataFrame(plat).to_csv(SORTIE / 'evaluations.csv', index=False, encoding='utf-8-sig')
    # Le total attendu ne dépend pas des options de l'exécution : toutes les générations de l'étape 7.
    print(f'\nExport : {len(finales)} / {len(attendues)} évaluations réussies -> {EVALUATIONS}')
    for g in sorted({g['generateur'] for g in generations}):
        n = sum(1 for e in finales if e['generateur'] == g)
        tot = sum(1 for g2 in generations if g2['generateur'] == g)
        print(f'   {g:<11} {n:>4} / {tot}')
    manquantes = len(attendues) - len(finales)
    print(f'{manquantes} manquantes : relancer le script (le cache évite de refaire les appels réussis).'
          if manquantes else 'Campagne terminée : toutes les générations sont évaluées.')


###################
# MAIN
###################

def main():
    ap = argparse.ArgumentParser(description='Etape 8 : évaluation par un LLM-juge')
    ap.add_argument('--generations', default=str(GENERATIONS), help="Fichier JSONL de l'étape 7")
    ap.add_argument('--echantillon', default=None,
                    help='Classeur Excel des explications annotées à la main : ne juger que celles-ci')
    ap.add_argument('--generateur', default=None, help='Ne juger que les explications de ce générateur')
    ap.add_argument('--limit', type=int, default=None, help="Nombre maximal d'explications à traiter")
    ap.add_argument('--max-appels', type=int, default=None, help="Plafond d'appels API réels (le cache ne compte pas)")
    ap.add_argument('--max-tokens', type=int, default=MAX_TOKENS)
    ap.add_argument('--delay', type=float, default=2.0, help='Pause (s) après chaque appel API réel')
    ap.add_argument('--dry-run', action='store_true', help='Affiche le prompt du juge sans appeler d\'API')
    args = ap.parse_args()

    SORTIE.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    fournisseur, modele = configurer()
    if not args.dry_run and not os.getenv(FOURNISSEURS[fournisseur]['cle']):
        raise SystemExit(f"{FOURNISSEURS[fournisseur]['cle']} absente de .env (voir .env.Template)")
    prompts = charger_prompts()
    version = prompts['version']
    generations = charger_generations(args.generations)
    verifier_independance(fournisseur, modele, generations)

    a_juger = generations
    if args.echantillon:
        trouves, problemes = associer_echantillon(args.echantillon, generations)
        for p in problemes:
            print('[IGNORE]', p)
        cles = {cle_gen(g) for g in trouves.values()}
        a_juger = [g for g in generations if cle_gen(g) in cles]
        print(f"Échantillon : {len(a_juger)} explications retrouvées sur {len(trouves) + len(problemes)}")
    if args.generateur:
        a_juger = [g for g in a_juger if g['generateur'] == args.generateur]
    if args.limit:
        a_juger = a_juger[:args.limit]
    print(f"Juge : {fournisseur} / {modele} | prompts {version} | {len(a_juger)} explications à traiter "
          f"(sur {len(generations)} au total)")

    if args.dry_run:
        g = a_juger[0]
        print(f"\n=========== SYSTEME ===========\n{prompts['systeme']}\n"
              f"\n=========== UTILISATEUR (id {g['id_test']}, {g['methode_xai']}, profil {g['profil']}) ===========\n"
              f"{message_utilisateur(prompts, g)}")
        return

    deja = set()
    if JOURNAL.exists():
        for l in JOURNAL.read_text(encoding='utf-8').splitlines():
            if l.strip():
                r = json.loads(l)
                if not r.get('erreur') and r.get('cle_cache'):
                    deja.add(r['cle_cache'])

    appels, desactives = 0, set()
    with requests.Session() as session, JOURNAL.open('a', encoding='utf-8') as journal:
        try:
            for g in a_juger:
                utilisateur = message_utilisateur(prompts, g)
                id_txt = f"{g['id_test']} | {g['methode_xai']} | {g['profil']}"
                if utilisateur is None:
                    print(f'[IGNORE] {id_txt} : blocs de référence absents du prompt de l\'étape 7')
                    continue
                signature = json.dumps([version, fournisseur, modele, prompts['systeme'], utilisateur, TEMPERATURE,
                                        args.max_tokens], ensure_ascii=False)
                cle = hashlib.sha256(signature.encode('utf-8')).hexdigest()
                fichier = CACHE / f'{cle}.json'
                depuis_cache, erreur, resultat, brut, usage, reel = fichier.exists(), None, None, '', {}, None
                try:
                    if depuis_cache:
                        c = json.loads(fichier.read_text(encoding='utf-8'))
                        resultat, brut, usage, reel = c['resultat'], c.get('brut', ''), c.get('usage', {}), c.get('modele_reel')
                    else:
                        if args.max_appels is not None and appels >= args.max_appels:
                            raise Plafond()
                        message, motif = utilisateur, None
                        for essai in range(2):                # 1 seconde chance si le JSON est invalide
                            brut, usage, reel = appeler(fournisseur, modele, prompts['systeme'], message,
                                                        args.max_tokens, session, desactives)
                            appels += 1
                            try:
                                resultat = valider(brut, g['profil'])
                                break
                            except ValueError as exc:
                                motif = str(exc)
                                message = (utilisateur + f"\n\nTa réponse précédente était invalide ({motif}). "
                                           "Réponds uniquement avec l'objet JSON demandé.")
                        if resultat is None:
                            raise ValueError(f'sortie du juge invalide : {motif}')
                        fichier.write_text(json.dumps({'resultat': resultat, 'brut': brut, 'usage': usage,
                                                       'modele_reel': reel}, ensure_ascii=False), encoding='utf-8')
                        time.sleep(args.delay)
                except (Plafond, QuotaEpuise):
                    raise
                except Exception as exc:
                    erreur = str(exc)
                if not (depuis_cache and cle in deja and not erreur):
                    journal.write(json.dumps({
                        'id_test': g['id_test'], 'methode_xai': g['methode_xai'], 'niveau': g['niveau'],
                        'profil': g['profil'], 'generateur': g['generateur'],
                        'fournisseur_juge': fournisseur, 'modele_juge': modele, 'modele_reel': reel,
                        'date_utc': datetime.now(timezone.utc).isoformat(), 'temperature': TEMPERATURE,
                        'max_tokens': args.max_tokens, 'version_juge': version, 'cache_hit': depuis_cache,
                        'cle_cache': cle, 'prompt_systeme': prompts['systeme'], 'prompt_utilisateur': utilisateur,
                        'reponse_brute': brut, 'resultat': resultat, 'erreur': erreur, 'usage': usage},
                        ensure_ascii=False, default=str) + '\n')
                    journal.flush()
                    if not erreur:
                        deja.add(cle)
                etat = f'ERREUR : {erreur[:150]}' if erreur else ('cache' if depuis_cache else 'OK')
                print(f'{id_txt} | {g["generateur"]} | {g["niveau"]} | {etat}', flush=True)
        except Plafond:
            print(f'Plafond de {args.max_appels} appels atteint : arrêt.')
        except QuotaEpuise as exc:
            print(f'*** Quota épuisé pour {fournisseur} : arrêt ({exc}). Relancer plus tard.')

    exporter(generations, fournisseur, modele, version)


if __name__ == '__main__':
    main()
=======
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
>>>>>>> 40d6433e08268c2cf5b658020afae5cd449e1879
