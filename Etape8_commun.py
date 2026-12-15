#####################################################################################################################
# Etape 8 - Fonctions communes au juge (Etape8_juge.py) et au calcul des indicateurs (Calcul_indicateurs_Etape8_5.py)
#   - lecture des générations de l'étape 7 (steps_output/etape7_generations.jsonl)
#   - rapprochement du classeur des 30 explications annotées à la main avec ces générations
#   - correspondance entre les critères du classeur Excel et ceux du juge / du tableau de bord
#####################################################################################################################
import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
STEPS = BASE / 'steps_output'
GENERATIONS = STEPS / 'etape7_generations.jsonl'
EVALUATIONS = STEPS / 'etape8_evaluations.jsonl'            # fichier lu par le tableau de bord

# Suffixe de colonne Excel (H1_<suffixe>, H2_<suffixe>) -> (bloc dans l'évaluation du juge, clé, libellé)
# Les 5 premiers sont les critères minimaux du sujet (tableau 1) et les clés du tableau de bord ;
# les 3 derniers sont les critères supplémentaires de votre grille d'origine.
CRITERES_HUMAINS = {
    'Fidelite_XAI': ('notes', 'fidelite', 'Fidélité à la sortie XAI'),
    'Fidelite_factuelle': ('notes', 'absence_hallucination', "Absence d'hallucination"),
    'Respect_theorie_domaine': ('notes', 'respect_domaine', 'Respect de la théorie du domaine'),
    'Adaptation_destinataire': ('notes', 'adequation_profil', 'Adéquation au profil'),
    'Actionnabilite': ('notes', 'actionnabilite', 'Actionnabilité'),
    'Completude': ('notes_complementaires', 'completude', 'Complétude'),
    'Lisibilite': ('notes_complementaires', 'lisibilite', 'Lisibilité'),
    'Prudence': ('notes_complementaires', 'prudence', 'Prudence'),
}


def norm_txt(s):
    """Texte comparable : espaces et retours à la ligne uniformisés, sans casse."""
    # '_x000D_' = retour chariot \r échappé par openpyxl/pandas dans un fichier Excel
    return ' '.join(str(s).replace('_x000D_', ' ').split()).casefold()


def norm_methode(m):
    m = str(m).strip().casefold()
    return 'dice' if m.startswith(('dice', 'contre')) else m


def cle_gen(r):
    """Clé d'une génération, identique à celle lue par le tableau de bord."""
    return (int(r['id_test']), r['methode_xai'], r['generateur'], r['niveau'], r['profil'])


def charger_generations(chemin=GENERATIONS):
    """Générations réussies de l'étape 7 (une par combinaison ; la dernière écrite l'emporte)."""
    if not Path(chemin).exists():
        raise SystemExit(f'Fichier introuvable : {chemin} (lancer d\'abord l\'étape 7)')
    table = {}
    for ligne in Path(chemin).read_text(encoding='utf-8').splitlines():
        if not ligne.strip():
            continue
        r = json.loads(ligne)
        if r.get('erreur') or not str(r.get('reponse', '')).strip():
            continue
        table[cle_gen(r) + (r.get('modele'),)] = r
    return list(table.values())


def associer_echantillon(classeur, gens, feuille='Textes_a_evaluer'):
    """Relie chaque ID_explication du classeur à sa génération (texte + méta-données identiques).

    Renvoie (dict ID_explication -> génération, liste des problèmes rencontrés)."""
    textes = pd.read_excel(classeur, sheet_name=feuille).fillna('')
    index = {}
    for g in gens:
        k = (norm_txt(g['reponse']), norm_txt(g['generateur']), norm_methode(g['methode_xai']),
             norm_txt(g['niveau']), norm_txt(g['profil']))
        index.setdefault(k, []).append(g)
    trouves, problemes = {}, []
    for _, t in textes.iterrows():
        ident = str(t['ID_explication']).strip()
        k = (norm_txt(t['Texte_genere']), norm_txt(t['Generateur']), norm_methode(t['Methode_XAI']),
             norm_txt(t['Niveau']), norm_txt(t['Profil']))
        candidats = index.get(k, [])
        if len(candidats) == 1:
            trouves[ident] = candidats[0]
        else:
            problemes.append(f'{ident} : {len(candidats)} génération(s) correspondante(s)')
    return trouves, problemes


def charger_evaluations(chemin=EVALUATIONS):
    """Évaluations du juge, indexées par clé de génération."""
    if not Path(chemin).exists():
        return {}
    out = {}
    for ligne in Path(chemin).read_text(encoding='utf-8').splitlines():
        if ligne.strip():
            r = json.loads(ligne)
            out[cle_gen(r)] = r
    return out
