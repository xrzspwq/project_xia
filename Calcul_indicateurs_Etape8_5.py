<<<<<<< HEAD
#####################################################################################################################
# ETAPE 8.5 : Validation du juge par les annotateurs humains
#   - accord entre les deux annotateurs humains (H1, H2), par critère et global
#   - accord entre les humains et le juge, PAR CRITÈRE, avec le biais signé (juge - humains) :
#     un biais positif = juge trop indulgent sur ce critère
#
# Entrées :
#   Etape8_5_Notes_pre_remplies.xlsx (ou Etape8_5_Notes_avec_Juge.xlsx)
#       feuille 'Notes_a_remplir'  : colonnes ID_explication, H1_<critère>, H2_<critère> (notes de 1 à 5, N/A possible)
#       feuille 'Textes_a_evaluer' : ID_explication, Texte_genere, Generateur, Methode_XAI, Niveau, Profil
#   steps_output/etape7_generations.jsonl   générations de l'étape 7 (pour retrouver chaque explication)
#   steps_output/evaluations.jsonl          notes du juge (produites par Etape8_juge.py)
#
# Sortie : Analyse_indicateurs_Etape8_5.xlsx
#
# Les notes du juge sont lues dans evaluations.jsonl : il est inutile (et déconseillé, pour que les annotateurs
# restent à l'aveugle) de les copier dans le classeur que remplissent H1 et H2.
#
# Utilisation : python Calcul_indicateurs_Etape8_5.py [--notes FICHIER.xlsx]
#####################################################################################################################
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from Etape8_commun import (BASE, CRITERES_HUMAINS, associer_echantillon, charger_evaluations, charger_generations,
                           cle_gen)

SORTIE = BASE / 'Analyse_indicateurs_Etape8_5.xlsx'
CANDIDATS = ['Etape8_5_Notes_avec_Juge.xlsx', 'Etape8_5_Notes_pre_remplies.xlsx']
REQUIS = ['Fidelite_XAI', 'Fidelite_factuelle', 'Respect_theorie_domaine', 'Adaptation_destinataire', 'Actionnabilite']
SEUIL_BIAIS = 0.5                    # |biais| >= 0,5 point : juge nettement indulgent ou sévère


def kappa(a, b):
    """Kappa pondéré quadratique sur l'échelle fixe 1 à 5."""
    if len(a) < 2:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            v = float(cohen_kappa_score(list(a), list(b), weights='quadratic', labels=[1, 2, 3, 4, 5]))
        except (ValueError, ZeroDivisionError):
            return np.nan
    return v if np.isfinite(v) else np.nan


def rho(a, b):
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:     # corrélation indéfinie si une série est constante
        return np.nan
    v = spearmanr(a, b).statistic
    return float(v) if np.isfinite(v) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--notes', default=None, help='Classeur Excel des notes (H1, H2)')
    args = ap.parse_args()
    entree = Path(args.notes) if args.notes else next((BASE / c for c in CANDIDATS if (BASE / c).exists()), None)
    if entree is None or not entree.exists():
        raise SystemExit(f'Classeur des notes introuvable (cherché : {", ".join(CANDIDATS)})')

    gens = charger_generations()
    evals = charger_evaluations()
    if not evals:
        raise SystemExit('steps_output/evaluations.jsonl absent ou vide : lancer d\'abord Etape8_juge.py '
                         '(par exemple avec --echantillon sur ce classeur)')
    notes = pd.read_excel(entree, sheet_name='Notes_a_remplir')
    trouves, problemes = associer_echantillon(entree, gens)

    criteres = [s for s in CRITERES_HUMAINS if f'H1_{s}' in notes.columns and f'H2_{s}' in notes.columns]
    absents = [s for s in CRITERES_HUMAINS if s not in criteres]
    if not criteres:
        raise SystemExit('Aucune paire de colonnes H1_<critère> / H2_<critère> trouvée dans la feuille Notes_a_remplir')
    for s in absents:
        marque = ' (critère minimal du sujet)' if s in REQUIS else ''
        print(f'Pas de colonnes H1_{s} / H2_{s} : critère non validé par les humains{marque}')

    lignes, non_appariees = [], list(problemes)
    for _, r in notes.iterrows():
        ident = str(r['ID_explication']).strip()
        gen = trouves.get(ident)
        if gen is None:
            continue
        ev = evals.get(cle_gen(gen))
        if ev is None:
            non_appariees.append(f'{ident} : pas encore évaluée par le juge')
            continue
        for s in criteres:
            bloc, cle, libelle = CRITERES_HUMAINS[s]
            lignes.append({'ID_explication': ident, 'Niveau': gen['niveau'], 'Methode_XAI': gen['methode_xai'],
                           'Generateur': gen['generateur'], 'Profil': gen['profil'], 'Critère': libelle, 'Suffixe': s,
                           'H1': pd.to_numeric(r[f'H1_{s}'], errors='coerce'),
                           'H2': pd.to_numeric(r[f'H2_{s}'], errors='coerce'),
                           'Juge': pd.to_numeric(ev[bloc].get(cle), errors='coerce')})
    paires = pd.DataFrame(lignes)
    if paires.empty:
        raise SystemExit('Aucune explication du classeur n\'a été retrouvée avec une évaluation du juge')
    paires['Moyenne_H1_H2'] = paires[['H1', 'H2']].mean(axis=1, skipna=False)
    paires['Ecart_Juge_moins_Humains'] = paires['Juge'] - paires['Moyenne_H1_H2']     # signé : > 0 = juge plus indulgent

    par_critere, juge_vs_humains = [], []
    for s in criteres:
        libelle = CRITERES_HUMAINS[s][2]
        p = paires[paires['Suffixe'] == s]
        hh = p.dropna(subset=['H1', 'H2'])
        a, b = hh['H1'].astype(int).to_numpy(), hh['H2'].astype(int).to_numpy()
        par_critere.append({'Critère': libelle, 'N paires H1-H2': len(a),
                            'Moyenne H1': a.mean() if len(a) else np.nan, 'Moyenne H2': b.mean() if len(a) else np.nan,
                            'Écart absolu moyen': np.abs(a - b).mean() if len(a) else np.nan,
                            'Accord exact (%)': (a == b).mean() * 100 if len(a) else np.nan,
                            'Accord à ±1 (%)': (np.abs(a - b) <= 1).mean() * 100 if len(a) else np.nan,
                            'Kappa pondéré quadratique': kappa(a, b), 'Spearman': rho(a, b)})
        t = p.dropna(subset=['H1', 'H2', 'Juge'])
        if t.empty:
            juge_vs_humains.append({'Critère': libelle, 'N notes': 0})
            continue
        h1, h2, j = t['H1'].astype(int).to_numpy(), t['H2'].astype(int).to_numpy(), t['Juge'].astype(int).to_numpy()
        hm = (h1 + h2) / 2
        biais = float((j - hm).mean())
        juge_vs_humains.append({
            'Critère': libelle, 'N notes': len(j), 'Moyenne humains': hm.mean(), 'Moyenne juge': j.mean(),
            'Biais signé (juge − humains)': biais, 'Écart absolu moyen': np.abs(j - hm).mean(),
            'Juge plus indulgent (%)': (j - hm > SEUIL_BIAIS).mean() * 100,
            'Juge plus sévère (%)': (j - hm < -SEUIL_BIAIS).mean() * 100,
            'Spearman (juge, moyenne humaine)': rho(j.tolist(), hm.tolist()),
            'Kappa juge-H1': kappa(j, h1), 'Kappa juge-H2': kappa(j, h2),
            'Lecture': 'Juge indulgent' if biais >= SEUIL_BIAIS else ('Juge sévère' if biais <= -SEUIL_BIAIS else 'Proche des humains')})
    par_critere, juge_vs_humains = pd.DataFrame(par_critere), pd.DataFrame(juge_vs_humains)

    hh = paires.dropna(subset=['H1', 'H2'])
    a, b = hh['H1'].astype(int).to_numpy(), hh['H2'].astype(int).to_numpy()
    tt = paires.dropna(subset=['H1', 'H2', 'Juge'])
    j, h1, h2 = tt['Juge'].astype(int).to_numpy(), tt['H1'].astype(int).to_numpy(), tt['H2'].astype(int).to_numpy()
    hm = (h1 + h2) / 2
    n_expl = paires['ID_explication'].nunique()
    synthese = pd.DataFrame([
        ['Fichier des notes', entree.name], ['Explications retrouvées avec une évaluation du juge', n_expl],
        ['Critères validés par les humains', ', '.join(CRITERES_HUMAINS[s][2] for s in criteres)],
        ['Critères sans annotation humaine', ', '.join(CRITERES_HUMAINS[s][2] for s in absents) or 'aucun'],
        [None, None], ['ACCORD ENTRE HUMAINS (H1, H2), tous critères regroupés', 'Valeur'],
        ['Kappa pondéré quadratique', kappa(a, b)], ['Spearman', rho(a.tolist(), b.tolist())],
        ['Accord exact', np.mean(a == b) if len(a) else np.nan],
        ['Accord à ±1 point', np.mean(np.abs(a - b) <= 1) if len(a) else np.nan],
        ['Nombre de paires de notes', len(a)], [None, None],
        ['JUGE CONTRE HUMAINS, tous critères regroupés', 'Valeur'],
        ['Biais signé moyen (juge − moyenne H1-H2)', float((j - hm).mean()) if len(j) else np.nan],
        ['Écart absolu moyen', float(np.abs(j - hm).mean()) if len(j) else np.nan],
        ['Spearman (juge, moyenne humaine)', rho(j.tolist(), hm.tolist())],
        ['Kappa juge-H1', kappa(j, h1)], ['Kappa juge-H2', kappa(j, h2)],
        ['Nombre de notes appariées', len(j)], [None, None],
        ['Précautions', 'Les critères d\'une même explication ne sont pas indépendants : résultats descriptifs. '
                        'Le détail par critère (feuille Juge_vs_humains) est le résultat à discuter.'],
        ['Lecture du biais', 'Biais positif : le juge note plus haut que les humains (indulgence). '
                             f'Seuil retenu : ±{SEUIL_BIAIS} point.']], columns=['Indicateur', 'Valeur'])

    with pd.ExcelWriter(SORTIE, engine='openpyxl') as w:
        synthese.to_excel(w, sheet_name='Synthese', index=False)
        par_critere.to_excel(w, sheet_name='Humains_H1_H2', index=False)
        juge_vs_humains.to_excel(w, sheet_name='Juge_vs_humains', index=False)
        paires.drop(columns=['Suffixe']).to_excel(w, sheet_name='Notes_appariees', index=False)
        pd.DataFrame({'Problème': non_appariees or ['aucun']}).to_excel(w, sheet_name='Non_appariees', index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = 'A2'
            if ws.max_row > 1:
                ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color='FFFFFF')
                cell.fill = PatternFill('solid', fgColor='29465B')
                cell.alignment = Alignment(wrap_text=True, vertical='center')
            for col in ws.columns:
                ws.column_dimensions[get_column_letter(col[0].column)].width = min(
                    max(max(len(str(c.value)) if c.value is not None else 0 for c in col) + 2, 12), 55)
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(vertical='top', wrap_text=True)
                    if isinstance(cell.value, float):
                        cell.number_format = '0.00'

    pd.set_option('display.width', 220)
    print(f'Classeur créé : {SORTIE}')
    print(f'\nExplications analysées : {n_expl} | critères : {len(criteres)}')
    print('\nHumains H1-H2 par critère :')
    print(par_critere[['Critère', 'N paires H1-H2', 'Accord exact (%)', 'Kappa pondéré quadratique', 'Spearman']].round(2).to_string(index=False))
    print('\nJuge contre humains par critère :')
    print(juge_vs_humains[['Critère', 'N notes', 'Biais signé (juge − humains)', 'Spearman (juge, moyenne humaine)', 'Lecture']].round(2).to_string(index=False))
    if non_appariees:
        print(f'\n{len(non_appariees)} explication(s) non appariée(s) : voir la feuille Non_appariees')


if __name__ == '__main__':
    main()
=======

##############################################
# Etape 8 - Calcul des indicateurs de l'étape
# Accord H1-H2 et comparaison au juge Groq
# Attend 1 fichier en entrée: 
# 	Etape8_5_Notes_avec_Juge.xlsx
##############################################


from pathlib import Path                         # Chemins des fichiers.
import numpy as np                                # Calculs numeriques.
import pandas as pd                               # Lecture et ecriture Excel.
from scipy.stats import spearmanr                 # Correlation de Spearman.
from sklearn.metrics import cohen_kappa_score     # Kappa pondere de Cohen.
from openpyxl.styles import Font, PatternFill, Alignment  # Presentation Excel.
from openpyxl.utils import get_column_letter      # Lettres des colonnes Excel.

BASE = Path(__file__).resolve().parent            # Dossier du script.
ENTREE = BASE / 'Etape8_5_Notes_avec_Juge.xlsx'    # Classeur des notes.
SORTIE = BASE / 'Analyse_indicateurs_Etape8_5.xlsx'  # Classeur de resultats.

# Noms des six criteres et suffixes des colonnes H1_, H2_ et Juge_.
CRITERES = [('Fidélité factuelle', 'Fidelite_factuelle'), ('Fidélité XAI', 'Fidelite_XAI'),
            ('Complétude', 'Completude'), ('Lisibilité', 'Lisibilite'),
            ('Adaptation au destinataire', 'Adaptation_destinataire'), ('Prudence', 'Prudence')]

# Deux petites fonctions pour les cas ou une statistique n'est pas calculable.
def kappa(a, b):                                   # Kappa quadratique pondere.
    if not len(a): return np.nan                   # Aucune paire disponible.
    try: return float(cohen_kappa_score(a, b, weights='quadratic'))  # Calcule le kappa.
    except (ValueError, ZeroDivisionError): return np.nan  # Kappa indefini.

def rho(a, b):                                     # Correlation de Spearman.
    if len(a) < 2: return np.nan                    # Au moins deux paires necessaires.
    valeur = spearmanr(a, b).statistic              # Calcule la correlation.
    return float(valeur) if np.isfinite(valeur) else np.nan  # Evite les valeurs invalides.

if not ENTREE.exists(): raise SystemExit(f'Fichier introuvable : {ENTREE}')  # Controle la source.
df = pd.read_excel(ENTREE, sheet_name='Notes_a_remplir')  # Lit les notes du classeur.
meta = ['ID_explication', 'Niveau', 'Methode_XAI', 'Generateur', 'Profil']  # Colonnes descriptives.
colonnes = meta + [f'{p}_{s}' for _, s in CRITERES for p in ('H1', 'H2', 'Juge')]  # Colonnes requises.
manquantes = [c for c in colonnes if c not in df.columns]  # Cherche les colonnes absentes.
if manquantes: raise SystemExit('Colonnes absentes : ' + ', '.join(manquantes))  # Arrete si necessaire.

lignes = []                                        # Notes appariees, critere par critere.
resume = []                                        # Statistiques pour chaque critere.
for nom, suffixe in CRITERES:                      # Traite les six criteres.
    h1 = pd.to_numeric(df['H1_' + suffixe], errors='coerce')  # Notes H1, N/A devient NaN.
    h2 = pd.to_numeric(df['H2_' + suffixe], errors='coerce')  # Notes H2.
    juge = pd.to_numeric(df['Juge_' + suffixe], errors='coerce')  # Notes Groq.
    masque = h1.notna() & h2.notna()               # Garde seulement les paires humaines.
    a, b = h1[masque].astype(int), h2[masque].astype(int)  # Notes humaines appariées.
    ecart = (a - b).abs()                          # Ecarts absolus H1-H2.
    resume.append({'Critère': nom, 'N paires H1-H2': len(a),  # Taille de l'echantillon.
        'Moyenne H1': a.mean(), 'Moyenne H2': b.mean(),  # Moyennes humaines.
        'Écart absolu moyen': ecart.mean(),         # Erreur absolue moyenne.
        'Accord exact (%)': (a == b).mean() * 100,  # Pourcentage de notes identiques.
        'Kappa pondéré quadratique': kappa(a.tolist(), b.tolist()),  # Kappa.
        'Spearman': rho(a.tolist(), b.tolist())})  # Correlation.
    for i in df.index[masque]:                     # Conserve chaque paire de notes.
        m = (a.loc[i] + b.loc[i]) / 2              # Moyenne H1-H2 pour cette note.
        j = juge.loc[i]                            # Note du juge, si disponible.
        lignes.append([*[df.loc[i, c] for c in meta], nom, int(a.loc[i]), int(b.loc[i]), m,
                       int(j) if pd.notna(j) else None,
                       abs(m - j) if pd.notna(j) else None])  # Ecarts juge-humains.

paires = pd.DataFrame(lignes, columns=meta + ['Critère', 'H1', 'H2', 'Moyenne_H1_H2',
                                              'Juge', 'Ecart_abs_Juge_vs_Humains'])  # Tableau detaille.
a, b = paires['H1'].to_numpy(), paires['H2'].to_numpy()  # Toutes les notes humaines.
e = np.abs(a - b)                                  # Ecarts humains globaux.
avec_juge = paires.dropna(subset=['Juge'])         # Garde les triplets complets.
h = avec_juge['Moyenne_H1_H2'].to_numpy()           # Moyennes humaines disponibles.
j = avec_juge['Juge'].to_numpy()                    # Notes du juge correspondantes.

# Les memes indicateurs globaux que dans le programme initial.
s = {'kappa_global': kappa(a.tolist(), b.tolist()), 'spearman_global': rho(a, b),
     'accord_exact': np.mean(a == b) if len(a) else np.nan,
     'accord_un_point': np.mean(e <= 1) if len(e) else np.nan,
     'ecart_moyen_humain': e.mean() if len(e) else np.nan,
     'n_paires_humaines': len(a), 'rho_juge': rho(h, j),
     'kappa_juge': kappa(np.rint(h).astype(int).tolist(), j.astype(int).tolist()),
     'mae_juge': np.abs(h - j).mean() if len(h) else np.nan,
     'moyenne_humaine': h.mean() if len(h) else np.nan,
     'moyenne_juge': j.mean() if len(j) else np.nan, 'n_paires_juge': len(h)}  # Synthese.

synthese = [                                       # Lignes de la feuille Synthese.
    ['Analyse de l’accord inter-évaluateurs – Étape 8.5', None],
    ['Fichier source', ENTREE.name],
    ['Échantillon humain', f"{df[[f'H1_{x}' for _, x in CRITERES]].notna().any(axis=1).sum()} lignes avec au moins une note H1 ; {len(a)} paires de notes critère par critère."],
    ['Périmètre', 'Les valeurs N/A et les cellules vides sont exclues des calculs concernés.'],
    [None, None], ['Indicateur H1-H2', 'Valeur'],
    ['Kappa de Cohen pondéré (quadratique)', s['kappa_global']],
    ['Corrélation de Spearman', s['spearman_global']],
    ['Accord exact', s['accord_exact']], ['Accord à ±1 point', s['accord_un_point']],
    ['Écart absolu moyen (points)', s['ecart_moyen_humain']],
    ['Nombre de paires', s['n_paires_humaines']], [None, None],
    ['Comparaison juge Groq vs moyenne H1-H2', 'Valeur'],
    ['Spearman (notes appariées)', s['rho_juge']],
    ['Kappa pondéré quadratique (moyenne humaine arrondie)', s['kappa_juge']],
    ['Écart absolu moyen (points)', s['mae_juge']],
    ['Moyenne humaine (notes appariées)', s['moyenne_humaine']],
    ['Moyenne juge (notes appariées)', s['moyenne_juge']],
    ['Nombre de notes appariées', s['n_paires_juge']], [None, None],
    ['Précaution d’interprétation', 'Les six critères sont regroupés : les observations ne sont pas indépendantes. Résultats descriptifs.'],
    ['Précaution juge', 'Pour le kappa, la moyenne H1-H2 est arrondie à l’entier le plus proche.']]

with pd.ExcelWriter(SORTIE, engine='openpyxl') as writer:  # Cree le classeur de sortie.
    pd.DataFrame(synthese).to_excel(writer, sheet_name='Synthese', index=False, header=False)  # Synthese.
    pd.DataFrame(resume).to_excel(writer, sheet_name='Par_critere', index=False)  # Statistiques detaillees.
    paires.to_excel(writer, sheet_name='Notes_appariees', index=False)  # Toutes les paires.
    for ws in writer.book.worksheets:              # Met en forme les trois feuilles.
        ws.freeze_panes = 'A2'                      # Fige la premiere ligne.
        if ws.max_row > 1: ws.auto_filter.ref = ws.dimensions  # Active les filtres.
        for cell in ws[1]:                         # Met en valeur les titres.
            cell.font = Font(bold=True, color='FFFFFF')  # Texte blanc et gras.
            cell.fill = PatternFill('solid', fgColor='29465B')  # Fond bleu.
            cell.alignment = Alignment(wrap_text=True, vertical='center')  # Renvoi ligne.
        for col in ws.columns:                     # Ajuste la largeur des colonnes.
            lettre = get_column_letter(col[0].column)  # Numero vers lettre Excel.
            ws.column_dimensions[lettre].width = min(max(max(len(str(c.value)) if c.value is not None else 0 for c in col) + 2, 12), 55)  # Largeur limitee.
        for row in ws.iter_rows(min_row=2):        # Formate les autres cellules.
            for cell in row: cell.alignment = Alignment(vertical='top', wrap_text=True)  # Texte lisible.
    ws = writer.book['Synthese']                   # Selectionne la synthese.
    for n in [7, 8, 11, 15, 16, 17, 18, 19]: ws.cell(n, 2).number_format = '0.000'  # Decimales.
    for n in [9, 10]: ws.cell(n, 2).number_format = '0.0%'  # Pourcentages.

print('Classeur créé :', SORTIE)                   # Chemin du resultat.
print('Kappa H1-H2 :', s['kappa_global'])           # Accord pondere humain.
print('Spearman H1-H2 :', s['spearman_global'])     # Correlation humaine.
print('Spearman juge-humains :', s['rho_juge'])     # Correlation du juge.
print('Nombre de paires :', len(a))                # Nombre de notes comparees.
>>>>>>> 40d6433e08268c2cf5b658020afae5cd449e1879
