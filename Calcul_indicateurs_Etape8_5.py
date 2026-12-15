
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
