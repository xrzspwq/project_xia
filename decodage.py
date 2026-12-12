"""
######################################################
# decodage : codes em libelles lisibles  on les prend directement de datamean
#les libelles viennent du dictionnaire datamean directemtn et enfaitt je fait ceete etape apres avoir fait 5.4 .... je l'ai zape 
"""
import re
from Datatset_import import datamean, CATEGORIELLE, BINAIRE

#on reecrit juste de maniere a ce que ca soit plus lisible pour letape 6   "1-homme 0-femme" -> {1: "homme", 0: "femme"}
def lire_codes(texte):
    paires = re.findall(r"(\d+)-(.+?)(?=\s+\d+-|$)", texte)
    return {int(c): lib.strip() for c, lib in paires}

#un dictionnaire de codes par variable categorielle ou binaire
libelles = {col: lire_codes(datamean[col][0]) for col in CATEGORIELLE + BINAIRE}

#onremplace les code par leur libelle
def decoder(X):
    X = X.copy()
    for col, codes in libelles.items():
        X[col] = X[col].map(lambda v: codes.get(int(v), v))
    return X.rename(columns=lambda c: datamean[c][4])