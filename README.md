# Démocratiser l'explicabilité d'un modèle d'IA grâce aux LLMs

On entraîne un modèle qui prédit le décrochage étudiant, on explique ses prédictions avec trois méthodes XAI (SHAP, Anchors, contrefactuels DiCE), puis on fait traduire ces explications par trois LLMs pour des destinataires non experts (étudiant, famille, enseignant). Un LLM-juge indépendant évalue ensuite la fidélité des explications.

## Données

*Predict Students' Dropout and Academic Success* (UCI, id 697), 4 424 étudiants, 36 variables, cible `Target` ∈ {Dropout, Enrolled, Graduate}.
Licence CC BY 4.0. Source : Realinho et al. (2022), *Predicting Student Dropout and Academic Success*, Data 7(11):146, DOI [10.24432/C5MC89](https://doi.org/10.24432/C5MC89).

Les données sont téléchargées automatiquement par `Datatset_import.py` (package `ucimlrepo`) : il n'y a rien à télécharger à la main.

## Installation

Python 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install anchor-exp --no-deps
```

`anchor-exp` s'installe sans ses dépendances : il demande `spacy`, qui ne sert qu'à expliquer du texte. La bibliothèque `alibi` (autre option du sujet pour Anchors) n'est pas utilisée car elle n'est pas compatible avec Python 3.13.

## Configuration des clés API (étapes 7 et 8)

Copier `.env.example` en `.env` et y mettre ses clés :

```bash
cp .env.example .env
```

Le fichier `.env` est dans `.gitignore` : **aucune clé ne doit être poussée sur le dépôt**.

## Exécution, étape par étape

Toutes les graines aléatoires sont fixées (`random_state=42`, `np.random.seed(42)`, `random_seed=42`) : relancer un script redonne les mêmes résultats.

| Étape | Commande | Ce que ça fait | Sorties |
|---|---|---|---|
| 1-2 | `python3 Datatset_import.py` | chargement, dictionnaire des variables, analyse exploratoire, découpage 70/30, encodeurs | `steps_output/etape1_dic.csv`, `figures/bas_mat_corr_fr.png` |
| 3 | `python3 recherche_hp.py` | recherche d'hyperparamètres (GridSearchCV) pour 7 modèles | `All_hp_tested/hp_*.csv` |
| 3 | `python3 comparaison_modeles.py` | évaluation des 8 modèles, matrices de confusion, calibration | `steps_output/etape3_*.csv`, `figures/confusion_*.png`, `figures/calibration_dropout.png` |
| 4 | `python3 choix_modele.py` | équité entre groupes, tableau de décision | `steps_output/etape4_equite.csv`, `steps_output/etape4_decision.csv` |
| 5 | `python3 instance.py` | entraînement final de h, tirage des 15 + 3 instances, tableau décodé | `modeles/h.joblib`, `steps_output/etape5_*.csv` |
| 6 | `python3 explic.py` | SHAP, Anchors, DiCE, sérialisation des explications | `steps_output/etape6_shap.csv`, `etape6_anchors.csv`, `etape6_dice.csv`, `etape6_serialisation.json` |
| 7 | `python api_implementation.py --generateur groq --max-appels 225` `python api_implementation.py --generateur gemini --max-appels 225` `python api_implementation.py --generateur openrouter --max-appels 225` | génération des explications par les 3 LLMs (N1, N2, N3), avec cache et journal des appels | `Resultats_Etape7/`, `steps_output/etape7_generations.jsonl` |
| 8 | `python Etape8_juge.py --max-appels 675` | évaluation par le LLM-juge, validation humaine | `Resultats_Etape8/`, `steps_output/etape8_evaluations.jsonl` |
| 9 | `python3 Etape9_cas_usage_synthetique.py` | cas d'usage synthétique (un étudiant, trois destinataires) | `Etape9_cas_usage_synthetique.html` |

Les étapes dépendent les unes des autres : lancer les scripts dans l'ordre du tableau. `recherche_hp.py` prend plusieurs minutes ; ses résultats sont déjà dans `All_hp_tested/`.

Le modèle final h est déjà entraîné et sauvegardé dans `modeles/h.joblib`. Pour le réutiliser sans réentraîner :

```python
import joblib
h = joblib.load("modeles/h.joblib")
```

## Tableau de bord

```bash
streamlit run dashboard/app.py
```

`dashboard/make_mock_data.py` génère des données fictives pour tester l'interface : [à vérifier] le tableau de bord final doit utiliser les vrais résultats des étapes 5 à 8.

## Organisation du dépôt

```
Datatset_import.py              étapes 1-2 : données, exploration, prétraitement
comparaison_modeles.py          étape 3 : pipelines des 8 modèles, évaluation
recherche_hp.py                 étape 3 : recherche d'hyperparamètres
choix_modele.py                 étape 4 : équité et choix de h
instance.py                     étape 5 : h final et instances à expliquer
decodage.py                     codes -> libellés lisibles (utilisé aux étapes 5 et 6)
explic.py                       étape 6 : SHAP, Anchors, DiCE, sérialisation
lister_modeles.py               liste les modèles disponibles chez chaque fournisseur
api_implementation.py           étape 7 : génération des explications par les LLMs
Etape8_juge.py                  étape 8 : jugement de l'étape 7 par un llm juge
Etape9_cas_usage_synthetique.py étape 9 : cas d'usage synthétique
dashboard/                      tableau de bord interactif
prompts/                        prompts versionnés (système, théorie du domaine, profils, demande)
modeles/                        modèle h sauvegardé
steps_output/                   résultats (CSV, JSON) des étapes 1 à 8
Resultats_Etape7/               générations des LLMs et journaux des appels (JSONL et csv)
Resultats_Etape8/               générations du LLM juge et journaux des appels (JSONL et csv)
All_hp_tested/                  toutes les combinaisons d'hyperparamètres testées
figures/                        graphiques
Analyse_indicateurs_Etape8_5.xlsx  analyse de l'évaluation (juge et validation humaine)
```

## Choix principaux

- **Modèle h** : régression logistique réglée (C = 0,1, `class_weight="balanced"`). F1 macro de 0,706 en validation croisée et 0,711 sur le test ; c'est le modèle qui laisse passer le moins de décrocheurs et le plus facile à décrire à un LLM.
- **SHAP** : `LinearExplainer` (exact pour un modèle linéaire), top 7 des variables pour la classe prédite.
- **Anchors** : `anchor-exp`, seuil de précision 0,95.
- **DiCE** : méthode `random`, uniquement sur les variables actionnables, avec des limites réalistes par étudiant (unités validées ≤ unités inscrites, notes ≤ 20, changements dans le bon sens).

## Etape 7 commandes 
- `python api_implementation.py --jeu mise_au_point --generateur gemini`    mise au point des prompts (3 instances)
- `python api_implementation.py --dry-run --limit 1`                        voir les prompts sans appeler d'API
- `python api_implementation.py --generateur gemini --max-appels 150`       faire 150 générations avec gemini
- `python lister_modeles.py`                                               lister les models disponible avec les clé dans .env
