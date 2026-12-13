"""Génère des données FACTICES au format attendu par le tableau de bord.
À supprimer quand les vraies sorties des étapes 7 et 8 existent.
Usage : python make_mock_data.py"""
import json, random
from pathlib import Path
import pandas as pd

random.seed(42)
ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "mock"
ids = pd.read_csv(ROOT / "steps_output" / "etape5_instances.csv")["id"].tolist()
METHODES = ["SHAP", "Anchors", "DiCE"]
GENERATEURS = ["gemini", "openrouter", "qwen"]
TACHES = [("N1", "aucun"), ("N2", "aucun"), ("N3", "etudiant"), ("N3", "famille"), ("N3", "enseignant")]
CRITERES = ["fidelite", "absence_hallucination", "respect_domaine", "adequation_profil", "actionnabilite"]

gens, evals = [], []
for i in ids:
    for m in METHODES:
        for g in GENERATEURS:
            for n, p in TACHES:
                key = dict(id_test=i, methode_xai=m, niveau=n, profil=p, generateur=g)
                gens.append({**key, "modele": f"mock-{g}", "date_utc": "2026-12-13T00:00:00Z",
                             "temperature": 0.2, "version_prompt": "mock",
                             "reponse": f"[TEXTE FACTICE] Explication {m} / {n} / {p} / {g} pour l'étudiant {i}."})
                bonus = {"N1": 0, "N2": 0.4, "N3": 0.6}[n]
                notes = {c: int(min(5, max(1, round(random.gauss(3 + bonus, 0.8))))) for c in CRITERES}
                aff = [{"texte": f"Affirmation {k}", "verdict": random.choice(["correcte"] * 3 + ["incorrecte", "non_verifiable"])}
                       for k in range(1, 7)]
                evals.append({**key, "notes": notes, "affirmations": aff,
                              "erreurs_graves": ["Variable inventée (factice)"] if random.random() < 0.08 else []})

OUT.mkdir(parents=True, exist_ok=True)
for name, rows in [("generations", gens), ("evaluations", evals)]:
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")


print(len(gens), "générations,", len(evals), "évaluations factices ->", OUT)
