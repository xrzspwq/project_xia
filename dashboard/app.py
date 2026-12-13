"""
######################################################
# DASHBOARD : – Streamlit.   
# launch :  streamlit run dashboard/app.py

Lit les VRAIS fichiers s'ils existent, sinon les données FACTICES (mock)

"""
import json
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
STEPS = HERE.parent / "steps_output"
MOCK = HERE / "mock"
METHODES = {"Attribution (SHAP)": "SHAP", "Règles (Anchors)": "Anchors", "Contrefactuel (DiCE)": "DiCE"}
CRITERES = {"fidelite": "Fidélité", "absence_hallucination": "Absence d'hallucination",
            "respect_domaine": "Théorie du domaine", "adequation_profil": "Adéquation au profil",
            "actionnabilite": "Actionnabilité"}

st.set_page_config(page_title="XAI – Décrochage étudiant", layout="wide")


def pick(real, mock):
    """Fichier réel s'il existe, sinon factice. Renvoie (chemin, est_factice)."""
    return (real, False) if real.exists() else (mock, True)


@st.cache_data
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


@st.cache_data
def load_base():
    inst = pd.read_csv(STEPS / "etape5_instances.csv")
    dec = pd.read_csv(STEPS / "etape5_instances_decodees.csv")
    shap = pd.read_csv(STEPS / "etape6_shap.csv")
    anchors = pd.read_csv(STEPS / "etape6_anchors.csv")
    return inst, dec, shap, anchors


@st.cache_data
def load_evals(path):
    rows = []
    for r in load_jsonl(path):
        aff = r.get("affirmations", [])
        ok = sum(a["verdict"] == "correcte" for a in aff)
        ver = sum(a["verdict"] in ("correcte", "incorrecte") for a in aff)
        rows.append({**{k: r[k] for k in ("id_test", "methode_xai", "niveau", "profil", "generateur")},
                     **r["notes"], "coherence": ok / ver if ver else None,
                     "n_erreurs_graves": len(r.get("erreurs_graves", []))})
    return pd.DataFrame(rows)


inst, dec, shap, anchors = load_base()
gen_path, gen_mock = pick(STEPS / "generations.jsonl", MOCK / "generations.jsonl")   # generations.jsonl is step 7
ev_path, ev_mock = pick(STEPS / "evaluations.jsonl", MOCK / "evaluations.jsonl")     # evaluations.jsonl is step 8
cf_path = (STEPS / "etape6_dice.csv")
gens = {(r["id_test"], r["methode_xai"], r["generateur"], r["niveau"], r["profil"]): r for r in load_jsonl(gen_path)}
evals_raw = {(r["id_test"], r["methode_xai"], r["generateur"], r["niveau"], r["profil"]): r for r in load_jsonl(ev_path)}
ev_df = load_evals(ev_path)

st.title("Prédire et expliquer le décrochage étudiant")
mocks = [n for n, m in [("explications LLM", gen_mock), ("évaluations du juge", ev_mock)] if m]
if mocks:
    st.warning("Données FACTICES affichées pour : " + ", ".join(mocks))

#--- SideBar -----------------------------------------------------------------------------------------------------------
st.sidebar.header("Sélection")
id_ = st.sidebar.selectbox("Instance (15 du jeu de test)", inst["id"].tolist())
methode_lbl = st.sidebar.selectbox("Type d'explication", list(METHODES))
methode = METHODES[methode_lbl]
generateurs = sorted({k[2] for k in gens})
generateur = st.sidebar.selectbox("LLM générateur", generateurs)
niveau = st.sidebar.radio("Niveau de démocratisation", ["N1", "N2", "N3"], horizontal=True)
profil = "aucun"
if niveau == "N3":
    profil = st.sidebar.selectbox("Profil du destinataire", ["etudiant", "famille", "enseignant"])

tab1, tab2 = st.tabs(["Explorer une instance", "Vue de synthèse"])

#--- Tab 1 -----------------------------------------------------------------------------------------------------------
with tab1:
    row = inst[inst["id"] == id_].iloc[0]
    c = st.columns(5)
    c[0].metric("Classe réelle", row["vraie"])
    c[1].metric("Classe prédite", row["predite"], "erreur" if row["erreur"] else "correct",
                delta_color="inverse" if row["erreur"] else "normal")
    c[2].metric("P(Dropout)", f"{row['p_Dropout']:.2f}")
    c[3].metric("P(Enrolled)", f"{row['p_Enrolled']:.2f}")
    c[4].metric("P(Graduate)", f"{row['p_Graduate']:.2f}")
    if row["incertaine"]:
        st.info("Prédiction incertaine (probabilité max < 0,6).")
    with st.expander("Valeurs décodées de l'étudiant"):
        d = dec[dec["id"] == id_].iloc[0].drop("id")
        st.dataframe(d.astype(str).rename("valeur"), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Explication technique")
        if methode == "SHAP":
            s = shap[shap["id"] == id_].copy()
            st.caption(f"Classe expliquée : {s['classe_expliquee'].iloc[0]} (7 variables les plus importantes)")
            s["libellé"] = s["variable"] + " = " + s["valeur"].astype(str)
            s["sens"] = s["contribution"].apply(lambda v: "augmente" if v > 0 else "diminue")
            chart = alt.Chart(s).mark_bar().encode(
                x="contribution:Q", y=alt.Y("libellé:N", sort=None, title=None),
                color=alt.Color("sens:N", scale=alt.Scale(domain=["augmente", "diminue"], range=["#d9534f", "#5b9bd5"])),
                tooltip=["variable", "valeur", "contribution"])
            st.altair_chart(chart, width="stretch")
        elif methode == "Anchors":
            a = anchors[anchors["id"] == id_].iloc[0]
            st.caption(f"Règle pour la classe {a['classe']}")
            for cond in a["regle"].split(" ET "):
                st.markdown(f"- {cond}")
            m1, m2 = st.columns(2)
            m1.metric("Précision", f"{a['precision']:.3f}")
            m2.metric("Couverture", f"{a['couverture']:.3f}")
        else:
            cf = pd.read_csv(cf_path)
            cf = cf[cf["id"] == id_]
            if cf.empty:
                st.info("Pas de contrefactuel pour cette instance.")
            else:
                st.caption(f"Classe visée : {cf['classe_visee'].iloc[0]}")
                st.dataframe(cf.drop(columns=["id", "classe_visee"]), width="stretch", hide_index=True)

    with right:
        st.subheader("Explication démocratisée")
        st.caption(f"{generateur} · {niveau}" + (f" · {profil}" if niveau == "N3" else ""))
        key = (id_, methode, generateur, niveau, profil)
        g = gens.get(key)
        if g:
            st.write(g["reponse"])
            st.caption(f"modèle : {g.get('modele')} · température {g.get('temperature')} · prompt {g.get('version_prompt')}")
        else:
            st.info("Pas de génération pour cette combinaison.")

    st.subheader("Évaluation par le juge")
    e = evals_raw.get((id_, methode, generateur, niveau, profil))
    if not e:
        st.info("Pas d'évaluation pour cette combinaison.")
    else:
        cols = st.columns(len(CRITERES))
        for col, (k, lbl) in zip(cols, CRITERES.items()):
            col.metric(lbl, f"{e['notes'][k]}/5")
        aff = pd.DataFrame(e["affirmations"])
        ok = (aff["verdict"] == "correcte").sum()
        ver = aff["verdict"].isin(["correcte", "incorrecte"]).sum()
        st.metric("Score de cohérence", f"{ok}/{ver} = {ok / ver:.2f}" if ver else "n/a")
        icon = {"correcte": "correcte", "incorrecte": "incorrecte", "non_verifiable": "non vérifiable"}
        aff["verdict"] = aff["verdict"].map(icon)
        st.dataframe(aff, width="stretch", hide_index=True)
        if e["erreurs_graves"]:
            st.error("Erreurs graves : " + " ; ".join(e["erreurs_graves"]))

#--- Tab 2 -----------------------------------------------------------------------------------------------------------
with tab2:
    st.subheader("Comparaison N1 / N2 / N3")
    metrics = list(CRITERES) + ["coherence"]
    labels = {**CRITERES, "coherence": "Cohérence"}
    meth_f = st.multiselect("Types d'explication inclus", list(METHODES.values()), default=list(METHODES.values()))
    df = ev_df[ev_df["methode_xai"].isin(meth_f)]

    def summary(by):
        long = df.melt(id_vars=by, value_vars=metrics, var_name="critère", value_name="note")
        long["critère"] = long["critère"].map(labels)
        return long.groupby(by + ["critère"])["note"].agg(["mean", "std"]).reset_index()

    for by, title in [(["niveau"], "Par niveau"), (["generateur"], "Par LLM générateur")]:
        st.markdown(f"**{title}** (moyenne ± écart-type ; cohérence sur 0–1)")
        s = summary(by)
        s_notes = s[s["critère"] != "Cohérence"]
        ch = alt.Chart(s_notes).mark_bar().encode(
            x=alt.X("critère:N", title=None), y=alt.Y("mean:Q", title="Note moyenne", scale=alt.Scale(domain=[0, 5])),
            color=f"{by[0]}:N", xOffset=f"{by[0]}:N", tooltip=by + ["critère", "mean", "std"])
        st.altair_chart(ch, width="stretch")
        coh = s[s["critère"] == "Cohérence"].rename(columns={"mean": "cohérence moyenne", "std": "écart-type"})
        st.dataframe(coh[by + ["cohérence moyenne", "écart-type"]].round(3), hide_index=True)
    st.markdown("**Erreurs graves par LLM**")
    st.dataframe(df.groupby("generateur")["n_erreurs_graves"].sum().rename("total").reset_index(), hide_index=True)
