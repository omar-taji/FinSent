"""Démo Streamlit.  Lancer :  streamlit run finsent/app.py"""
import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # pour « import finsent »

import pandas as pd
import requests
import streamlit as st

from finsent import brief, generate_hard, llm, rag
from finsent.data import RESULTS, get_splits, lire_resultats
from finsent.registre import NOM_LLM, NOMS, charger_modele

LIBELLES = {  # noms lisibles des métriques GenAI
    "proposes": "Titres proposés", "doublons": "Doublons écartés", "gardes": "Titres gardés",
    "trop_proches_du_train": "Trop proches du train (écartés)", "seuil": "Seuil de similarité",
    "questions_corpus": "Questions sur le corpus", "questions_corpus_repondues": "dont répondues",
    "reponses_avec_citation_valide_pct": "Réponses avec au moins une citation valide (%)",
    "citations_total": "Citations au total", "citations_valides_pct": "Citations valides (%)",
    "reponses_nombres_verifies_pct": "Réponses dont tous les nombres sont dans les sources (%)",
    "questions_hors_sujet": "Questions hors sujet", "hors_sujet_refusees_pct": "Hors sujet refusées (%)",
    "entreprises": "Entreprises testées", "rapports_verifies": "Rapports vérifiés (nombres)",
    "rapports_verifies_pct": "Rapports vérifiés (%)",
}
BADGE = {"positive": "🔵 positif", "negative": "🔴 négatif", "neutral": "⚪ neutre"}

st.set_page_config(page_title="FinSent", page_icon="📰", layout="wide")
st.title("FinSent : sentiment des titres financiers")
st.caption("Projet scolaire. Pas un conseil en investissement.")


# ---------- Chargement (une seule fois par modèle) ----------

@st.cache_resource(show_spinner=False)
def modele(nom):
    train, val, _ = get_splits()
    return charger_modele(nom, train, val)


@st.cache_resource(show_spinner=False)
def classifieur_llm(mode):
    return llm.LLMClassifier(mode)


def ollama_pret():
    """Vérifié à chaque action (sans cache) : Ollama peut être lancé après l'app."""
    if llm.ollama_disponible(afficher=False):
        return True
    st.warning(f"Le LLM local n'est pas disponible. Lancez Ollama (`ollama serve`), puis, si besoin, "
               f"`ollama pull {llm.MODEL}`. Le reste de l'application fonctionne sans lui.")
    return False


def lancer(fonction, *args, message="Le LLM réfléchit...", **kwargs):
    """Exécute une action GenAI et affiche un message clair si Ollama s'arrête en route."""
    try:
        with st.spinner(message):
            return fonction(*args, **kwargs)
    except requests.RequestException as e:
        st.error(f"Ollama n'a pas répondu ({type(e).__name__}). Réessayez ou relancez `ollama serve`.")
        return None


def surligner(phrase, mots):
    """Surligne en bleu les mots déclencheurs dans la phrase."""
    texte = html.escape(phrase)
    mots = sorted({html.escape(m) for m in mots if m.strip()}, key=len, reverse=True)
    if mots:
        texte = re.sub("|".join(map(re.escape, mots)),
                       lambda m: f'<mark style="background:#8fb3d9;color:#1f2a44">{m.group(0)}</mark>',
                       texte, flags=re.IGNORECASE)
    return f'<p style="font-size:1.15rem">{texte}</p>'


def tableau_phrases(lignes, colonnes):
    df = pd.DataFrame(lignes)
    df["label"] = df["label"].map(BADGE)
    st.dataframe(df[list(colonnes)].rename(columns=colonnes), hide_index=True, width="stretch")


onglets = st.tabs(["Analyser un titre", "Assistant RAG", "Rapport entreprise", "Titres pièges", "Résultats"])

# ---------- 1. Analyser un titre ----------
with onglets[0]:
    phrase = st.text_area("Titre ou phrase financière (en anglais)",
                          "The company's net loss narrowed to EUR 2.1 mn from EUR 9.8 mn a year earlier.")
    mode = st.radio("Mode du LLM", list(NOM_LLM), horizontal=True)
    if st.button("Analyser", type="primary") and phrase.strip():
        st.subheader("Tous les modèles")
        colonnes = st.columns(4)
        for i, nom in enumerate(NOMS):
            with colonnes[i % 4]:
                with st.spinner(f"{nom}..."):
                    predict = modele(nom)
                    st.markdown(f"**{nom}**  \n{BADGE[predict([phrase])[0]] if predict else 'non entraîné'}")
        with colonnes[len(NOMS) % 4]:
            zone_llm = st.empty()
        st.subheader(f"LLM ({mode})")
        if ollama_pret():
            resultat = lancer(lambda: classifieur_llm(mode).analyse(phrase))
            if resultat:
                rep, infos = resultat
                zone_llm.markdown(f"**LLM ({mode})**  \n{BADGE[rep.label]}")
                st.markdown(surligner(phrase, rep.trigger_words), unsafe_allow_html=True)
                st.write(f"**{BADGE[rep.label]}**, confiance annoncée : {rep.confidence:.2f} ({infos['secondes']:.1f} s)")
                st.write(f"**Explication :** {rep.explanation}")
                st.write("**Mots déclencheurs :** " + (", ".join(rep.trigger_words) or "aucun"))

# ---------- 2. Assistant RAG ----------
with onglets[1]:
    st.write("Posez une question en français sur les entreprises du corpus (actualités financières, surtout finlandaises, "
             "des années 2000 à 2011).")
    question = st.text_input("Question", "Combien de passagers Finnair a-t-elle transportés en 2006 ?")
    if st.button("Répondre", type="primary") and question.strip() and ollama_pret():
        r = lancer(rag.repondre, question, message="Recherche des sources et rédaction...")
        if r:
            st.markdown(f"#### {r['answer']}")
            if r["refus"] == "seuil":
                st.info(f"Aucune phrase assez proche (similarité {r['sources'][0]['similarite']:.2f} < {rag.SEUIL}) : "
                        "le LLM n'a pas été appelé.")
            elif not r["refus"]:
                st.write(f"Sentiment global : **{BADGE[r['overall_sentiment']]}**")
                if r["citations_invalides"]:
                    st.warning(f"Citations inexistantes : {r['citations_invalides']}")
                if r["nombres_absents"]:
                    st.warning(f"Nombres absents des sources, à vérifier : {', '.join(r['nombres_absents'])}")
                st.write("**Sources retrouvées** (✔ = citée dans la réponse)")
                lignes = [{**s, "ref": f"[{s['num']}]" + (" ✔" if s["num"] in r["citations_valides"] else "")}
                          for s in r["sources"]]
                tableau_phrases(lignes, {"ref": "N°", "sentence": "Phrase", "label": "Sentiment",
                                         "similarite": "Similarité"})

# ---------- 3. Rapport entreprise ----------
with onglets[2]:
    nom = st.text_input("Nom de l'entreprise", "Finnair", help="Exemples : " + ", ".join(brief.ENTREPRISES))
    if st.button("Créer le rapport", type="primary") and nom.strip():
        llm_ok, r = ollama_pret(), None
        if not brief.phrases_entreprise(nom):
            st.info(f"Aucune phrase du corpus ne contient « {nom} ».")
        else:
            r = lancer(brief.rapport, nom, message="Lecture des phrases et rédaction du rapport...")
        if r:
            c = st.columns(4)
            c[0].metric("Score (de -1 à +1)", f"{r['score']:+.2f}")
            for col, (label, titre) in zip(c[1:], [("positive", "Positives"), ("neutral", "Neutres"),
                                                   ("negative", "Négatives")]):
                col.metric(titre, r["comptes"][label])
            if r["rapport"]:
                st.write(" ".join(r["rapport"]["summary"]))
                st.write(f"**Ton :** {r['rapport']['tone']}")
                st.markdown("\n".join(f"- {p}" for p in r["rapport"]["key_points"]))
                if r["verifie"]:
                    st.success("Tous les nombres du rapport existent dans les phrases sources.")
                else:
                    st.warning(f"Nombres absents des sources, à vérifier : {', '.join(r['nombres_absents'])}")
            elif llm_ok:
                st.warning("Le LLM n'a pas renvoyé un rapport valide.")
            st.write(f"**Phrases sources** ({len(r['phrases'])}, classées par la régression logistique)")
            tableau_phrases(r["phrases"], {"sentence": "Phrase", "label": "Sentiment prédit"})

# ---------- 4. Titres pièges ----------
with onglets[3]:
    st.write("Le LLM invente des titres difficiles ; un humain vérifie chaque phrase et son label avant de s'en servir.")
    n = st.slider("Nouveaux titres par catégorie", 1, 5, 1)
    if st.button("Générer de nouveaux titres pièges") and ollama_pret():
        sortie = lancer(generate_hard.generer, ajouter=n, message="Génération (environ une minute)...")
        if sortie:
            st.success(f"{sortie[1]['gardes']} titres ajoutés ({sortie[1]['doublons']} doublons écartés).")
    titres = generate_hard.lire_titres()
    if titres.empty:
        st.info("Pas encore de titres générés.")
    else:
        st.write(f"{len(titres)} titres, dont {(titres['validated'] == 'yes').sum()} validés. "
                 "Choisissez yes / no (et corrigez le label si besoin), puis enregistrez.")
        modifies = st.data_editor(
            titres, hide_index=True, width="stretch", disabled=["category", "sentence"],
            column_config={
                "category": "Catégorie", "sentence": st.column_config.TextColumn("Titre", width="large"),
                "label": st.column_config.SelectboxColumn("Label", options=list(BADGE), required=True),
                "validated": st.column_config.SelectboxColumn("Validé ?", options=["", "yes", "no"])})
        c1, c2 = st.columns(2)
        if c1.button("Enregistrer les validations", type="primary"):
            generate_hard.ecrire_titres(modifies.fillna(""))
            st.success("Validations enregistrées dans data/finsent_hard_generated.csv.")
        if c2.button("Réévaluer tous les modèles sur ces titres"):
            generate_hard.ecrire_titres(modifies.fillna(""))
            ollama_pret()
            lancer(generate_hard.evaluer, charger=modele, message="Évaluation de tous les modèles (quelques minutes)...")
    models = lire_resultats().get("models", {})
    scores = {n: m["hard_genere"] for n, m in models.items() if m.get("hard_genere")}
    if scores:
        premier = next(iter(scores.values()))
        st.write(f"**Bonnes réponses par catégorie** ({premier['total']} titres, statut : {premier['statut']})")
        st.dataframe(pd.DataFrame([{"Modèle": nom, **s["par_categorie"], "Total": s["correct"]}
                                   for nom, s in scores.items()]), hide_index=True, width="stretch")

# ---------- 5. Résultats ----------
with onglets[4]:
    res = lire_resultats()
    if not res.get("models"):
        st.info("Pas encore de résultats : lancez d'abord `python -m finsent.evaluate`.")
    else:
        def sur(m, cle):
            return f"{m[cle]['correct']}/{m[cle]['total']}" if m.get(cle) else "-"

        st.subheader("Classification (test : 726 phrases)")
        lignes = [{"Modèle": nom, "F1-macro": round(m["f1_macro"], 3),
                   "IC 95 %": f"{m['ic95_f1'][0]:.3f} – {m['ic95_f1'][1]:.3f}", "Accuracy": round(m["accuracy"], 3),
                   "Phrases pilotes": sur(m, "hard"), "Titres générés": sur(m, "hard_genere")}
                  for nom, m in sorted(res["models"].items(), key=lambda x: -x[1]["f1_macro"])]
        st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
        c1, c2 = st.columns([3, 2])
        c1.image(str(RESULTS / "f1_models.png"))
        c2.image(str(RESULTS / "confusion_best.png"))
        st.image(str(RESULTS / "hard_cases.png"))

        st.subheader("Métriques GenAI")
        stats = [{"Mode": nom, "JSON valide au 1er essai (%)": round(m["llm_stats_test"]["json_valide_1er_essai_pct"], 1),
                  "Mots déclencheurs tous présents (%)": round(m["llm_stats_test"]["trigger_words_presents_pct"], 1),
                  "Latence moyenne (s)": m["llm_stats_test"]["latence_moyenne_s"]}
                 for nom, m in res["models"].items() if m.get("llm_stats_test")]
        if stats:
            st.write("**Classifieur LLM**")
            st.dataframe(pd.DataFrame(stats), hide_index=True, width="stretch")
        genai = res.get("genai", {})
        for cle, titre in [("generateur", "Générateur de titres"), ("rag", "Assistant RAG"),
                           ("rapports", "Rapports d'entreprise")]:
            if genai.get(cle):
                st.write(f"**{titre}**")
                lignes = [{"Mesure": LIBELLES.get(k, k), "Valeur": v} for k, v in genai[cle].items()]
                st.dataframe(pd.DataFrame(lignes), hide_index=True)
        if (RESULTS / "rag_eval.json").exists():
            with st.expander("Questions et réponses de l'évaluation RAG"):
                for q in json.loads((RESULTS / "rag_eval.json").read_text(encoding="utf-8"))["questions"]:
                    st.markdown(f"**{q['question']}**  \n{q['answer']}")
