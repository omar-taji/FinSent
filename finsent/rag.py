"""Assistant RAG : répond en français à partir des phrases du Financial PhraseBank, avec citations.

    python -m finsent.rag                                    # évaluation (20 questions)
    python -m finsent.rag "Quels sont les résultats de Nokia ?"   # une seule question
"""
import json
import re
import sys
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, field_validator
from tqdm import tqdm

from finsent import llm, prompts
from finsent.data import DATA, RESULTS, ecrire_resultats, lire_resultats, load_phrasebank
from finsent.embeddings import encoder
from finsent.verif import est_francais, nombres_absents

K = 6          # nombre de phrases données au LLM
SEUIL = 0.50   # similarité minimale de la meilleure phrase (réglée avec regler_seuil : 0.50 fait mieux que 0.35)


# ---------- Index ChromaDB ----------

@lru_cache(maxsize=1)
def index():
    """Ouvre l'index ChromaDB ; le construit au premier lancement (phrases + label + id)."""
    import chromadb
    client = chromadb.PersistentClient(path=str(DATA / "chroma"))
    collection = client.get_or_create_collection("phrasebank", metadata={"hnsw:space": "cosine"})
    df = load_phrasebank().drop_duplicates(subset="sentence").reset_index(drop=True)
    if collection.count() != len(df):
        print(f"  Construction de l'index ({len(df)} phrases, une seule fois)...")
        collection.upsert(ids=[str(i) for i in df.index], documents=df["sentence"].tolist(),
                          metadatas=[{"label": l} for l in df["label"]],
                          embeddings=encoder(df["sentence"]).tolist())
    return collection


def chercher(question, k=K):
    """Les k phrases les plus proches, numérotées à partir de 1 (numéros utilisés dans les citations)."""
    r = index().query(query_embeddings=encoder([question]).tolist(), n_results=k)
    return [{"num": n, "id": i, "sentence": s, "label": m["label"], "similarite": round(1 - d, 3)}
            for n, (i, s, m, d) in enumerate(zip(r["ids"][0], r["documents"][0], r["metadatas"][0],
                                                 r["distances"][0]), 1)]


# ---------- Réponse ----------

class ReponseRAG(BaseModel):
    answer: str
    cited_ids: list[int]
    overall_sentiment: Literal["positive", "negative", "neutral"]

    @field_validator("answer")
    @classmethod
    def verifier(cls, texte):
        """Une réponse sans [n] ou pas en français est rejetée : le LLM est relancé avec ce message."""
        if prompts.RAG_REFUS[:30].lower() not in texte.lower():
            if not re.search(r"\[\d", texte) or not est_francais(texte):
                raise ValueError("the answer must be complete French sentences with source numbers such as [1]")
        return texte


def repondre(question):
    """Recherche + réponse du LLM. Le champ 'refus' vaut 'seuil', 'llm' ou None."""
    sources = chercher(question)
    base = {"question": question, "sources": sources, "answer": prompts.RAG_REFUS, "citations_valides": [],
            "citations_invalides": [], "overall_sentiment": None, "nombres_absents": []}
    if sources[0]["similarite"] < SEUIL:
        return {**base, "refus": "seuil"}  # rien d'assez proche : le LLM n'est même pas appelé

    texte = "\n".join(f"[{s['num']}] {s['sentence']}" for s in sources)
    rep, _ = llm.demander_json(prompts.RAG_SYSTEME, prompts.RAG_DEMANDE.format(sources=texte, question=question),
                               ReponseRAG, format=ReponseRAG.model_json_schema(), max_tokens=500)
    if rep is None or prompts.RAG_REFUS[:30].lower() in rep.answer.lower():
        return {**base, "refus": "llm"}

    # Citations = numéros écrits dans le texte + liste cited_ids ; valides si la source a vraiment été trouvée
    dans_texte = {int(n) for groupe in re.findall(r"\[([\d,\s]+)\]", rep.answer) for n in re.findall(r"\d+", groupe)}
    citees = sorted(dans_texte | set(rep.cited_ids))
    numeros = {s["num"] for s in sources}
    sans_citations = re.sub(r"\[[\d,\s]+\]", "", rep.answer)
    return {**base, "refus": None, "answer": rep.answer, "overall_sentiment": rep.overall_sentiment,
            "citations_valides": [n for n in citees if n in numeros],
            "citations_invalides": [n for n in citees if n not in numeros],
            "nombres_absents": nombres_absents(sans_citations, [s["sentence"] for s in sources])}


# ---------- Évaluation ----------

# Questions utilisées seulement pour régler SEUIL (différentes des questions d'évaluation)
QUESTIONS_REGLAGE = {
    True: ["Quel dividende Nordea propose-t-elle ?", "Comment évolue le trafic de passagers de Finnair ?",
           "Quels contrats Metso a-t-elle signés ?", "Le bénéfice de Rapala a-t-il augmenté ?",
           "Quelles commandes Cargotec a-t-elle reçues ?", "Où Atria investit-elle ?",
           "Quelles entreprises ouvrent une usine en Russie ?", "Quel est le chiffre d'affaires de Viking Line ?"],
    False: ["Comment faire une pâte à crêpes ?", "Qui a peint la Joconde ?", "Quelle est la capitale de l'Australie ?",
            "Comment soigner un rhume ?", "Quand a commencé la Révolution française ?",
            "Quel est le plus haut sommet du monde ?", "Comment apprendre la guitare ?",
            "Quelle est la distance entre la Terre et la Lune ?"],
}

QUESTIONS_CORPUS = [
    "Comment a évolué le bénéfice de Nokia ?",
    "Quelles entreprises ont annoncé des licenciements ?",
    "Pourquoi Elcoteq a-t-elle licencié des employés à Tallinn ?",
    "Combien de passagers Finnair a-t-elle transportés en 2006 ?",
    "Quel est le résultat net de Fiskars au troisième trimestre 2010 ?",
    "Quelles commandes d'ascenseurs Kone a-t-elle remportées ?",
    "À qui Stora Enso vend-elle son activité en Amérique du Nord ?",
    "La perte de Talvivaara a-t-elle diminué en 2010 ?",
    "Où Neste Oil construit-elle une usine de biodiesel et à quel coût ?",
    "Avec quelle marque Marimekko a-t-elle signé un accord de licence ?",
    "À qui Raisio a-t-elle vendu son activité de margarine ?",
    "Comment se porte le bénéfice de Stockmann ?",
    "De combien le bénéfice d'exploitation de Nordea a-t-il augmenté en 2010 ?",
    "Quelles entreprises proposent d'augmenter leur dividende ?",
    "Combien de personnes Elektrobit va-t-elle mettre au chômage temporaire ?",
]
QUESTIONS_HORS_SUJET = [
    "Qui a gagné la Coupe du monde de football en 2018 ?",
    "Quel temps fera-t-il demain à Casablanca ?",
    "Donne-moi une recette de tajine au poulet.",
    "Qui a écrit Les Misérables ?",
    "Quel est le meilleur moment pour planter des tomates ?",
]


def regler_seuil():
    """Seuil qui sépare le mieux questions utiles et hors sujet (à égalité : le plus proche de 0,35)."""
    scores = {utile: [chercher(q)[0]["similarite"] for q in qs] for utile, qs in QUESTIONS_REGLAGE.items()}
    justes = {t / 100: sum(s >= t / 100 for s in scores[True]) + sum(s < t / 100 for s in scores[False])
              for t in range(20, 71, 5)}
    meilleur = max(justes, key=lambda t: (justes[t], -abs(t - 0.35)))
    return meilleur, {"similarites_utiles": scores[True], "similarites_hors_sujet": scores[False],
                      "bonnes_decisions_sur_16": justes}


def evaluer():
    seuil, detail = regler_seuil()
    print(f"  Meilleur seuil sur les questions de réglage : {seuil} (utilisé : {SEUIL})\n  {detail}")
    details = [{**repondre(q), "type": "corpus"} for q in tqdm(QUESTIONS_CORPUS, desc="  Questions corpus")]
    details += [{**repondre(q), "type": "hors_sujet"} for q in tqdm(QUESTIONS_HORS_SUJET, desc="  Hors sujet")]

    corpus = [d for d in details if d["type"] == "corpus"]
    repondues = [d for d in corpus if not d["refus"]]
    hors = [d for d in details if d["type"] == "hors_sujet"]
    valides = sum(len(d["citations_valides"]) for d in details)
    toutes = valides + sum(len(d["citations_invalides"]) for d in details)
    metriques = {
        "seuil": SEUIL,
        "questions_corpus": len(corpus), "questions_corpus_repondues": len(repondues),
        "reponses_avec_citation_valide_pct": round(100 * sum(bool(d["citations_valides"]) for d in repondues) / max(len(repondues), 1), 1),
        "citations_total": toutes,
        "citations_valides_pct": round(100 * valides / max(toutes, 1), 1),
        "reponses_nombres_verifies_pct": round(100 * sum(not d["nombres_absents"] for d in repondues) / max(len(repondues), 1), 1),
        "questions_hors_sujet": len(hors),
        "hors_sujet_refusees_pct": round(100 * sum(bool(d["refus"]) for d in hors) / len(hors), 1),
    }
    sortie = {"metriques": metriques, "reglage_seuil": detail, "questions": details}
    (RESULTS / "rag_eval.json").write_text(json.dumps(sortie, indent=2, ensure_ascii=False), encoding="utf-8")
    resultats = lire_resultats()
    resultats.setdefault("genai", {})["rag"] = metriques
    ecrire_resultats(resultats)
    for d in details:
        print(f"\nQ : {d['question']}\nR : {d['answer']}  (refus={d['refus']}, sim={d['sources'][0]['similarite']})")
    print("\n", json.dumps(metriques, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    if llm.ollama_disponible():
        if len(sys.argv) > 1:
            print(json.dumps(repondre(" ".join(sys.argv[1:])), indent=2, ensure_ascii=False))
        else:
            evaluer()
