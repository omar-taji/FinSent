"""Rapport sur une entreprise : score de sentiment + résumé du LLM, vérifié par rapport aux phrases sources.

    python -m finsent.brief            # évaluation sur 10 entreprises
    python -m finsent.brief Finnair    # un seul rapport
"""
import json
import re
import sys
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator
from tqdm import tqdm

from finsent import llm, prompts
from finsent.data import RESULTS, ecrire_resultats, get_splits, lire_resultats, load_phrasebank
from finsent.verif import est_francais, nombres_absents

ENTREPRISES = ["Nokia", "Finnair", "Nordea", "Fiskars", "Stora Enso", "Outokumpu", "Talvivaara", "Kone",
               "Marimekko", "Elcoteq"]
TroisPhrases = Annotated[list[str], Field(min_length=3, max_length=3)]


class Rapport(BaseModel):
    summary: TroisPhrases
    tone: Literal["positif", "négatif", "neutre", "mitigé"]
    key_points: TroisPhrases

    @field_validator("summary")
    @classmethod
    def en_francais(cls, phrases):
        """Un résumé recopié en anglais est rejeté : le LLM est relancé avec ce message."""
        if not all(est_francais(p) for p in phrases):
            raise ValueError("summary must be 3 complete sentences written in French, not copied from the English text")
        return phrases


def phrases_entreprise(nom, maximum=20):
    """Phrases du corpus qui contiennent le nom (mot entier : 'Kone' ne doit pas trouver 'Konecranes')."""
    phrases = load_phrasebank()["sentence"].drop_duplicates()
    return phrases[phrases.str.contains(rf"\b{re.escape(nom.strip())}\b", case=False)].head(maximum).tolist()


@lru_cache(maxsize=1)
def meilleur_classique():
    """Régression logistique : le meilleur des modèles classiques."""
    from finsent.classic import build_logreg
    train, val, _ = get_splits()
    return build_logreg(train, val)[0]


def rapport(nom):
    """Renvoie score, comptes, phrases sources et rapport du LLM (None si aucune phrase trouvée)."""
    phrases = phrases_entreprise(nom)
    if not phrases:
        return None
    labels = meilleur_classique()(phrases)
    comptes = {l: labels.count(l) for l in ["positive", "negative", "neutral"]}
    resultat = {"entreprise": nom, "comptes": comptes,
                "score": round((comptes["positive"] - comptes["negative"]) / len(phrases), 3),
                "phrases": [{"sentence": s, "label": l} for s, l in zip(phrases, labels)],
                "rapport": None, "nombres_absents": [], "verifie": False}
    if not llm.ollama_disponible(afficher=False):
        return resultat
    demande = prompts.RAPPORT_DEMANDE.format(entreprise=nom, phrases="\n".join(f"- {s}" for s in phrases))
    rep, _ = llm.demander_json(prompts.RAPPORT_SYSTEME, demande, Rapport,
                               format=Rapport.model_json_schema(), max_tokens=700)
    if rep:
        # Contrôle : chaque nombre du rapport doit exister dans une phrase source
        absents = nombres_absents(" | ".join(rep.summary + rep.key_points), phrases)
        resultat.update(rapport=rep.model_dump(), nombres_absents=absents, verifie=not absents)
    return resultat


def evaluer():
    rapports = [rapport(e) for e in tqdm(ENTREPRISES, desc="  Rapports")]
    metriques = {"entreprises": len(rapports), "rapports_verifies": sum(r["verifie"] for r in rapports)}
    metriques["rapports_verifies_pct"] = round(100 * metriques["rapports_verifies"] / len(rapports), 1)
    (RESULTS / "brief_eval.json").write_text(
        json.dumps({"metriques": metriques, "rapports": rapports}, indent=2, ensure_ascii=False), encoding="utf-8")
    resultats = lire_resultats()
    resultats.setdefault("genai", {})["rapports"] = metriques
    ecrire_resultats(resultats)
    for r in rapports:
        print(f"\n{r['entreprise']} : score={r['score']} {r['comptes']} | vérifié={r['verifie']} {r['nombres_absents']}")
        print("  " + " ".join(r["rapport"]["summary"]) if r["rapport"] else "  (pas de rapport)")
    print("\n", metriques)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(rapport(" ".join(sys.argv[1:])), indent=2, ensure_ascii=False))
    elif llm.ollama_disponible():
        evaluer()
