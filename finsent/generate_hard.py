"""Générateur de titres pièges : le LLM écrit des données synthétiques, un humain les valide.

    python -m finsent.generate_hard               # génère (20 par catégorie) puis évalue tous les modèles
    python -m finsent.generate_hard --eval-only   # réévalue seulement (après validation à la main)
"""
import argparse
import re
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

from finsent import llm, prompts
from finsent.data import DATA, ecrire_resultats, get_splits, lire_resultats
from finsent.embeddings import embeddings_train, encoder

FICHIER = DATA / "finsent_hard_generated.csv"
COLONNES = ["category", "label", "sentence", "validated"]
SEUIL_SIMILARITE = 0.9   # au-dessus : phrase considérée comme une copie
PAR_APPEL = 10           # titres demandés à chaque appel (un petit modèle se répète si on en demande plus)


class Titre(BaseModel):
    sentence: str
    label: Literal["positive", "negative", "neutral"]
    category: str


class ListeTitres(BaseModel):
    headlines: list[Titre]


def lire_titres():
    if not FICHIER.exists():
        return pd.DataFrame(columns=COLONNES)
    return pd.read_csv(FICHIER, dtype=str, keep_default_na=False)


def ecrire_titres(df):
    FICHIER.parent.mkdir(exist_ok=True)
    df[COLONNES].to_csv(FICHIER, index=False, encoding="utf-8")


def demander_titres(categorie, n, seed):
    """Un appel au LLM (température 0.8) : liste de titres pour une catégorie."""
    definition, exemples = prompts.GENERATION_CATEGORIES[categorie]
    demande = prompts.GENERATION_DEMANDE.format(n=n, categorie=categorie, definition=definition, exemples=exemples)
    rep, _ = llm.demander_json(prompts.GENERATION_SYSTEME, demande, ListeTitres, temperature=0.8, seed=seed,
                               format=ListeTitres.model_json_schema(), max_tokens=1200)
    return rep.headlines if rep else []


def generer(par_categorie=20, ajouter=0, max_appels=8, graine=42):
    """Complète le CSV jusqu'à `par_categorie` titres par catégorie (ou en ajoute `ajouter` à chacune).

    Les lignes existantes, et donc les validations humaines, sont toujours gardées.
    """
    df = lire_titres()
    stats = {"proposes": 0, "doublons": 0, "trop_proches_du_train": 0, "gardes": 0}
    # Références à ne pas copier : les phrases d'entraînement et les exemples donnés dans le prompt
    exemples = [m for _, ex in prompts.GENERATION_CATEGORIES.values() for m in re.findall(r'- "(.+?)" ->', ex)]
    emb_ref = np.vstack([embeddings_train(), encoder(exemples)])
    emb_gardes = list(encoder(df["sentence"])) if len(df) else []
    vus = {s.lower().strip() for s in df["sentence"]}

    for categorie in tqdm(prompts.GENERATION_CATEGORIES, desc="  Catégories"):
        manque = ajouter or par_categorie - int((df["category"] == categorie).sum())
        for appel in range(max_appels):
            if manque <= 0:
                break
            n = min(PAR_APPEL, manque + 2)  # un peu plus que nécessaire, en cas de doublon
            for t in demander_titres(categorie, n, seed=graine + len(df) * 10 + appel):
                phrase = t.sentence.strip()
                if manque <= 0 or not phrase:
                    continue
                stats["proposes"] += 1
                emb = encoder([phrase])[0]
                if phrase.lower() in vus or (emb_gardes and np.max(np.array(emb_gardes) @ emb) > SEUIL_SIMILARITE):
                    stats["doublons"] += 1
                elif np.max(emb_ref @ emb) > SEUIL_SIMILARITE:
                    stats["trop_proches_du_train"] += 1
                else:
                    vus.add(phrase.lower())
                    emb_gardes.append(emb)
                    df.loc[len(df)] = [categorie, t.label, phrase, ""]
                    stats["gardes"] += 1
                    manque -= 1
            ecrire_titres(df)  # sauvegarde après chaque appel
    return df, stats


def titres_a_evaluer():
    """Lignes validées par un humain s'il y en a, sinon toutes les lignes (statut 'non validé')."""
    df = lire_titres()
    valides = df[df["validated"].str.lower() == "yes"]
    return (valides, "validé") if len(valides) else (df, "non validé")


def evaluer(charger=None):
    """Évalue tous les modèles sur les titres générés et met à jour results.json + le graphique."""
    from finsent.evaluate import score_hard, tracer_graphiques
    from finsent.registre import NOMS_AVEC_LLM, charger_modele
    train, val, _ = get_splits()
    titres, statut = titres_a_evaluer()
    resultats = lire_resultats()
    print(f"\n== {len(titres)} titres générés ({statut}) ==")
    for nom in NOMS_AVEC_LLM:
        predict = charger(nom) if charger else charger_modele(nom, train, val)
        if predict is None or nom not in resultats["models"]:
            print(f"  {nom} : ignoré (modèle non disponible)")
            continue
        score = score_hard(predict, titres)
        resultats["models"][nom]["hard_genere"] = {**score, "statut": statut}
        print(f"  {nom:32s} {score['correct']}/{score['total']}  {score['par_categorie']}")
    ecrire_resultats(resultats)
    tracer_graphiques(resultats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true")
    if not parser.parse_args().eval_only and llm.ollama_disponible():
        df, stats = generer()
        print(f"  {len(df)} titres dans {FICHIER} | {stats}")
        if stats["proposes"]:
            resultats = lire_resultats()
            resultats.setdefault("genai", {})["generateur"] = stats
            ecrire_resultats(resultats)
    if len(lire_titres()):
        evaluer()
