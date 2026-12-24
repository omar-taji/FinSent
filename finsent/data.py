"""Chargement des données et découpage commun à tous les modèles."""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Dossier racine du projet (le parent de finsent/)
ROOT = Path(__file__).resolve().parent.parent
PHRASEBANK = ROOT / "Sentences_50Agree.txt"
HARD_PILOT = ROOT / "hard_pilot.csv"
RESULTS = ROOT / "results"
DATA = ROOT / "data"                 # fichiers créés par le projet (index RAG, titres générés...)
MODELS = ROOT / "models"             # DistilRoBERTa fine-tuné (créé par evaluate.py)
RESULTS_JSON = RESULTS / "results.json"

LABELS = ["negative", "neutral", "positive"]


def load_phrasebank(path=PHRASEBANK):
    """Lit le Financial PhraseBank : une phrase par ligne, format 'phrase@label'."""
    rows = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if line:
                sentence, label = line.rsplit("@", 1)
                rows.append((sentence.strip(), label.strip()))
    return pd.DataFrame(rows, columns=["sentence", "label"])


def get_splits():
    """Retourne (train, val, test) : 70/15/15 stratifié, random_state=42.

    Les phrases en double sont supprimées avant le découpage.
    """
    df = load_phrasebank().drop_duplicates(subset="sentence").reset_index(drop=True)
    train, temp = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=42
    )
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp["label"], random_state=42
    )
    # Vérification : mêmes tailles partout
    assert (len(train), len(val), len(test)) == (3386, 726, 726), (len(train), len(val), len(test))
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_hard_pilot(path=HARD_PILOT):
    """Charge les 25 phrases difficiles (colonnes : category, label, sentence)."""
    if not Path(path).exists():
        print(f"[info] {path.name} introuvable : évaluation des cas difficiles ignorée.")
        return None
    return pd.read_csv(path)


def lire_resultats():
    """Contenu de results/results.json (vide s'il n'existe pas encore)."""
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}


def ecrire_resultats(resultats):
    RESULTS.mkdir(exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(resultats, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    tr, va, te = get_splits()
    print("train / val / test :", len(tr), len(va), len(te))
    print(tr["label"].value_counts())
