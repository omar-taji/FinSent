"""Modèles Transformers : FinBERT (sans entraînement) et DistilRoBERTa fine-tuné."""
import copy
import gc
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from finsent.data import LABELS, MODELS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DOSSIER_DISTIL = MODELS / "distilroberta"  # modèle fine-tuné, réutilisé par l'app et les cas difficiles


def liberer_gpu():
    """Rend la mémoire du GPU (3 Go seulement) avant de charger le modèle suivant."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def predict_batches(model, tokenizer, phrases, id2label, batch_size=32, max_length=128):
    """Prédit les labels par paquets (sans calcul de gradient)."""
    model.eval()
    labels = []
    with torch.no_grad():
        for i in range(0, len(phrases), batch_size):
            enc = tokenizer(phrases[i:i + batch_size], padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt").to(model.device)
            ids = model(**enc).logits.argmax(dim=-1).tolist()
            labels += [id2label[j].lower() for j in ids]
    return labels


# ---------- FinBERT ----------

def build_finbert(nom="ProsusAI/finbert", device=DEVICE):
    """FinBERT pré-entraîné, utilisé tel quel (aucun entraînement).

    Attention : FinBERT a été entraîné sur le Financial PhraseBank, son score est donc optimiste.
    """
    print(f"  Chargement de {nom} sur {device}...")
    tokenizer = AutoTokenizer.from_pretrained(nom)
    model = AutoModelForSequenceClassification.from_pretrained(nom).to(device)
    id2label = model.config.id2label
    predict = lambda phrases: predict_batches(model, tokenizer, list(phrases), id2label)
    return predict, {"modele": nom, "device": device}


# ---------- DistilRoBERTa fine-tuné ----------

def build_distilroberta(train, val, nom="distilroberta-base", batch_size=16, lr=2e-5, max_length=96):
    """Fine-tuning : 3 époques sur GPU, 1 seule sur CPU. La meilleure époque est choisie sur la validation."""
    epochs = 3 if DEVICE == "cuda" else 1
    if DEVICE == "cpu":
        print("  [info] Pas de GPU : fine-tuning limité à 1 époque sur CPU (beaucoup plus lent que sur GPU).")
    torch.manual_seed(42)
    np.random.seed(42)

    label2id = {l: i for i, l in enumerate(LABELS)}
    id2label = {i: l for l, i in label2id.items()}
    tokenizer = AutoTokenizer.from_pretrained(nom)
    model = AutoModelForSequenceClassification.from_pretrained(
        nom, num_labels=3, id2label=id2label, label2id=label2id).to(DEVICE)

    phrases = list(train["sentence"])
    y = torch.tensor([label2id[l] for l in train["label"]])
    pas_par_epoque = (len(phrases) + batch_size - 1) // batch_size
    optim = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * pas_par_epoque * epochs), pas_par_epoque * epochs)

    meilleur_f1, meilleur_etat, meilleure_epoque = -1, None, 0
    rng = np.random.default_rng(42)
    for epoque in range(1, epochs + 1):
        debut = time.time()
        model.train()
        ordre = rng.permutation(len(phrases))
        for i in range(0, len(ordre), batch_size):
            idx = ordre[i:i + batch_size]
            enc = tokenizer([phrases[j] for j in idx], padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt").to(DEVICE)
            loss = model(**enc, labels=y[idx].to(DEVICE)).loss
            loss.backward()
            optim.step()
            sched.step()
            optim.zero_grad()
        # Évaluation sur la validation pour choisir la meilleure époque
        pred_val = predict_batches(model, tokenizer, list(val["sentence"]), id2label)
        f1 = f1_score(val["label"], pred_val, average="macro", labels=LABELS)
        print(f"  Époque {epoque}/{epochs} : F1-macro val = {f1:.3f} ({time.time() - debut:.0f} s)")
        if f1 > meilleur_f1:
            meilleur_f1, meilleure_epoque = f1, epoque
            meilleur_etat = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    model.load_state_dict(meilleur_etat)
    model.save_pretrained(DOSSIER_DISTIL)
    tokenizer.save_pretrained(DOSSIER_DISTIL)
    predict = lambda ps: predict_batches(model, tokenizer, list(ps), id2label)
    params = {"modele": nom, "device": DEVICE, "epoques": epochs, "meilleure_epoque": meilleure_epoque,
              "f1_val": round(meilleur_f1, 4), "lr": lr, "batch_size": batch_size}
    return predict, params


def charger_distilroberta(device=DEVICE):
    """Recharge le modèle déjà fine-tuné, ou renvoie None s'il n'a pas encore été entraîné."""
    if not (DOSSIER_DISTIL / "config.json").exists():
        print("  [info] DistilRoBERTa pas encore entraîné : python -m finsent.evaluate --only distilroberta")
        return None
    return build_finbert(str(DOSSIER_DISTIL), device)[0]
