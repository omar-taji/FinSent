"""LLM local avec Ollama (gratuit, sans clé API) : classifieur zero-shot / few-shot.

Test rapide sur 10 phrases :  python -m finsent.llm
"""
import hashlib
import json
import time
from typing import Literal

import numpy as np
import requests
from pydantic import BaseModel, Field, ValidationError
from tqdm import tqdm

from finsent import prompts
from finsent.data import RESULTS, get_splits

MODEL = "qwen2.5:3b"          # mettre "qwen2.5:7b" pour un modèle plus gros (plus lent)
OLLAMA = "http://127.0.0.1:11434"  # = localhost, mais sans les 2 s perdues par Windows à chaque appel (IPv6)
NUM_GPU = 99                  # 99 = tout le modèle sur le GPU ; None = Ollama choisit (7b ou petit GPU)
CACHE = RESULTS / "llm_cache.jsonl"  # une ligne par réponse : rien n'est perdu en cas de plantage


# ---------- Appels à Ollama ----------

def ollama_disponible(afficher=True):
    """Vérifie qu'Ollama tourne et que le modèle est téléchargé ; sinon explique quoi faire."""
    try:
        tags = requests.get(f"{OLLAMA}/api/tags", timeout=3).json()
    except requests.RequestException:
        if afficher:
            print("  [LLM ignoré] Ollama ne répond pas sur http://localhost:11434.\n"
                  "  -> Installez Ollama (https://ollama.com/download), puis dans un terminal :\n"
                  "       ollama serve\n"
                  f"       ollama pull {MODEL}")
        return False
    noms = [m["name"] for m in tags.get("models", [])]
    if MODEL not in noms and f"{MODEL}:latest" not in noms:
        if afficher:
            print(f"  [LLM ignoré] Le modèle {MODEL} n'est pas téléchargé. -> ollama pull {MODEL}")
        return False
    return True


def appel_ollama(messages, temperature=0, format="json", seed=42, max_tokens=300):
    """Un appel à /api/chat. format="json" (JSON libre) ou un schéma JSON (sortie contrainte)."""
    reglages = {"temperature": temperature, "seed": seed, "num_predict": max_tokens, "num_ctx": 4096}
    for gpu in [{"num_gpu": NUM_GPU}, {}] if NUM_GPU else [{}]:
        rep = requests.post(f"{OLLAMA}/api/chat", timeout=600, json={
            "model": MODEL, "messages": messages, "stream": False, "format": format, "keep_alive": "30m",
            "options": {**reglages, **gpu},
        })
        if rep.ok:
            break  # sinon (mémoire du GPU insuffisante) : on laisse Ollama répartir entre GPU et CPU
    rep.raise_for_status()
    return rep.json()["message"]["content"]


def demander_json(systeme, demande, modele, essais=3, **options):
    """Pose une question au LLM et valide la réponse avec Pydantic.

    Renvoie (objet, valide_du_premier_coup). Après `essais` réponses invalides : (None, False).
    """
    messages = [{"role": "system", "content": systeme}, {"role": "user", "content": demande}]
    for essai in range(essais):
        contenu = appel_ollama(messages, **options)
        try:
            return modele.model_validate_json(contenu), essai == 0
        except ValidationError as e:
            # On montre l'erreur au LLM pour qu'il corrige sa réponse
            correction = prompts.CORRECTION_JSON.format(erreur=e.errors()[0]["msg"])
            messages += [{"role": "assistant", "content": contenu}, {"role": "user", "content": correction}]
    return None, False


def liberer_memoire():
    """Décharge le LLM du GPU (utile avant d'entraîner DistilRoBERTa)."""
    try:
        requests.post(f"{OLLAMA}/api/generate", json={"model": MODEL, "keep_alive": 0}, timeout=30)
    except requests.RequestException:
        pass  # Ollama ne tourne pas : rien à libérer


# ---------- Classifieur ----------

class Reponse(BaseModel):
    """Format attendu de la réponse du classifieur."""
    label: Literal["positive", "negative", "neutral"]
    confidence: float = Field(ge=0, le=1)
    explanation: str
    trigger_words: list[str]


REPLI = Reponse(label="neutral", confidence=0.0, trigger_words=[],
                explanation="Réponse invalide après 3 essais : repli sur neutre.")


def mots_presents(rep, phrase):
    """Vrai si la liste trigger_words est non vide et que chaque mot apparaît dans la phrase.

    Les espaces sont ignorés, car le corpus en contient de trop ("company 's", "EUR0 .12").
    """
    sans_espaces = lambda t: "".join(t.lower().split())
    return bool(rep.trigger_words) and all(sans_espaces(m) in sans_espaces(phrase) for m in rep.trigger_words)


def lire_cache():
    cache = {}
    if CACHE.exists():
        for ligne in CACHE.read_text(encoding="utf-8").splitlines():
            try:
                rep = json.loads(ligne)
                cache[rep["cle"]] = rep
            except json.JSONDecodeError:
                pass  # ligne coupée par un plantage : la phrase sera simplement redemandée
    return cache


class LLMClassifier:
    """Classifieur LLM en mode 'zero-shot' ou 'few-shot' (5 exemples du train les plus proches)."""

    def __init__(self, mode="zero-shot", train=None, systeme=prompts.CLASSIF_SYSTEME, exemples_dans="demande"):
        self.mode, self.systeme, self.exemples_dans = mode, systeme, exemples_dans
        self.historique = []  # statistiques de chaque appel à predict()
        self.cache = lire_cache()
        # Si on change un prompt, l'empreinte change et les anciennes réponses ne sont plus réutilisées
        modele_exemples = {"systeme": prompts.CLASSIF_EXEMPLES_SYSTEME, "demande": prompts.CLASSIF_EXEMPLES_DEMANDE}
        texte = systeme + (modele_exemples[exemples_dans] if mode == "few-shot" else "")
        self.version = hashlib.md5(texte.encode()).hexdigest()[:8]
        if mode == "few-shot":
            from finsent.embeddings import embeddings_train
            train = train if train is not None else get_splits()[0]
            self.train = list(zip(train["sentence"], train["label"]))
            self.train_emb = embeddings_train()

    def exemples(self, phrase, k=5):
        """Les k phrases d'entraînement les plus similaires (similarité cosinus)."""
        from finsent.embeddings import encoder
        ordre = np.argsort(-(self.train_emb @ encoder([phrase])[0]))
        # On écarte la phrase elle-même si elle est dans le train (sinon on donnerait la réponse)
        return [self.train[i] for i in ordre[:k + 1] if self.train[i][0] != phrase][:k]

    def analyse(self, phrase):
        """Renvoie (Reponse, infos) ; infos = {valide_1er_essai, secondes}. Résultat gardé sur disque."""
        cle = f"{MODEL}|{self.mode}|{self.version}|{phrase}"
        if cle not in self.cache:
            debut = time.time()
            systeme, demande = self.systeme, phrase
            if self.mode == "few-shot":
                exemples = "\n".join(f'"{s}" -> {l}' for s, l in self.exemples(phrase))
                if self.exemples_dans == "systeme":
                    systeme += prompts.CLASSIF_EXEMPLES_SYSTEME.format(exemples=exemples)
                else:
                    demande = prompts.CLASSIF_EXEMPLES_DEMANDE.format(exemples=exemples, phrase=phrase)
            rep, ok = demander_json(systeme, demande, Reponse)
            ligne = {"cle": cle, "reponse": (rep or REPLI).model_dump(), "valide_1er_essai": ok,
                     "repli": rep is None, "secondes": round(time.time() - debut, 3)}
            self.cache[cle] = ligne
            CACHE.parent.mkdir(exist_ok=True)
            with open(CACHE, "a", encoding="utf-8") as f:
                f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
        ligne = self.cache[cle]
        return Reponse(**ligne["reponse"]), ligne

    def predict(self, phrases):
        reponses = [self.analyse(p) for p in tqdm(phrases, desc=f"    LLM {self.mode}", mininterval=5)]
        self.historique.append({
            "n": len(phrases),
            "json_valide_1er_essai_pct": 100 * float(np.mean([i["valide_1er_essai"] for _, i in reponses])),
            "repli_neutre": int(sum(i["repli"] for _, i in reponses)),
            "trigger_words_presents_pct": 100 * float(np.mean(
                [mots_presents(r, p) for (r, _), p in zip(reponses, phrases)])),
            "latence_moyenne_s": round(float(np.mean([i["secondes"] for _, i in reponses])), 2),
        })
        return [r.label for r, _ in reponses]


if __name__ == "__main__":
    # Petit test sur 10 phrases de test (réponses gardées dans le cache, donc non redemandées ensuite)
    if ollama_disponible():
        train, _, test = get_splits()
        echantillon = test.head(10)
        for mode in ["zero-shot", "few-shot"]:
            clf = LLMClassifier(mode, train)
            pred = clf.predict(list(echantillon["sentence"]))
            justes = sum(p == v for p, v in zip(pred, echantillon["label"]))
            print(f"\n{mode} : {justes}/10 corrects | {clf.historique[0]}")
            for p, v, s in zip(pred, echantillon["label"], echantillon["sentence"]):
                print(f"  vrai={v:8s} prédit={p:8s} {s[:80]}")
