"""Liste de tous les modèles déjà entraînés, chargés de la même façon partout (app, cas difficiles)."""
from finsent import llm
from finsent.classic import CLASSIC_MODELS

NOM_LLM = {mode: f"LLM {llm.MODEL} ({mode})" for mode in ["zero-shot", "few-shot"]}
# Tous les modèles sauf la classe majoritaire, qui n'apprend rien
NOMS = [n for n in CLASSIC_MODELS if n != "Classe majoritaire"] + ["FinBERT", "DistilRoBERTa fine-tuné"]
NOMS_AVEC_LLM = NOMS + list(NOM_LLM.values())


def charger_modele(nom, train, val):
    """Renvoie la fonction predict(phrases) du modèle, ou None s'il n'est pas disponible."""
    if nom in CLASSIC_MODELS:
        return CLASSIC_MODELS[nom](train, val)[0]
    if nom == "FinBERT":
        from finsent.transformers_models import build_finbert
        return build_finbert(device="cpu")[0]  # peu de phrases : le CPU suffit, le GPU reste au LLM
    if nom == "DistilRoBERTa fine-tuné":
        from finsent.transformers_models import charger_distilroberta
        return charger_distilroberta(device="cpu")
    for mode, nom_llm in NOM_LLM.items():
        if nom == nom_llm:
            return llm.LLMClassifier(mode, train).predict if llm.ollama_disponible() else None
    raise ValueError(f"Modèle inconnu : {nom}")
