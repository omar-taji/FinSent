"""Compare les versions du prompt sur 60 phrases de VALIDATION (20 par classe), jamais sur le test.

    python -m finsent.compare_prompts
"""
import json

import pandas as pd

from finsent import llm, prompts
from finsent.classic import f1_macro
from finsent.data import RESULTS, get_splits

if __name__ == "__main__" and llm.ollama_disponible():
    train, val, _ = get_splits()
    ech = pd.concat([g.sample(20, random_state=42) for _, g in val.groupby("label")])
    lignes = []
    for version in ["CLASSIF_V1", "CLASSIF_V2", "CLASSIF_V3"]:
        for mode, place in [("zero-shot", None), ("few-shot", "systeme"), ("few-shot", "demande")]:
            clf = llm.LLMClassifier(mode, train, getattr(prompts, version), place)
            pred = clf.predict(list(ech["sentence"]))
            lignes.append({"version": version, "mode": mode, "exemples_dans": place, "f1_macro_val": round(f1_macro(ech["label"], pred), 3),
                           **clf.historique[0]})
            print(lignes[-1], flush=True)
            (RESULTS / "prompts_val.json").write_text(json.dumps(lignes, indent=2, ensure_ascii=False), encoding="utf-8")
