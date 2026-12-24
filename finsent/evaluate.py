"""Lance tous les modèles, calcule les métriques, enregistre results/results.json et les graphiques.

Utilisation :
    python -m finsent.evaluate                    # tout
    python -m finsent.evaluate --skip-llm         # sans le LLM
    python -m finsent.evaluate --only classic     # seulement les modèles classiques
Les résultats des modèles non relancés sont conservés depuis l'ancien results.json.
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")  # pas de fenêtre : on enregistre seulement les images
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from finsent.data import LABELS, RESULTS, ecrire_resultats, get_splits, lire_resultats, load_hard_pilot

# Couleurs : bleu marine / bleu / gris (pas d'orange)
NAVY, BLUE, LIGHT_BLUE, GREY = "#1f2a44", "#3b6ea5", "#8fb3d9", "#9aa5b1"
NOMS_FR = {"negative": "négatif", "neutral": "neutre", "positive": "positif"}


# ---------- Métriques ----------

def bootstrap_ci(y_true, y_pred, n=1000, seed=42):
    """Intervalle de confiance à 95 % du F1-macro par bootstrap (rééchantillonnage du test)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro", labels=LABELS, zero_division=0))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def score_hard(predict, hard):
    """Nombre de bonnes réponses sur les phrases difficiles, au total et par catégorie."""
    if hard is None:
        return None
    pred = predict(list(hard["sentence"]))
    correct = np.asarray(pred) == hard["label"].to_numpy()
    par_cat, totaux = {}, {}
    for cat in hard["category"].unique():
        lignes = (hard["category"] == cat).to_numpy()
        par_cat[cat], totaux[cat] = int(correct[lignes].sum()), int(lignes.sum())
    return {"correct": int(correct.sum()), "total": len(hard),
            "par_categorie": par_cat, "total_par_categorie": totaux}


def evaluate_model(nom, predict, params, test, hard):
    """Évalue un modèle UNE fois sur le test (+ les cas difficiles)."""
    debut = time.time()
    y_pred = predict(list(test["sentence"]))
    y_true = test["label"].tolist()
    bas, haut = bootstrap_ci(y_true, y_pred)
    res = {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "ic95_f1": [bas, haut],
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "hard": score_hard(predict, hard),
        "params": params,
    }
    res["secondes_test"] = round(time.time() - debut, 1)
    print(f"  {nom:32s} F1-macro={res['f1_macro']:.3f}  [{bas:.3f}-{haut:.3f}]  acc={res['accuracy']:.3f}")
    return res


# ---------- Graphiques ----------

def plot_f1(models, chemin):
    noms = sorted(models, key=lambda n: models[n]["f1_macro"])
    f1 = np.array([models[n]["f1_macro"] for n in noms])
    ic = np.array([models[n]["ic95_f1"] for n in noms])
    erreurs = np.vstack([f1 - ic[:, 0], ic[:, 1] - f1])
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(noms) + 1.2))
    ax.barh(noms, f1, color=BLUE, xerr=erreurs, ecolor=NAVY, capsize=3, height=0.6)
    for i, v in enumerate(f1):
        ax.text(ic[i, 1] + 0.015, i, f"{v:.2f}", va="center", fontsize=9, color="#333333")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1-macro sur le test (barres : IC 95 % bootstrap)")
    ax.set_title("Comparaison des modèles")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def plot_confusion(nom, cm, chemin):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else NAVY)
    etiquettes = [NOMS_FR[l] for l in LABELS]
    ax.set_xticks(range(3), etiquettes)
    ax.set_yticks(range(3), etiquettes)
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vraie classe")
    ax.set_title(f"Matrice de confusion : {nom}")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def modeles_du_graphique(models):
    """VADER, régression logistique, FinBERT et le meilleur mode du LLM (selon le F1-macro)."""
    llms = [n for n in models if n.startswith("LLM")]
    meilleur_llm = [max(llms, key=lambda n: models[n]["f1_macro"])] if llms else []
    return [n for n in ["VADER", "TF-IDF + Rég. logistique", "FinBERT"] if n in models] + meilleur_llm


def plot_hard(models, chemin):
    """Un panneau par jeu de cas difficiles : phrases pilotes, puis titres générés par le LLM."""
    choix = modeles_du_graphique(models)
    jeux = [("hard", "Phrases pilotes (écrites pour le projet)"), ("hard_genere", "Titres générés par le LLM")]
    jeux = [(cle, titre) for cle, titre in jeux if choix and all(models[n].get(cle) for n in choix)]
    if not jeux:
        return
    largeur = 0.8 / len(choix)
    couleurs = [GREY, LIGHT_BLUE, BLUE, NAVY]
    fig, axes = plt.subplots(len(jeux), 1, figsize=(9, 3.9 * len(jeux)), squeeze=False)
    for ax, (cle, titre) in zip(axes[:, 0], jeux):
        premier = models[choix[0]][cle]
        cats = list(premier["par_categorie"])
        totaux = premier.get("total_par_categorie") or {c: 5 for c in cats}
        for k, nom in enumerate(choix):
            valeurs = [models[nom][cle]["par_categorie"][c] for c in cats]
            x = np.arange(len(cats)) + k * largeur
            ax.bar(x, valeurs, largeur * 0.92, label=nom, color=couleurs[k])
            for xi, v in zip(x, valeurs):  # valeur au-dessus de chaque barre (visible même pour 0)
                ax.text(xi, v + 0.015 * max(totaux.values()), str(v), ha="center", fontsize=8, color="#333333")
        ax.set_xticks(np.arange(len(cats)) + largeur * (len(choix) - 1) / 2, [f"{c}\n(sur {totaux[c]})" for c in cats])
        ax.set_ylim(0, max(totaux.values()) * 1.12)
        ax.set_ylabel("Bonnes réponses")
        statut = f" (jeu {premier['statut']})" if premier.get("statut") else ""
        ax.set_title(f"{titre}{statut}", fontsize=11)
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.spines[["top", "right"]].set_visible(False)
    poignees, noms = axes[0, 0].get_legend_handles_labels()
    fig.legend(poignees, noms, loc="upper center", ncol=len(choix), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / (3.9 * len(jeux)) * 1.6))
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def tracer_graphiques(resultats):
    """Redessine les trois graphiques à partir de results.json."""
    models, meilleur = resultats["models"], resultats["meilleur_modele"]
    plot_f1(models, RESULTS / "f1_models.png")
    plot_confusion(meilleur, models[meilleur]["confusion"], RESULTS / "confusion_best.png")
    plot_hard(models, RESULTS / "hard_cases.png")


def print_table(models):
    print("\n" + "=" * 92)
    print(f"{'Modèle':32s} {'F1-macro':>8s} {'IC 95 %':>15s} {'Accuracy':>9s} {'Difficiles':>11s}")
    print("-" * 92)
    for nom in sorted(models, key=lambda n: -models[n]["f1_macro"]):
        m = models[nom]
        dur = f"{m['hard']['correct']}/{m['hard']['total']}" if m.get("hard") else "-"
        print(f"{nom:32s} {m['f1_macro']:8.3f} {m['ic95_f1'][0]:7.3f}-{m['ic95_f1'][1]:.3f} "
              f"{m['accuracy']:9.3f} {dur:>11s}")
    print("=" * 92)


# ---------- Programme principal ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=["classic", "finbert", "distilroberta", "llm"],
                        default=["classic", "finbert", "distilroberta", "llm"])
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()
    groupes = [g for g in args.only if not (g == "llm" and args.skip_llm)]

    resultats = lire_resultats()
    models = resultats.setdefault("models", {})

    train, val, test = get_splits()
    hard = load_hard_pilot()
    print(f"Données : {len(train)} train / {len(val)} val / {len(test)} test")

    def enregistrer(nom, predict, params):
        """Évalue le modèle et sauvegarde tout de suite (rien n'est perdu si la suite plante)."""
        res = evaluate_model(nom, predict, params, test, hard)
        models[nom] = {**models.get(nom, {}), **res}  # garde les scores sur les titres générés
        ecrire_resultats(resultats)

    if "classic" in groupes:
        from finsent.classic import CLASSIC_MODELS
        print("\n== Modèles classiques ==")
        for nom, build in CLASSIC_MODELS.items():
            enregistrer(nom, *build(train, val))

    if "finbert" in groupes or "distilroberta" in groupes:
        from finsent import llm, transformers_models as tm
        llm.liberer_memoire()  # le LLM quitte le GPU pendant l'entraînement
        if "finbert" in groupes:
            print("\n== FinBERT ==")
            enregistrer("FinBERT", *tm.build_finbert())
            tm.liberer_gpu()
        if "distilroberta" in groupes:
            print("\n== DistilRoBERTa fine-tuné ==")
            enregistrer("DistilRoBERTa fine-tuné", *tm.build_distilroberta(train, val))
            tm.liberer_gpu()

    if "llm" in groupes:
        from finsent import llm
        from finsent.registre import NOM_LLM
        print(f"\n== LLM local ({llm.MODEL}) ==")
        if llm.ollama_disponible():
            for mode, nom in NOM_LLM.items():
                clf = llm.LLMClassifier(mode, train)
                enregistrer(nom, clf.predict, {"mode": mode, "modele": llm.MODEL})
                stats = models[nom]["llm_stats_test"] = clf.historique[0]  # 1er appel = le test
                ecrire_resultats(resultats)
                print(f"    JSON valide du premier coup : {stats['json_valide_1er_essai_pct']:.1f} %"
                      f" | trigger_words tous présents : {stats['trigger_words_presents_pct']:.1f} %"
                      f" | latence moyenne : {stats['latence_moyenne_s']:.2f} s")

    if not models:
        print("Aucun modèle évalué.")
        return

    meilleur = max(models, key=lambda n: models[n]["f1_macro"])
    resultats.update({
        "split": {"train": len(train), "val": len(val), "test": len(test)},
        "bootstrap": {"resamples": 1000, "seed": 42},
        "meilleur_modele": meilleur,
    })
    ecrire_resultats(resultats)
    tracer_graphiques(resultats)
    print_table(models)
    print(f"Meilleur modèle : {meilleur}\nRésultats enregistrés dans {RESULTS}")


if __name__ == "__main__":
    main()
