# FinSent : analyse de sentiment de titres financiers et assistant GenAI

**Membres du groupe :** Omar Taji, Mehdi Elazzouzi – 5IIR IA & Data, classe G4, groupe de projet 2

Lien de la vidéo de démonstration : https://drive.google.com/file/d/1xwX14V2NaFY0QCYz0EUpaepCdKF81zFI/view?usp=drive_link

> Projet scolaire. Pas un conseil en investissement.

## Description du projet

FinSent classe des phrases d'actualité financière (en anglais) en **positif**, **négatif** ou **neutre** et compare
des méthodes simples, des Transformers et un LLM local. La partie IA générative ajoute :

- un **classifieur LLM** (zero-shot et few-shot) qui explique sa réponse en JSON ;
- un **générateur de titres pièges** (données synthétiques, à valider par un humain) ;
- un **assistant RAG** qui répond en français en citant ses sources ;
- un **rapport sur une entreprise**, dont les nombres sont vérifiés dans les phrases sources.

Tout tourne en local et gratuitement, sans clé API.

**Données :** Financial PhraseBank (4838 phrases sans doublon), découpage 3386 train / 726 validation / 726 test.
Corpus de Malo et al. (2014), licence CC BY-NC-SA 3.0 (usage non commercial).
Les réglages (seuils, C, prompts...) sont choisis sur la validation, jamais sur le test.

### Résultats principaux

| Modèle | F1-macro | IC 95 % | Accuracy | Pilotes | Générés |
|---|---|---|---|---|---|
| FinBERT | 0,882 | 0,855 – 0,908 | 0,890 | 17/25 | 63/100 |
| DistilRoBERTa fine-tuné | 0,846 | 0,816 – 0,874 | 0,858 | 20/25 | 70/100 |
| TF-IDF + Rég. logistique | 0,756 | 0,717 – 0,791 | 0,791 | 16/25 | 36/100 |
| LLM qwen2.5:3b (zero-shot) | 0,751 | 0,719 – 0,784 | 0,737 | 23/25 | 74/100 |
| LLM qwen2.5:3b (few-shot) | 0,680 | 0,646 – 0,712 | 0,628 | 22/25 | 73/100 |
| Naive Bayes (main) | 0,671 | 0,628 – 0,708 | 0,720 | 14/25 | 43/100 |
| VADER | 0,471 | 0,430 – 0,511 | 0,592 | 4/25 | 38/100 |
| Loughran-McDonald | 0,460 | 0,419 – 0,504 | 0,569 | 5/25 | 40/100 |
| TextBlob | 0,458 | 0,416 – 0,500 | 0,508 | 5/25 | 46/100 |
| Classe majoritaire | 0,248 | 0,238 – 0,258 | 0,594 | 5/25 | – |

*Pilotes = 25 phrases difficiles écrites pour le projet. Générés = titres écrits par le LLM (statut : **non validé**).*

| Mesure GenAI | Résultat |
|---|---|
| LLM : JSON valide au 1er essai (zero-shot / few-shot) | 100,0 % / 100,0 % |
| LLM : mots déclencheurs tous présents dans la phrase | 91,3 % / 95,5 % |
| LLM : latence moyenne par phrase | 2,59 s / 3,15 s |
| Générateur : titres gardés | 100 sur 100 proposés |
| RAG : questions du corpus répondues (les autres : « Je ne trouve pas... ») | 11 sur 15 |
| RAG : réponses avec au moins une citation valide | 100 % |
| RAG : citations valides | 100 % (14 citations) |
| RAG : questions hors sujet refusées | 100 % (5 questions) |
| Rapports : tous les nombres présents dans les sources | 8 sur 10 (80 %) |

**À savoir pour lire ces résultats :**

- **FinBERT a été entraîné sur ce même Financial PhraseBank** : son score est trop optimiste.
- **Titres générés : labels non vérifiés.** Tant qu'un humain ne les a pas validés, une « erreur » peut venir du label.
  Le LLM est aussi avantagé, car il est évalué sur des labels qu'il a lui-même écrits.
- Les 25 phrases pilotes et les prompts ont été écrits ensemble, avec l'aide d'une IA (Claude) : le bon score du LLM
  sur ces phrases est indicatif.
- « Citation valide » veut dire que la source citée a bien été retrouvée, **pas que la réponse est juste**. En relisant les
  15 réponses du RAG (relecture faite avec Claude, à confirmer par le groupe) : 5 justes, 2 en partie justes, 4 fausses et
  4 « Je ne trouve pas... ». Le modèle 3B et la recherche en français dans un corpus anglais sont les principales limites.
  Le prompt du RAG a été corrigé après un premier essai sur ces mêmes questions (réponses sans citation).
- La vérification des rapports porte seulement sur les **nombres**, pas sur le sens des phrases.

### Prompt engineering

Trois versions du prompt ont été comparées sur 60 phrases de validation (`results/prompts_val.json`). La V3, où le LLM
relève les indices et s'explique **avant** de donner le label, est la meilleure en zero-shot :

| Prompt | Zero-shot | Few-shot (exemples dans le prompt système) | Few-shot (exemples dans la demande) |
|---|---|---|---|
| V1 : consignes minimales | 0,685 | 0,764 | 0,787 |
| V2 : règles précises | 0,800 | 0,687 | 0,793 |
| V3 : explication avant le label | 0,880 | 0,593 | 0,790 |

*(F1-macro sur la validation. Version retenue : V3, exemples dans la demande.)*

## Technologies utilisées

- **Langage :** Python 3.13
- **Données / ML :** pandas, NumPy, scikit-learn, VADER, TextBlob, pysentiment2 (Loughran-McDonald), matplotlib
- **Transformers :** PyTorch, Hugging Face Transformers, modèles `ProsusAI/finbert` et `distilroberta-base`
- **GenAI / LLM :** Ollama, modèle `qwen2.5:3b`, Pydantic (validation du JSON), requests, tqdm
- **RAG :** ChromaDB, sentence-transformers, modèle `paraphrase-multilingual-MiniLM-L12-v2`
- **Application :** Streamlit

## Répartition des rôles

- **Omar Taji :** classifieur LLM (zero-shot / few-shot, sortie JSON structurée, explications), assistant RAG
  (embeddings, ChromaDB, réponses avec citations), métriques GenAI, application Streamlit.
- **Mehdi Elazzouzi :** générateur de titres pièges (données synthétiques + validation humaine), rapport entreprise
  (résumé fondé sur les sources), données et découpage, modèles classiques, FinBERT et DistilRoBERTa, évaluation de la
  robustesse et graphiques.

## Installation et exécution

Dans PowerShell, depuis le dossier du projet (Windows, Python 3.11 à 3.13) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Avec une carte NVIDIA, installer d'abord PyTorch avec CUDA (sinon, passer cette étape) :

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

```powershell
pip install -r requirements.txt
```

Installer Ollama (ou le télécharger sur https://ollama.com/download), puis le modèle (1,9 Go) :

```powershell
winget install Ollama.Ollama
ollama pull qwen2.5:3b
```

Ollama démarre tout seul après l'installation ; sinon, lancer `ollama serve` dans un autre terminal.

### Lancer chaque partie

| Commande | Rôle | Durée mesurée (GTX 1050 3 Go) |
|---|---|---|
| `python -m finsent.evaluate --only classic finbert distilroberta` | Modèles classiques et Transformers | ≈ 7 min |
| `python -m finsent.llm` | Test rapide du LLM sur 10 phrases | ≈ 1 min (estimation) |
| `python -m finsent.evaluate --only llm` | LLM sur tout le test, 2 modes | ≈ 1 h 12 |
| `python -m finsent.generate_hard` | Génère 100 titres pièges et évalue tous les modèles | ≈ 16 min |
| `python -m finsent.generate_hard --eval-only` | Réévalue après validation humaine | ≈ 1 min |
| `python -m finsent.rag` | Évaluation du RAG (20 questions) | ≈ 2 min |
| `python -m finsent.brief` | Évaluation des rapports (10 entreprises) | ≈ 2 min 30 |
| `python -m finsent.compare_prompts` | Compare les prompts (validation) | ≈ 30 min |
| `streamlit run finsent/app.py` | Application | 1er clic plus lent (chargement des modèles) |

`python -m finsent.evaluate` sans option lance tous les modèles et le LLM. Les réponses du LLM sont gardées dans
`results/llm_cache.jsonl` : une deuxième exécution est donc rapide, et rien n'est perdu en cas de plantage.
La première fois, il faut ajouter le temps de téléchargement des modèles.

Si le dossier `models/` n'est pas fourni (il pèse 317 Mo), la première commande le recrée ; sans lui, l'application
marche mais affiche « non entraîné » pour DistilRoBERTa.

**Valider les titres pièges :** onglet « Titres pièges » de l'application, choisir *yes* ou *no* pour chaque ligne,
enregistrer, puis cliquer sur « Réévaluer ».

## Structure du dossier

```
README.md                    ce fichier
liens.txt                    liens de la vidéo et du dépôt GitHub
requirements.txt             bibliothèques Python
Sentences_50Agree.txt        corpus Financial PhraseBank (phrase@label)
hard_pilot.csv               25 phrases difficiles écrites pour le projet
finsent/data.py              chargement des données et découpage commun
finsent/classic.py           lexiques, Naive Bayes codé à la main, régression logistique
finsent/transformers_models.py  FinBERT et fine-tuning de DistilRoBERTa
finsent/prompts.py           tous les prompts du projet
finsent/llm.py               appels à Ollama et classifieur zero-shot / few-shot
finsent/compare_prompts.py   comparaison des prompts sur la validation
finsent/embeddings.py        embeddings multilingues
finsent/generate_hard.py     générateur de titres pièges et évaluation
finsent/rag.py               assistant RAG et son évaluation
finsent/brief.py             rapport entreprise et son évaluation
finsent/verif.py             vérifie que les nombres du LLM existent dans les sources
finsent/registre.py          charge n'importe quel modèle par son nom
finsent/evaluate.py          évaluation, results.json et graphiques
finsent/app.py               application Streamlit (5 onglets)
data/                        index ChromaDB, embeddings, titres générés (CSV)
models/                      DistilRoBERTa fine-tuné
.streamlit/config.toml       couleurs de l'application
results/                     résultats JSON, cache du LLM et graphiques
```
