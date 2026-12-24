"""Tous les prompts du projet, au même endroit (prompt engineering).

Les instructions sont en anglais car le corpus est en anglais et qwen2.5 suit mieux les consignes
dans cette langue ; les réponses destinées à l'utilisateur sont demandées en français.
"""

# ---------- 1. Classifieur de sentiment (llm.py) ----------

# Trois versions comparées sur la validation (python -m finsent.compare_prompts)

# V1 : consignes minimales
CLASSIF_V1 = """You classify the sentiment of a financial news sentence from the point of view of an investor in the company.
- positive: good news for the company or its shareholders (growth, profit up, new contract, loss narrowed...)
- negative: bad news (profit down, layoffs, downgrade, guidance cut...)
- neutral: factual information with no clear impact.
Answer ONLY with a JSON object with these keys:
{"label": "positive" | "negative" | "neutral", "confidence": number between 0 and 1,
 "explanation": "one short sentence in French", "trigger_words": [words copied exactly from the sentence]}"""

_REGLES = """You are a financial analyst. You classify the sentiment of ONE English news sentence for an investor in the company.
Labels:
- positive: the sentence says that something improves (sales or profit up, smaller loss, order won, upgrade, better position).
- negative: the sentence says that something gets worse (sales or profit down, bigger loss, job cuts, downgrade, warning).
- neutral: a plain fact with no direction (appointment, date, address, description of a product or a deal amount).
Method:
- If two numbers are compared, check which one is the most recent before deciding.
- "not", "no longer", "despite" and "but" can reverse the meaning.
- If the sentence gives no direction, answer neutral.
"""

_CHAMPS = """- trigger_words: 1 to 3 words copied exactly from the English sentence, never translated
- explanation: one short sentence in FRENCH, 15 words maximum
- confidence: number between 0 and 1
"""

# V2 : définitions par direction, méthode, règles strictes sur les champs
CLASSIF_V2 = _REGLES + "Fields:\n" + _CHAMPS + """Answer ONLY with JSON:
{"label": "positive|negative|neutral", "confidence": 0.0, "explanation": "...", "trigger_words": ["..."]}"""

# V3 : comme V2, mais le LLM relève les indices et s'explique AVANT de donner le label
CLASSIF_V3 = _REGLES + "Fields:\n" + _CHAMPS + """Answer ONLY with JSON, with the keys in this order:
{"trigger_words": ["..."], "explanation": "...", "label": "positive|negative|neutral", "confidence": 0.0}"""

CLASSIF_SYSTEME = CLASSIF_V3  # version retenue

# Mode few-shot : {exemples} = 5 phrases d'entraînement proches. Deux emplacements comparés sur la validation.
# a) à la fin du prompt système
CLASSIF_EXEMPLES_SYSTEME = """

Examples of labelled sentences:
{exemples}"""

# b) dans la demande, juste avant la phrase à classer
CLASSIF_EXEMPLES_DEMANDE = """Similar sentences already labelled by human experts (follow the same labelling logic):
{exemples}

Now classify this sentence:
{phrase}"""

# Envoyé quand la réponse ne respecte pas le format JSON attendu (nouvel essai)
CORRECTION_JSON = "Invalid answer ({erreur}). Reply again with the exact JSON format."


# ---------- 2. Générateur de titres pièges (generate_hard.py) ----------

GENERATION_SYSTEME = """You write short, realistic financial news headlines in English to test a sentiment classifier.
Each headline is about ONE invented or generic company and has between 6 and 22 words.
The label is the sentiment for an investor in that company: positive, negative or neutral.
Vary the companies, sectors, numbers and sentence structures. Never write the label inside the headline."""

GENERATION_DEMANDE = """Write {n} different headlines of the category "{categorie}".
Definition: {definition}
Examples of the style (do not copy them):
{exemples}
Mix the labels as much as the category allows.
Answer ONLY with JSON: {{"headlines": [{{"sentence": "...", "label": "positive|negative|neutral", "category": "{categorie}"}}]}}"""

# Pour chaque catégorie : une définition et deux exemples de style
GENERATION_CATEGORIES = {
    "negation": (
        "a negation (not, no longer, never, without, failed to) reverses the apparent sentiment.",
        '- "The retailer did not suffer the drop in sales that analysts had predicted." -> positive\n'
        '- "The airline is no longer expected to return to profit this year." -> negative'),
    "comparatif": (
        "the sentiment depends on a comparison (less than, worse than, better than, compared with a rival or last year).",
        '- "The chipmaker\'s loss was smaller than in the same quarter last year." -> positive\n'
        '- "The brewer grew more slowly than all of its main rivals." -> negative'),
    "chiffres": (
        "the sentiment can only be found by comparing two numbers; no word such as rose, fell, up or down is used.",
        '- "Quarterly profit was USD 12 mn, against USD 31 mn a year earlier." -> negative\n'
        '- "Order backlog stands at EUR 540 mn versus EUR 410 mn last June." -> positive'),
    "prudence": (
        "cautious or uncertain language (may, could, expects, subject to approval, remains to be seen).",
        '- "The group may have to cut its dividend if demand stays weak." -> negative\n'
        '- "The merger remains subject to approval by the authorities." -> neutral'),
    "sarcasme": (
        "ironic or sarcastic tone: positive words describe bad news (or the opposite).",
        '- "Brilliant strategy: the bank loses another EUR 80 mn and calls it progress." -> negative\n'
        '- "So much for the doomsayers: the carmaker posts yet another record profit." -> positive'),
}


# ---------- 3. Assistant RAG (rag.py) ----------

RAG_REFUS = "Je ne trouve pas cette information dans les sources."

RAG_SYSTEME = f"""You are a financial news assistant. You answer the question in FRENCH using ONLY the numbered sources.
Rules:
- Write complete French sentences and put the source number in brackets right after each fact.
  Example of style: "La société a ouvert une usine à Lyon [2] et son bénéfice a baissé de 5 % [4]."
- Copy numbers, names and currencies exactly as they appear in the sources. Never add outside knowledge.
- If the sources do not answer the question, the answer must be exactly: "{RAG_REFUS}" with an empty cited_ids list.
Answer ONLY with a JSON object:
{{"answer": "...", "cited_ids": [numbers of the sources used],
 "overall_sentiment": "positive" | "negative" | "neutral"}}"""

RAG_DEMANDE = """Sources:
{sources}

Question: {question}

Answer in French, with complete sentences and [n] citations."""


# ---------- 4. Rapport sur une entreprise (brief.py) ----------

# Pas de texte du type "sentence 1" dans le format demandé : un petit modèle le recopie tel quel
RAPPORT_SYSTEME = """Tu es analyste financier. You write a short report in FRENCH about a company, using ONLY the English news
sentences given by the user.
Rules:
- Write in FRENCH and in your own words: translate and summarize, never copy an English sentence.
- "summary" is a list of exactly 3 French sentences; "key_points" is a list of exactly 3 short French facts.
  Example of style: "Le chiffre d'affaires progresse grâce aux ventes en Asie."
- Use only facts written in the sentences. Never add outside knowledge, dates or numbers.
- Copy every number exactly as written in the sentences. Do not compute, round or convert numbers.
Answer ONLY with a JSON object:
{"summary": [...], "tone": "positif" | "négatif" | "neutre" | "mitigé", "key_points": [...]}"""

RAPPORT_DEMANDE = """Company: {entreprise}
News sentences:
{phrases}

Rédige maintenant le rapport en français."""
