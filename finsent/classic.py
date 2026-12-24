"""Modèles « légers » : classe majoritaire, lexiques, Naive Bayes codé à la main, TF-IDF + régression logistique.

Chaque fonction build_xxx(train, val) renvoie (predict, params) :
- predict(liste_de_phrases) -> liste de labels
- params : les réglages choisis sur la validation
"""
import warnings

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB

from finsent.data import LABELS

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")  # avertissement sur le paramètre C


# ---------- Outils communs ----------

def f1_macro(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", labels=LABELS)


def scores_to_labels(scores, seuil):
    """score > seuil -> positive, score < -seuil -> negative, sinon neutral."""
    return ["positive" if s > seuil else "negative" if s < -seuil else "neutral" for s in scores]


def tune_threshold(scores_val, y_val):
    """Choisit le seuil qui donne le meilleur F1-macro sur la validation."""
    grille = np.round(np.arange(0.0, 0.55, 0.05), 2)
    meilleur = max(grille, key=lambda t: f1_macro(y_val, scores_to_labels(scores_val, t)))
    return float(meilleur)


def lexicon_model(score_fn, val):
    """Construit un modèle à partir d'une fonction de score (lexique) + seuil réglé sur val."""
    seuil = tune_threshold(score_fn(val["sentence"]), val["label"])
    return (lambda phrases: scores_to_labels(score_fn(phrases), seuil)), {"seuil": seuil}


# ---------- 1. Classe majoritaire ----------

def build_majority(train, val):
    classe = train["label"].mode()[0]
    return (lambda phrases: [classe] * len(phrases)), {"classe": classe}


# ---------- 2. Lexiques : VADER, TextBlob, Loughran-McDonald ----------

def build_vader(train, val):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    vader = SentimentIntensityAnalyzer()
    return lexicon_model(lambda ps: [vader.polarity_scores(p)["compound"] for p in ps], val)


def build_textblob(train, val):
    from textblob import TextBlob
    return lexicon_model(lambda ps: [TextBlob(p).sentiment.polarity for p in ps], val)


def build_lm(train, val):
    import pysentiment2 as ps
    lm = ps.LM()
    return lexicon_model(lambda phrases: [lm.get_score(lm.tokenize(p))["Polarity"] for p in phrases], val)


# ---------- 3. Naive Bayes codé à la main ----------

class NaiveBayesMain:
    """Naive Bayes multinomial avec lissage de Laplace (alpha)."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes = np.unique(y)
        # log P(classe)
        self.log_prior = np.log(np.array([np.mean(y == c) for c in self.classes]))
        # log P(mot | classe) = (compte + alpha) / (total + alpha * taille_vocabulaire)
        comptes = np.array([np.asarray(X[y == c].sum(axis=0)).ravel() for c in self.classes])
        comptes = comptes + self.alpha
        self.log_vraisemblance = np.log(comptes / comptes.sum(axis=1, keepdims=True))
        return self

    def log_scores(self, X):
        return X @ self.log_vraisemblance.T + self.log_prior

    def predict(self, X):
        return self.classes[np.argmax(self.log_scores(X), axis=1)]


def build_naive_bayes(train, val):
    vec = CountVectorizer()
    X_train = vec.fit_transform(train["sentence"])
    X_val = vec.transform(val["sentence"])
    # Réglage de alpha sur la validation
    alphas = [0.1, 0.25, 0.5, 1.0, 2.0]
    alpha = max(alphas, key=lambda a: f1_macro(
        val["label"], NaiveBayesMain(a).fit(X_train, train["label"]).predict(X_val)))
    nb = NaiveBayesMain(alpha).fit(X_train, train["label"])

    # Vérification : mêmes prédictions que sklearn MultinomialNB
    sk = MultinomialNB(alpha=alpha).fit(X_train, train["label"])
    identiques = bool((sk.predict(X_val) == nb.predict(X_val)).all())
    assert identiques, "Le Naive Bayes codé à la main ne correspond pas à sklearn !"

    predict = lambda phrases: list(nb.predict(vec.transform(phrases)))
    return predict, {"alpha": alpha, "identique_a_sklearn": identiques}


# ---------- 4. TF-IDF + régression logistique ----------

def build_logreg(train, val):
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    X_train = vec.fit_transform(train["sentence"])
    X_val = vec.transform(val["sentence"])

    def entraine(C):
        return LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X_train, train["label"])

    # Réglage de C sur la validation
    grille = [0.3, 1, 3, 10, 30, 100]
    C = max(grille, key=lambda c: f1_macro(val["label"], entraine(c).predict(X_val)))
    clf = entraine(C)
    predict = lambda phrases: list(clf.predict(vec.transform(phrases)))
    return predict, {"C": C}


# Liste des modèles classiques : nom affiché -> fonction de construction
CLASSIC_MODELS = {
    "Classe majoritaire": build_majority,
    "VADER": build_vader,
    "TextBlob": build_textblob,
    "Loughran-McDonald": build_lm,
    "Naive Bayes (main)": build_naive_bayes,
    "TF-IDF + Rég. logistique": build_logreg,
}
