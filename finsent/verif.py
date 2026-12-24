"""Vérifications automatiques des textes du LLM : langue, et nombres présents dans les phrases sources."""
import re

# Un nombre : 1 200 / 1,200 / 1.2 / 1,2 / 15 (espaces acceptés seulement comme séparateur de milliers)
NOMBRE = re.compile(r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)*")


MOTS_FRANCAIS = {"le", "la", "les", "un", "une", "des", "du", "de", "et", "est", "sont", "en", "au", "aux", "son", "sa",
                 "ses", "pour", "par", "dans", "avec", "sur", "que", "qui", "d", "l"}


def est_francais(texte):
    """Test simple : au moins 15 % des mots sont des petits mots français (0 à 5 % en anglais)."""
    mots = re.findall(r"[^\W\d_]+", texte.lower())
    return len(mots) >= 3 and sum(m in MOTS_FRANCAIS for m in mots) / len(mots) >= 0.15


def nettoyer(texte):
    """Le corpus contient des espaces au milieu des nombres : 'EUR0 .12' -> 'EUR0.12', '1 ,2' -> '1,2'."""
    return re.sub(r"(\d) ([.,]\d)", r"\1\2", texte)


def valeurs(nombre):
    """Lectures possibles d'un nombre, car '1,200' peut valoir 1200 (anglais) ou 1.2 (français)."""
    brut = re.sub(r"[ \u00a0\u202f]", "", nombre)
    lectures = {re.sub(r"[.,]", "", brut)} if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", brut) else set()
    lectures.add(brut.replace(",", "."))                      # la virgule est une décimale
    if "," in brut and "." in brut:
        lectures |= {brut.replace(",", ""), brut.replace(".", "").replace(",", ".")}
    resultat = set()
    for l in lectures:
        try:
            resultat.add(float(l))
        except ValueError:
            pass  # ex. une date 28.02.2008 : pas un nombre décimal
    return resultat or {brut}


def nombres_absents(texte, sources):
    """Nombres du texte qui n'apparaissent dans aucune phrase source (liste vide = vérification réussie)."""
    connus = set()
    for s in sources:
        for n in NOMBRE.findall(nettoyer(s)):
            connus |= valeurs(n)
            if len(re.findall(r"[.,]", n)) >= 2:  # date 28.02.2008 : l'année seule est aussi acceptée
                connus |= {float(p) for p in re.findall(r"\d+", n) if len(p) == 4}
    return [n for n in NOMBRE.findall(nettoyer(texte)) if not valeurs(n) & connus]
