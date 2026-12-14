"""
Recherche des extraits utiles dans les documents (étape « retrieval » du RAG).

Deux recherches possibles :

  - "vecteur" : recherche par le sens (embeddings mistral-embed, index Chroma).
                Trouve « aide pour payer mon loyer » même si le document dit
                « allocation loyer ». Mais les petites brochures sont noyées
                par les gros guides (Guide étudiants : 259 passages).

  - "hybride" (par défaut) : recherche par le sens + recherche par mots-clés
                (BM25), en complément. BM25 donne un score élevé aux passages qui
                contiennent les mots RARES de la question (« juridique »,
                « gratuits »), là où les embeddings ratent parfois.

Mesuré sur le benchmark (dev) : la recherche par le sens seule rate q54
(« conseils juridiques gratuits ») ; BM25 seul la trouve, mais rate d'autres
questions (q50, q57) que les embeddings trouvent. Les deux se complètent :
c'est pourquoi on les combine au lieu de remplacer l'une par l'autre.

Fusion (version 2, 13/12) : on GARDE les k passages trouvés par le sens,
et on AJOUTE au plus N_MOTS_CLES passages trouvés par BM25 qui n'y sont pas
déjà. Le modèle reçoit donc jusqu'à k + 2 extraits.
Version 1 testée et rejetée : fusion RRF (Reciprocal Rank Fusion), qui
classe les passages par 1 / (60 + rang) dans chaque liste et garde les k
premiers. Elle faisait sortir de bons passages trouvés par le sens (une
question de procédure refusée à tort, à chaque run). L'ajout, lui, ne peut
pas retirer un passage trouvé par le sens.

Format de retour identique dans les deux modes : liste de (Document, distance).
La distance est la distance Chroma (plus petit = plus proche), utilisée par
generate.py pour le seuil « rien de pertinent ». Un passage ajouté par BM25
n'a pas de distance connue : on lui donne la plus grande distance vue dans
la liste vectorielle (il ne peut donc pas, à lui seul, faire passer le seuil).

Utilisation :
    python src/search.py "Où avoir des conseils juridiques gratuits ?"
    python src/search.py "..." --mode vecteur
"""

import argparse
import os
import re
import unicodedata
from functools import lru_cache

from rank_bm25 import BM25Okapi

from index import get_store, load_chunks

# Mode par défaut, modifiable pour l'ablation :
#   RECHERCHE=vecteur python evaluation/evaluate.py ...   ou   --recherche vecteur
MODE_RECHERCHE = os.getenv("RECHERCHE", "hybride")

# Nombre maximal de passages ajoutés par la recherche par mots-clés.
N_MOTS_CLES = 2

# Mots trop fréquents pour aider à distinguer les passages (BM25).
MOTS_VIDES = set("""
le la les de des du un une et a au aux en est que qui quoi pour par sur dans
je j me mon ma mes il elle on ce ca se sa son ses ou si ne pas plus d l qu c s y
vous votre vos nous notre nos peut peux puis cpas
""".split())


# 1. Filtre public / commune (identique pour les deux recherches)

def build_filter(public="général", commune=None):
    """Filtre Chroma : documents généraux + ceux du public et de la commune de la personne."""
    publics = ["général"] if public == "général" else ["général", public]
    communes = ["toutes"] + ([commune] if commune else [])
    return {"$and": [{"public": {"$in": publics}},
                     {"commune": {"$in": communes}}]}


def passe_le_filtre(metadata, public="général", commune=None):
    """Même règle que build_filter, en Python (pour BM25, qui n'utilise pas Chroma)."""
    publics = ["général"] if public == "général" else ["général", public]
    communes = ["toutes"] + ([commune] if commune else [])
    return metadata["public"] in publics and metadata["commune"] in communes


# 2. Recherche par mots-clés (BM25)

def mots(texte):
    """Minuscules, sans accents, sans mots vides : « Gratuité » et « gratuite » → « gratuite »."""
    texte = unicodedata.normalize("NFKD", texte.lower().replace("’", "'"))
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    return [m for m in re.findall(r"[a-z0-9]+", texte) if m not in MOTS_VIDES and len(m) > 1]


@lru_cache(maxsize=1)
def index_bm25():
    """
    Index BM25 construit en mémoire au premier appel, à partir de
    data/chunks.jsonl (les mêmes passages que l'index Chroma). Rapide :
    1075 passages, moins d'une seconde. Pas de fichier à maintenir.
    """
    docs = load_chunks()
    return docs, BM25Okapi([mots(d.page_content) for d in docs])


def search_bm25(question, k=4, public="général", commune=None):
    """Les k passages qui contiennent le plus de mots rares de la question."""
    docs, bm25 = index_bm25()
    scores = bm25.get_scores(mots(question))
    candidats = [i for i, d in enumerate(docs) if passe_le_filtre(d.metadata, public, commune)]
    candidats.sort(key=lambda i: scores[i], reverse=True)
    return [docs[i] for i in candidats[:k] if scores[i] > 0]


# 3. Recherche par le sens (Chroma) et fusion

def search_vecteur(question, k=4, public="général", commune=None):
    store = get_store()
    return store.similarity_search_with_score(question, k=k, filter=build_filter(public, commune))


def cle(doc):
    """Identifiant d'un passage, commun aux deux recherches (champ id de chunks.jsonl)."""
    return str(doc.metadata["id"])


def search(question, k=4, public="général", commune=None, mode=None):
    """
    Renvoie les passages : liste de (Document, distance). k passages en mode
    "vecteur", jusqu'à k + N_MOTS_CLES en mode "hybride".
    mode : "hybride" ou "vecteur" (par défaut MODE_RECHERCHE).
    """
    mode = mode or MODE_RECHERCHE
    vecteur = search_vecteur(question, k=k, public=public, commune=commune)
    if mode == "vecteur" or not vecteur:
        return vecteur

    # Passages par mots-clés qui ne sont pas déjà dans la liste par le sens.
    deja = {cle(doc) for doc, _ in vecteur}
    ajouts = [doc for doc in search_bm25(question, k=k, public=public, commune=commune)
              if cle(doc) not in deja][:N_MOTS_CLES]

    # Pas de distance Chroma connue pour un ajout : on met la plus grande
    # distance vue (prudence pour le seuil de generate.py).
    pire = max(distance for _, distance in vecteur)
    return vecteur + [(doc, pire) for doc in ajouts]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--public", default="général")
    parser.add_argument("--commune", default=None)
    parser.add_argument("-k", type=int, default=6)
    parser.add_argument("--mode", choices=["hybride", "vecteur"], default=MODE_RECHERCHE)
    args = parser.parse_args()
    for doc, score in search(args.question, k=args.k, public=args.public,
                             commune=args.commune, mode=args.mode):
        m = doc.metadata
        print(f"\n[{score:.3f}] {m['titre']} (p. {m['page']}, {m['date']})")
        print(doc.page_content[:300].replace("\n", " "), "...")