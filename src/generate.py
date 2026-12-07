"""
Générer la réponse.

Chaîne complète :
    question → search() → extraits numérotés → LLM → réponse + sources

Quand les documents ne contiennent pas la réponse, la question est classée :
    - hors sujet   (rien à voir avec le CPAS)        → message HORS_SUJET
    - sans réponse (pertinente, mais info absente)   → message PAS_DE_REPONSE
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langue import detecter_langue, nom_langue, pas_de_reponse, hors_sujet

from memoire import formater_historique
from search import search

from metadata import load_sources

load_dotenv()

# PROMPT_PATH = Path("prompts/answer.yaml")
PROMPT_PATH = Path("prompts/answer_v2.yaml")
# PROMPT_PATH = Path("prompts/answer_v3.yaml")
LOG_PATH = Path("logs/llm_calls.jsonl")

# Prompt du classement « hors sujet / sans réponse » (voir est_hors_sujet)
PROMPT_HORS_SUJET = Path("prompts/hors_sujet.yaml")

# # Message renvoyé quand la recherche ne trouve rien d'exploitable.
# # Ecrit en dur : pas besoin d'appeler le LLM pour dire « je ne sais pas ».
# PAS_DE_REPONSE = (
#     "Je n'ai pas trouvé cette information dans mes documents. "
#     "Le mieux est de poser la question directement à votre CPAS."
# )

# Table « titre du document → URL d'origine », construite une seule fois
# au chargement du module (pas à chaque question).
# Le titre sert de clé : il est à la fois dans sources.csv et dans les
# métadonnées de chaque extrait (doc.metadata["titre"]), donc pas besoin
# de réindexer le corpus pour avoir les liens.
# Colonne absente ou vide → "" : le site affichera le titre sans lien.
URLS = {s["titre"]: (s.get("url") or "").strip() for s in load_sources()}


# 1. Formats de sortie imposés au LLM

# Avec with_structured_output(), LangChain demande au modèle de répondre en
# JSON qui respecte ce schéma, puis le valide avec Pydantic. Si le JSON est
# invalide, on obtient une erreur au lieu d'un texte libre à parser à la main.

class ReponseLLM(BaseModel):
    # reponse: str = Field(description="Réponse en français simple, 5 phrases maximum.")
    reponse: str = Field(description="Réponse simple dans la langue demandée, 5 phrases maximum.")
    sources: list[int] = Field(
        default_factory=list,
        description="Numéros des extraits réellement utilisés pour répondre.",
    )

    trouve: bool = Field(
        description="true si les extraits contiennent la réponse, sinon false."
    )


class ClassementQuestion(BaseModel):
    # Sortie structurée du classement : le modèle doit renvoyer ce JSON,
    # validé par Pydantic.
    hors_sujet: bool = Field(
        description="true si la question n'a aucun lien avec le CPAS ou les aides sociales."
    )
    raison: str = Field(
        description="Une phrase courte qui justifie le choix (pour les logs)."
    )


# 2. Choix du modèle (API Mistral ou ollama si en local)
def get_llm():
    """
    Le fournisseur se choisit dans le fichier .env, sans toucher au code :
        LLM_PROVIDER=mistral   (par défaut)  → API Mistral, il faut MISTRAL_API_KEY
        LLM_PROVIDER=ollama                   → modèle local servi par Ollama
    Le nom du modèle se règle avec LLM_MODEL.
    temperature=0 : le modèle choisit toujours le mot le plus probable, donc
    les réponses sont stables d'une exécution à l'autre.
    """
    provider = os.getenv("LLM_PROVIDER", "mistral")
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=os.getenv("LLM_MODEL", "ministral-3:3b"), temperature=0)

    from langchain_mistralai import ChatMistralAI
    return ChatMistralAI(model=os.getenv("LLM_MODEL", "ministral-3b-latest"), temperature=0)

def get_llm_traduction(llm_principal):
    """
    Modèle utilisé pour traduire la question (option B).
    Par défaut, le même que pour la réponse. Si TRADUCTION_MODEL est défini
    dans le .env, on utilise ce modèle, par exemple un modèle plus grand,
    meilleur en turc ou en arabe, pour cet appel court uniquement.
    """
    modele = os.getenv("TRADUCTION_MODEL")
    if not modele:
        return llm_principal
    from langchain_mistralai import ChatMistralAI
    return ChatMistralAI(model=modele, temperature=0)

# 3. Prompt
def load_prompt(path=PROMPT_PATH):
    """Lit le prompt versionné (YAML) et en fait un ChatPromptTemplate."""
    with open(path, encoding="utf-8") as f:
        p = yaml.safe_load(f)
    template = ChatPromptTemplate.from_messages([("system", p["system"]), ("user", p["user"])])
    return template, p["version"]

# Corrections relues par l'équipe : certains passages du corpus contiennent
# une règle dépassée. On ne les supprime pas (le reste du passage est juste),
# on y attache une note que le modèle lit avec l'extrait.
CORRECTIONS_PATH = Path("data/corrections.csv")


def charger_corrections():
    if not CORRECTIONS_PATH.exists():
        return {}
    import csv
    with open(CORRECTIONS_PATH, encoding="utf-8") as f:
        return {(c["titre"], int(c["page"])): c["correction"]
                for c in csv.DictReader(f, delimiter=";")}


CORRECTIONS = charger_corrections()


def format_contexte(resultats):
    """
    Transforme les résultats de search() en texte pour le prompt.
    Chaque extrait reçoit un numéro (1, 2, 3...) que le LLM citera.
    Les balises <extrait> séparent clairement les documents des instructions,
    ce qui limite l'injection de prompt via un document.
    """
    blocs = []
    for i, (doc, _score) in enumerate(resultats, start=1):
        m = doc.metadata
        entete = f"{m['titre']}, p. {m['page']}, document daté de {m['date']}"
        texte = doc.page_content
        correction = CORRECTIONS.get((m["titre"], int(m["page"])))
        if correction:
            texte += f"\n[CORRECTION de l'équipe : {correction}]"
        blocs.append(f'<extrait numero="{i}" source="{entete}">\n{texte}\n</extrait>')
    return "\n\n".join(blocs)


# 4. Journalisation (pour mesurer coût, latence et impact environnemental)
def log_call(entree):
    """Ajoute une ligne JSON par appel au LLM dans logs/llm_calls.jsonl."""
    LOG_PATH.parent.mkdir(exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entree, ensure_ascii=False) + "\n")

# 4b. Option B : traduire la question en français pour la recherche
PROMPT_TRADUCTION = Path("prompts/traduction.yaml")

def traduire_pour_recherche(question, langue, llm):
    """
    Les documents sont en français. Une question en néerlandais ou en arabe
    retrouve mal les bons passages (mesuré : distance 0,47 à 0,49 contre 0,25
    en français). On la traduit donc en français, seulement pour la recherche.
    Questions en français : aucun appel, la question est renvoyée telle quelle.
    """
    if langue == "fr":
        return question
    template, version = load_prompt(PROMPT_TRADUCTION)
    debut = time.perf_counter()
    message = (template | llm).invoke({"question": question})
    latence = time.perf_counter() - debut
    usage = message.usage_metadata or {}
    log_call({
        "date": datetime.now(timezone.utc).isoformat(),
        "etape": "traduction",
        "modele": getattr(llm, "model", None) or getattr(llm, "model_name", None),
        "prompt_version": version,
        "question": question,
        "langue": langue,
        "tokens_entree": usage.get("input_tokens"),
        "tokens_sortie": usage.get("output_tokens"),
        "latence_s": round(latence, 3),
    })
    # return message.content.strip()
    # Sécurité : on ne garde que la première ligne non vide, sans mise en forme,
    # au cas où le modèle proposerait quand même plusieurs versions.
    lignes = [l.strip() for l in message.content.splitlines() if l.strip()]
    traduction = lignes[0].replace("**", "").strip(' "«»') if lignes else ""
    return traduction or question

# 4c. Questions de suivi : reformuler avec l'historique (fenêtre glissante)
PROMPT_REFORMULATION = Path("prompts/reformulation_v3.yaml")

def reformuler(question, historique, llm):
    """
    "Et pour le loyer ?" ne veut rien dire seul : la recherche ne trouverait
    rien. On réécrit la question pour qu'elle se comprenne sans l'historique,
    directement en français (remplace la traduction quand il y a un historique).
    Sans historique : on ne fait rien ici, la traduction habituelle s'applique.
    """
    template, version = load_prompt(PROMPT_REFORMULATION)
    debut = time.perf_counter()
    message = (template | llm).invoke({"question": question,
                                       "historique": formater_historique(historique)})
    latence = time.perf_counter() - debut
    usage = message.usage_metadata or {}
    log_call({
        "date": datetime.now(timezone.utc).isoformat(),
        "etape": "reformulation",
        "modele": getattr(llm, "model", None) or getattr(llm, "model_name", None),
        "prompt_version": version,
        "question": question,
        "nb_echanges": len(historique),
        "tokens_entree": usage.get("input_tokens"),
        "tokens_sortie": usage.get("output_tokens"),
        "latence_s": round(latence, 3),
    })
    # Même garde-fou que la traduction : première ligne, sans mise en forme.
    lignes = [l.strip() for l in message.content.splitlines() if l.strip()]
    reformulee = lignes[0].replace("**", "").strip(' "«»') if lignes else ""
    return reformulee or question


# 4d. Pas de réponse : question hors sujet ou juste sans information ?
def est_hors_sujet(question, llm):
    """
    Appelée UNIQUEMENT quand l'agent n'a pas trouvé de réponse : les
    questions qui ont une réponse ne coûtent donc aucun appel en plus.
    Renvoie True si la question n'a rien à voir avec le CPAS,
    False si elle est pertinente mais que les documents ne contiennent pas l'info.

    En cas de problème (JSON invalide), on renvoie False : il vaut mieux
    orienter quelqu'un vers son CPAS que lui dire à tort « hors sujet ».
    """
    template, version = load_prompt(PROMPT_HORS_SUJET)
    chaine = template | llm.with_structured_output(ClassementQuestion, include_raw=True)

    debut = time.perf_counter()
    sortie = chaine.invoke({"question": question})
    latence = time.perf_counter() - debut

    brut, parsed = sortie["raw"], sortie["parsed"]
    usage = getattr(brut, "usage_metadata", None) or {}

    # Même format de log que les autres étapes : cet appel compte dans le
    # coût (tokens, latence) et donc dans l'impact environnemental.
    log_call({
        "date": datetime.now(timezone.utc).isoformat(),
        "etape": "hors_sujet",
        "modele": getattr(llm, "model", None) or getattr(llm, "model_name", None),
        "prompt_version": version,
        "question": question,
        "tokens_entree": usage.get("input_tokens"),
        "tokens_sortie": usage.get("output_tokens"),
        "latence_s": round(latence, 3),
        "erreur_format": parsed is None,
        "hors_sujet": parsed.hors_sujet if parsed else None,
        "raison": parsed.raison if parsed else None,
    })

    return bool(parsed and parsed.hors_sujet)


# 5. Fonction principale
# Seuil calibré sur un premier test (test_rag.py, 6 questions) :
#   questions couvertes : meilleure distance entre 0.24 et 0.33
#   questions hors sujet : meilleure distance entre 0.49 et 0.53
# 0.45 sépare les deux groupes. À revérifier quand le benchmark sera plus grand.
MAX_DISTANCE = 0.45


# def generate(question, k=4, public="général", commune=None, max_distance=MAX_DISTANCE, llm=None):
def generate(question, k=4, public="général", commune=None, max_distance=MAX_DISTANCE, llm=None,
             langue=None, historique=None):
    """
    Répond à une question à partir des documents indexés.

    max_distance : Chroma renvoie une DISTANCE (plus petit = plus proche).
        Si le meilleur extrait est plus loin que ce seuil, on considère qu'on
        n'a rien trouvé et on n'appelle pas le LLM pour rédiger (économie d'un appel).
        None = pas de filtre. Par défaut MAX_DISTANCE (voir plus haut).
    llm : permet d'injecter un autre modèle (tests, ablation). Par défaut get_llm().
    historique : derniers échanges [{"question", "reponse"}] (memoire.py).
        S'il est présent, la question est reformulée avant la recherche.

    Renvoie un dict :
        {"reponse": str, "trouve": bool,
         "sources":  [{"titre", "page", "date", "editeur", "extrait", "url"}...],
         "extraits": [{"titre", "page", "distance"}...],
         "usage":    {"modele", "tokens_entree", "tokens_sortie", "latence_s"} ou None,
         "langue": str, "question_recherche": str,
         "categorie": "repondu" | "sans_reponse" | "hors_sujet"}
    """

    # 5.0 Langue de la réponse, détectée par le code (sauf si on la donne)
    langue = langue or detecter_langue(question)

    # 5.1 Question pour la recherche (en français) :
    #   - avec historique : reformulée pour être comprise seule (+ traduite)
    #   - sans historique : seulement traduite si besoin (option B)
    llm = llm or get_llm()
    llm_pretraitement = get_llm_traduction(llm)
    if historique:
        question_recherche = reformuler(question, historique, llm_pretraitement)
    else:
        question_recherche = traduire_pour_recherche(question, langue, llm_pretraitement)
    resultats = search(question_recherche, k=k, public=public, commune=commune)

    # Question donnée au modèle pour rédiger. Avec historique, on garde la
    # question d'origine (elle fixe la langue de la réponse) et on ajoute la
    # version complète (elle donne le sens). Mesuré : avec la seule version
    # française, Ministral répondait en français à une question en néerlandais.
    if historique:
        question_reponse = f"{question}\n(Question complète : {question_recherche})"
    else:
        question_reponse = question

    # Extraits trouvés par search() (titre, page, distance), pour l'évaluation (hit@k)
    extraits = [{"titre": d.metadata["titre"], "page": d.metadata["page"],
                 "distance": round(s, 3)} for d, s in resultats]

    # Format de sortie commun à tous les cas.
    # categorie : "repondu", "sans_reponse" ou "hors_sujet"
    # (utile pour l'évaluation et, si besoin, pour l'affichage sur le site).
    def resultat(reponse, trouve, sources, usage=None, categorie="repondu"):
        return {"reponse": reponse, "trouve": trouve, "sources": sources,
                "extraits": extraits, "usage": usage, "langue": langue,
                "question_recherche": question_recherche, "categorie": categorie}

    # Pas de réponse dans les documents → on choisit le bon message.
    # On classe question_recherche (en français, et complétée par l'historique
    # s'il y en a un) : « et pour lui ? » seul serait impossible à classer.
    def resultat_sans_reponse(usage=None):
        if est_hors_sujet(question_recherche, llm_pretraitement):
            return resultat(hors_sujet(langue), False, [], usage, categorie="hors_sujet")
        return resultat(pas_de_reponse(langue), False, [], usage, categorie="sans_reponse")

    # 5.2 Rien de pertinent → pas d'appel au LLM pour rédiger,
    # mais on classe la question pour choisir le bon message.
    if not resultats or (max_distance is not None and resultats[0][1] > max_distance):
        return resultat_sans_reponse()

    # 5.3 Construction de la chaîne : prompt → LLM qui renvoie du JSON validé.
    # include_raw=True : on récupère aussi le message brut, qui contient le
    # nombre de tokens consommés (pour les logs et EcoLogits).
    template, version = load_prompt()
    chaine = template | llm.with_structured_output(ReponseLLM, include_raw=True)

    debut = time.perf_counter()
    sortie = chaine.invoke({"contexte": format_contexte(resultats), "question": question_reponse,
                            "langue": nom_langue(langue)})
    latence = time.perf_counter() - debut

    brut, parsed = sortie["raw"], sortie["parsed"]
    usage = getattr(brut, "usage_metadata", None) or {}
    # Coût de l'appel, renvoyé avec la réponse (pour l'évaluation)
    infos_appel = {
        "modele": getattr(llm, "model", None) or getattr(llm, "model_name", None),
        "tokens_entree": usage.get("input_tokens"),
        "tokens_sortie": usage.get("output_tokens"),
        "latence_s": round(latence, 3),
    }
    log_call({
        "date": datetime.now(timezone.utc).isoformat(),
        "etape": "generate",
        "modele": getattr(llm, "model", None) or getattr(llm, "model_name", None),
        "prompt_version": version,
        "question": question,
        "tokens_entree": usage.get("input_tokens"),
        "tokens_sortie": usage.get("output_tokens"),
        "latence_s": round(latence, 3),
        "erreur_format": parsed is None,
        "langue": langue,
        "avec_historique": bool(historique),
    })

    # 5.4 Le modèle n'a pas respecté le schéma JSON → on ne devine pas,
    # on répond comme si on n'avait rien trouvé (avec le bon message).
    if parsed is None:
        return resultat_sans_reponse(infos_appel)

    # 5.5 Citations construites par le code : on ne garde que les numéros
    # valides (entre 1 et k), sans doublons, dans l'ordre donné par le LLM.
    sources = []
    deja_vues = set()
    for n in dict.fromkeys(parsed.sources):
        if 1 <= n <= len(resultats):
            doc, _ = resultats[n - 1]
            m = doc.metadata
            if (m["titre"], m["page"]) in deja_vues:
                continue                     # même page, autre morceau
            deja_vues.add((m["titre"], m["page"]))
            sources.append({
                "titre": m["titre"],
                "page": m["page"],
                "date": m["date"],
                "editeur": m["editeur"],
                "extrait": doc.page_content[:200],
                # Lien construit par le CODE, jamais par le LLM (il pourrait
                # inventer une URL). "#page=N" demande au lecteur PDF du
                # navigateur d'ouvrir directement la bonne page.
                # Pas d'URL connue pour ce document → chaîne vide.
                "url": f"{URLS[m['titre']]}#page={m['page']}" if URLS.get(m["titre"]) else "",
            })

    # 5.6 « trouvé » est décidé par le CODE, pas par le LLM.
    # Constat en test : Ministral 3B répond correctement avec des sources,
    # mais met souvent trouve=false dans son JSON. On ne s'appuie donc pas sur
    # ce champ : une réponse est « trouvée » si elle cite au moins une source
    # valide. Sans source, la réponse n'est pas vérifiable → message fixe
    # (hors sujet ou sans réponse, selon le classement).
    if not sources:
        return resultat_sans_reponse(infos_appel)

    return resultat(parsed.reponse, True, sources, infos_appel)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--public", default="général")
    parser.add_argument("--commune", default=None)
    parser.add_argument("-k", type=int, default=4)
    args = parser.parse_args()

    r = generate(args.question, k=args.k, public=args.public, commune=args.commune)
    if r["question_recherche"] != args.question:
        print("Recherche faite avec :", r["question_recherche"])
    print(f"\n[{r['categorie']}]")
    print(r["reponse"])
    if r["sources"]:
        print("\nSources :")
        for s in r["sources"]:
            lien = f" → {s['url']}" if s.get("url") else ""
            print(f"  - {s['titre']} ({s['editeur']}, {s['date']}), p. {s['page']}{lien}")