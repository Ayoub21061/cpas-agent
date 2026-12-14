"""
Générer la réponse.

Chaîne complète :
    question → search() → extraits numérotés → LLM → réponse + sources

Routage, AVANT la recherche, sur la question d'origine :
    - hors sujet (rien à voir avec le CPAS) → message HORS_SUJET, on s'arrête là
    - sinon → recherche + génération ; si les documents ne contiennent pas
      la réponse → message PAS_DE_REPONSE (« adressez-vous à votre CPAS »)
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

from contextvars import ContextVar

# Identifiant de la requête web en cours (fixé par app.py) : chaque appel au
# LLM journalisé pendant cette requête le porte, pour additionner les appels
# d'une même question (impact par type de requête, impact.py).
REQUETE = ContextVar("requete", default=None)

load_dotenv()

# Prompt de rédaction de la réponse. Versions : answer.yaml (v1), answer_v2
# (langue), answer_v3 (extraits contradictoires), answer_v4 (v2 + réponse
# directe et nom exact de l'aide, testée le 13/12 et rejetée : couverture des
# faits 0,78 contre 0,91-0,98 avec la v2). Pour l'ablation, sans toucher au code :
#   ANSWER_PROMPT=prompts/answer/answer_v2.yaml python evaluation/evaluate.py --split dev
PROMPT_PATH = Path(os.getenv("ANSWER_PROMPT", "prompts/answer/answer_v2.yaml"))
LOG_PATH = Path("logs/llm_calls.jsonl")

# Prompt du classement « hors sujet / sans réponse » (voir est_hors_sujet)
PROMPT_HORS_SUJET = Path("prompts/hors_sujet/hors_sujet.yaml")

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


# 2. Choix du modèle (API Mistral ou Ollama en local)

# Modèle utilisé par défaut pour chaque fournisseur, si LLM_MODEL est vide.
MODELES_PAR_DEFAUT = {
    "mistral": "ministral-3b-latest",
    "ollama": "ministral-3:3b",
}


def construire_llm(provider, modele=None):
    """
    Crée le modèle de chat LangChain pour un fournisseur donné.
    Les deux classes ont la même interface (invoke, with_structured_output,
    bind_tools), donc le reste du code ne dépend pas du fournisseur.
    temperature=0 : le modèle choisit toujours le mot le plus probable, donc
    les réponses sont stables d'une exécution à l'autre.
    """
    modele = modele or MODELES_PAR_DEFAUT[provider]
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=modele, temperature=0)
    # Clé lue dans la variable d'environnement MISTRAL_API_KEY.
    from langchain_mistralai import ChatMistralAI
    return ChatMistralAI(model=modele, temperature=0)


def get_llm():
    """
    Modèle qui rédige les réponses (chaîne RAG, étape 7).
    Le fournisseur se choisit dans le fichier .env, sans toucher au code :
        LLM_PROVIDER=mistral   (par défaut)  → API Mistral, il faut MISTRAL_API_KEY
        LLM_PROVIDER=ollama                   → modèle local servi par Ollama
    Le nom du modèle se règle avec LLM_MODEL (sinon MODELES_PAR_DEFAUT).
    """
    provider = os.getenv("LLM_PROVIDER", "mistral")
    return construire_llm(provider, os.getenv("LLM_MODEL"))


def get_llm_agent():
    """
    Modèle qui fait tourner la boucle des agents (choix des outils).
    Si AGENT_MODEL est défini dans le .env, on utilise ce modèle : choisir le
    bon outil avec les bons arguments demande plus qu'écrire 5 phrases à
    partir d'extraits, un modèle plus grand peut être nécessaire (ex.
    mistral-small-latest), sans grossir le modèle de rédaction.
    Sinon, le même que get_llm(). À comparer dans l'ablation (score et gCO2e).
    """
    modele = os.getenv("AGENT_MODEL")
    if not modele:
        return get_llm()
    return construire_llm(os.getenv("LLM_PROVIDER", "mistral"), modele)


def get_llm_traduction(llm_principal):
    """
    Modèle utilisé pour les appels courts (traduction, reformulation, routeur).
    Par défaut, le même que pour la réponse. Si TRADUCTION_MODEL est défini
    dans le .env, on utilise ce modèle, par exemple un modèle plus grand,
    meilleur en turc ou en arabe, pour ces appels courts uniquement.
    """
    modele = os.getenv("TRADUCTION_MODEL")
    if not modele:
        return llm_principal
    return construire_llm(os.getenv("LLM_PROVIDER", "mistral"), modele)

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
# Champs qui peuvent contenir les mots de la personne (sa question, la réponse,
# ou la « raison » du routeur, qui la paraphrase) : jamais écrits dans les logs.
# Filtrés ici, à un seul endroit, pour qu'aucun appel ne puisse l'oublier.
CHAMPS_PRIVES = {"question", "reponse", "raison"}


def log_call(entree):
    """Ajoute une ligne JSON par appel au LLM dans logs/llm_calls.jsonl.
    Sans le texte de la personne (CHAMPS_PRIVES) : seulement des mesures."""
    entree = {k: v for k, v in entree.items() if k not in CHAMPS_PRIVES}
    entree.setdefault("requete", REQUETE.get())
    LOG_PATH.parent.mkdir(exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entree, ensure_ascii=False) + "\n")

# 4b. Option B : traduire la question en français pour la recherche
PROMPT_TRADUCTION = Path("prompts/traduction/traduction.yaml")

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
PROMPT_REFORMULATION = Path("prompts/reformulation/reformulation_v3.yaml")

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


# 4d. Routeur : la question est-elle hors sujet ?
# Utilisé par generate() (chaîne fixe, évaluée par evaluate.py). Le site, lui,
# utilise routeur.py, qui choisit en plus l'agent (4 classes).
def est_hors_sujet(question, llm):
    """
    Appelée en PREMIER, sur la question d'origine (dans n'importe quelle langue),
    avant la traduction, la reformulation et la recherche.

    Pourquoi avant (v2) : la v1 classait seulement quand il n'y avait pas de
    réponse, sur la question traduite ou reformulée. Constat en test : avec
    l'historique, « Qui a gagné le Ballon d'or ? » était reformulée en question
    sur le CPAS, la recherche trouvait de vrais extraits et le modèle répondait
    à côté. La question d'origine, elle, n'est influencée ni par la traduction
    ni par l'historique.

    Renvoie True si la question n'a rien à voir avec le CPAS.
    En cas de problème (JSON invalide), on renvoie False : il vaut mieux
    chercher une réponse que dire à tort « hors sujet ».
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

# Nombre d'extraits récupérés. 4 → 6 (front de Pareto, results/impact/*_pareto_FRA.*) :
# couverture des faits 0,83 → 0,94 (dev) et 0,64 → 0,86 (test) avec ministral-3b,
# pour +35 % de tokens d'entrée ; précision des citations un peu plus basse.
K_EXTRAITS = 6


# def generate(question, k=4, public="général", commune=None, max_distance=MAX_DISTANCE, llm=None):
def generate(question, k=K_EXTRAITS, public="général", commune=None, max_distance=MAX_DISTANCE, llm=None,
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

    llm = llm or get_llm()
    llm_pretraitement = get_llm_traduction(llm)

    # 5.1 Routeur : question hors sujet ? → message fixe, et on s'arrête là :
    # pas de traduction, pas de recherche, pas de génération (appels évités).
    # On classe la question D'ORIGINE, pas la version traduite ou reformulée.
    if est_hors_sujet(question, llm_pretraitement):
        return {"reponse": hors_sujet(langue), "trouve": False, "sources": [],
                "extraits": [], "usage": None, "langue": langue,
                "question_recherche": question, "categorie": "hors_sujet"}

    # 5.1b Question pour la recherche (en français) :
    #   - avec historique : reformulée pour être comprise seule (+ traduite)
    #   - sans historique : seulement traduite si besoin (option B)
    if historique:
        question_recherche = reformuler(question, historique, llm_pretraitement)
    else:
        question_recherche = traduire_pour_recherche(question, langue, llm_pretraitement)
    # Question donnée au modèle pour rédiger. Avec historique, on garde la
    # question d'origine (elle fixe la langue de la réponse) et on ajoute la
    # version complète (elle donne le sens). Mesuré : avec la seule version
    # française, Ministral répondait en français à une question en néerlandais.
    if historique:
        question_reponse = f"{question}\n(Question complète : {question_recherche})"
    else:
        question_reponse = question


    # 5.2 à 5.6 : recherche + rédaction, dans une fonction à part pour que
    # les agents puissent l'utiliser comme outil (agents.py).
    return repondre_depuis_documents(
        question_recherche, question_reponse, langue, k=k, public=public,
        commune=commune, max_distance=max_distance, llm=llm,
        avec_historique=bool(historique))


def repondre_depuis_documents(question_recherche, question_reponse, langue, k=K_EXTRAITS,
                              public="général", commune=None,
                              max_distance=MAX_DISTANCE, llm=None, avec_historique=False):
    """
    Partie « RAG » de la chaîne : recherche dans l'index, puis rédaction par le
    LLM avec sortie structurée, puis citations construites par le code.

    question_recherche : question en français, envoyée à la recherche.
    question_reponse   : question donnée au modèle pour rédiger (elle fixe
                         aussi la langue de la réponse avec `langue`).
    Utilisée par generate() (pipeline) et par l'outil chercher_dans_documents
    des agents (agents.py). Même format de retour que generate().
    """
    llm = llm or get_llm()
    resultats = search(question_recherche, k=k, public=public, commune=commune)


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

    # Pas de réponse dans les documents. La question a déjà passé le routeur
    # (5.1), elle est donc pertinente : on oriente vers le CPAS.
    def resultat_sans_reponse(usage=None):
        return resultat(pas_de_reponse(langue), False, [], usage, categorie="sans_reponse")

    # 5.2 Rien de pertinent → réponse fixe, sans appel au LLM pour rédiger
    # On regarde la MEILLEURE distance (min) et pas celle du 1er extrait : en
    # recherche hybride (search.py), le 1er extrait n'est pas forcément le
    # plus proche par le sens. En recherche vecteur seule, c'est identique.
    if not resultats or (max_distance is not None and min(s for _, s in resultats) > max_distance):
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
        "question": question_reponse,
        "tokens_entree": usage.get("input_tokens"),
        "tokens_sortie": usage.get("output_tokens"),
        "latence_s": round(latence, 3),
        "erreur_format": parsed is None,
        "langue": langue,
        "avec_historique": avec_historique,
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
    # valide. Sans source, la réponse n'est pas vérifiable → message fixe.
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