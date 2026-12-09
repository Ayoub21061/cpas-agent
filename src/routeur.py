"""
Routeur : décide quel agent traite le message, ou s'il est hors sujet.

Un seul appel au LLM, avec une sortie structurée (une des 4 classes) :

    message + agent actuel + dernière réponse
            │
            ▼
        LLM routeur  ──►  "questions" | "situation" | "lettre" | "hors_sujet"
            │
            ├─ hors_sujet → message fixe qui présente l'agent (pas d'agent lancé)
            └─ sinon      → l'agent de cette classe (agents.py)

Pourquoi un routeur LLM et pas seulement le menu du site :
    la personne peut changer de demande en cours de route (« et tu peux
    m'écrire une lettre ? » dans le menu situation). Le menu reste une
    indication : c'est « l'agent actuel », que le routeur garde en cas de
    doute ou quand le message répond à la question de l'agent (« 2 »).

C'est la partie « pipeline avec routage » demandée dans les consignes :
    routeur (sortie structurée) → agent → recherche → rédaction (sortie
    structurée) → citations vérifiées par le code.
"""

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from generate import get_llm, get_llm_traduction, load_prompt, log_call

# v1 : prompts/routeur.yaml (12/15 sur test_routeur.py)
# v2 : questions/situation mieux séparés, exemples (voir l'en-tête du fichier)
PROMPT_ROUTEUR = Path("prompts/routeur_v2.yaml")
CLASSES = ("questions", "situation", "lettre", "hors_sujet")

# Au plus ce nombre de mots pour être une « réponse courte » (« Jette »,
# « Sam Dupont », « 2 enfants », « oui je suis seule »).
MOTS_REPONSE_COURTE = 4


# 1. Format de sortie imposé au LLM
# with_structured_output() oblige le modèle à renvoyer ce JSON, validé par
# Pydantic. Literal limite la classe aux 4 valeurs : le modèle ne peut pas
# inventer un agent qui n'existe pas.
class ClassementMessage(BaseModel):
    classe: Literal["questions", "situation", "lettre", "hors_sujet"] = Field(
        description="Agent qui doit traiter le message, ou hors_sujet."
    )
    raison: str = Field(description="Une phrase courte qui justifie le choix (pour les logs).")


# 2. Réponse courte à une question de l'assistant : décidée par le code
def est_reponse_courte(message, derniere_reponse):
    """
    Vrai si la dernière réponse de l'assistant était une question (elle se
    termine par « ? ») et que le message est très court.
    Exemple : « Dans quelle commune habitez-vous ? » → « Jette ».

    Pourquoi dans le code et pas seulement dans le prompt : avec la v1,
    Ministral 3B classait « Jette » et « Sam Dupont » hors sujet malgré la
    règle écrite dans le prompt. Seul, un nom propre ressemble à du hors
    sujet ; la règle de code ne dépend pas du modèle. En plus, elle évite
    un appel au LLM (moins de tokens, moins d'énergie).
    """
    if not derniere_reponse or not derniere_reponse.rstrip().endswith("?"):
        return False
    return len(message.split()) <= MOTS_REPONSE_COURTE


# 3. Le routeur
def router(message, agent_actuel="questions", derniere_reponse="", llm=None):
    """
    Renvoie la classe du message : "questions", "situation", "lettre" ou "hors_sujet".

    message          : le message de la personne, tel qu'elle l'a écrit.
    agent_actuel     : le menu choisi sur le site (ou le dernier agent utilisé).
    derniere_reponse : la dernière réponse de l'assistant, pour comprendre les
                       réponses courtes. Raccourcie à 300 caractères (tokens).
    llm              : modèle à utiliser. Par défaut, le modèle des appels
                       courts (TRADUCTION_MODEL s'il est défini, sinon LLM_MODEL).

    En cas de problème (JSON invalide), on garde l'agent actuel : mieux vaut
    laisser l'agent répondre que dire à tort « hors sujet ».
    """
    # Étape 1 : réponse courte à une question de l'assistant → on reste chez
    # l'agent actuel, sans appeler le LLM. On le logge quand même (0 token),
    # pour compter les appels évités dans le bilan d'impact.
    if est_reponse_courte(message, derniere_reponse):
        log_call({
            "date": datetime.now(timezone.utc).isoformat(),
            "etape": "routeur",
            "modele": None,
            "prompt_version": "regle_reponse_courte",
            "question": message,
            "agent_actuel": agent_actuel,
            "classe": agent_actuel,
            "raison": "réponse courte à une question de l'assistant (règle du code)",
            "erreur_format": False,
            "tokens_entree": 0,
            "tokens_sortie": 0,
            "latence_s": 0.0,
        })
        return agent_actuel

    # Étape 2 : sinon, classement par le LLM (sortie structurée)
    llm = llm or get_llm_traduction(get_llm())
    template, version = load_prompt(PROMPT_ROUTEUR)
    chaine = template | llm.with_structured_output(ClassementMessage, include_raw=True)

    debut = time.perf_counter()
    sortie = chaine.invoke({
        "message": message,
        "agent_actuel": agent_actuel,
        "derniere_reponse": (derniere_reponse or "aucune")[:300],
    })
    latence = time.perf_counter() - debut

    brut, parsed = sortie["raw"], sortie["parsed"]
    usage = getattr(brut, "usage_metadata", None) or {}
    classe = parsed.classe if parsed else agent_actuel

    # Même format de log que les autres étapes : cet appel compte dans le
    # coût (tokens, latence) et donc dans l'impact environnemental.
    log_call({
        "date": datetime.now(timezone.utc).isoformat(),
        "etape": "routeur",
        "modele": getattr(llm, "model", None) or getattr(llm, "model_name", None),
        "prompt_version": version,
        "question": message,
        "agent_actuel": agent_actuel,
        "classe": classe,
        "raison": parsed.raison if parsed else None,
        "erreur_format": parsed is None,
        "tokens_entree": usage.get("input_tokens"),
        "tokens_sortie": usage.get("output_tokens"),
        "latence_s": round(latence, 3),
    })
    return classe