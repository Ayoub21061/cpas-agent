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

PROMPT_ROUTEUR = Path("prompts/routeur.yaml")
CLASSES = ("questions", "situation", "lettre", "hors_sujet")


# 1. Format de sortie imposé au LLM
# with_structured_output() oblige le modèle à renvoyer ce JSON, validé par
# Pydantic. Literal limite la classe aux 4 valeurs : le modèle ne peut pas
# inventer un agent qui n'existe pas.
class ClassementMessage(BaseModel):
    classe: Literal["questions", "situation", "lettre", "hors_sujet"] = Field(
        description="Agent qui doit traiter le message, ou hors_sujet."
    )
    raison: str = Field(description="Une phrase courte qui justifie le choix (pour les logs).")


# 2. Le routeur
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