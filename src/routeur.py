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
from memoire import pose_une_question

# v1 : prompts/routeur/routeur_v1.yaml (12/15 sur test_routeur.py)
# v2 : questions/situation mieux séparés, exemples (voir l'en-tête du fichier)
# v3 : + jugement d'urgence dans le même appel (voir l'en-tête du fichier)
PROMPT_ROUTEUR = Path("prompts/routeur/routeur_v5.yaml")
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
    # LLM-as-a-judge de l'urgence. Valeur par défaut « aucune » : si le modèle
    # oublie le champ, le JSON reste valide (les mots-clés de app.py restent
    # de toute façon le premier filet de sécurité).
    urgence: Literal["aucune", "vie", "danger", "rue"] = Field(
        default="aucune",
        description="Urgence signalée par le message : vie, danger, rue, ou aucune.",
    )


# 2. Réponse courte à une question de l'assistant : décidée par le code
def est_reponse_courte(message, derniere_reponse):
    """
    Vrai si la dernière réponse de l'assistant posait une question (un « ? »
    dans ses dernières lignes, voir memoire.pose_une_question) et que le
    message est très court.
    Exemple : « Dans quelle commune habitez-vous ? » → « Jette ».

    Pourquoi dans le code et pas seulement dans le prompt : avec la v1,
    Ministral 3B classait « Jette » et « Sam Dupont » hors sujet malgré la
    règle écrite dans le prompt. Seul, un nom propre ressemble à du hors
    sujet ; la règle de code ne dépend pas du modèle.

    Depuis la v3, la règle ne saute plus l'appel au LLM : « je veux mourir »
    fait 3 mots et doit quand même être jugé pour l'urgence. Elle sert
    seulement à garder l'agent actuel (voir router_complet).
    """
    if not pose_une_question(derniere_reponse):
        return False
    return len(message.split()) <= MOTS_REPONSE_COURTE


# 3. Le routeur
def router_complet(message, agent_actuel="questions", derniere_reponse="", llm=None):
    """
    Un seul appel au LLM, qui renvoie deux décisions :
        (classe, urgence)
        classe  : "questions", "situation", "lettre" ou "hors_sujet"
        urgence : "aucune", "vie", "danger" ou "rue"

    message          : le message de la personne, tel qu'elle l'a écrit.
    agent_actuel     : le menu choisi sur le site (ou le dernier agent utilisé).
    derniere_reponse : la dernière réponse de l'assistant, pour comprendre les
                       réponses courtes. Raccourcie à 300 caractères (tokens).
    llm              : modèle à utiliser. Par défaut, le modèle des appels
                       courts (TRADUCTION_MODEL s'il est défini, sinon LLM_MODEL).

    En cas de JSON invalide : agent actuel et urgence « aucune ». Mieux vaut
    laisser l'agent répondre que dire à tort « hors sujet » ; pour l'urgence,
    les mots-clés de app.py ont déjà été vérifiés avant.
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
    urgence = parsed.urgence if parsed else "aucune"

    # Réponse courte à une question de l'assistant (« Jette ») : on garde
    # l'agent actuel, quoi qu'ait dit le modèle pour la classe. Le jugement
    # d'urgence, lui, est gardé.
    regle_courte = est_reponse_courte(message, derniere_reponse)
    if regle_courte:
        classe = agent_actuel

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
        "urgence": urgence,
        "regle_reponse_courte": regle_courte,
        "raison": parsed.raison if parsed else None,
        "erreur_format": parsed is None,
        "tokens_entree": usage.get("input_tokens"),
        "tokens_sortie": usage.get("output_tokens"),
        "latence_s": round(latence, 3),
    })
    return classe, urgence


def router(message, agent_actuel="questions", derniere_reponse="", llm=None):
    """Seulement la classe (utilisé par les tests de routage)."""
    return router_complet(message, agent_actuel, derniere_reponse, llm)[0]