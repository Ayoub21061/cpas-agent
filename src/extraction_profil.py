"""
Extraction du profil : met à jour la mémoire commune (profil de la session)
à partir de la réponse de la personne, AVANT le routeur et les agents.

Pourquoi dans le code et pas seulement avec l'outil mettre_a_jour_profil :
    vu en test, l'agent situation demandait « Dans quelle commune
    habitez-vous ? », la personne répondait, et l'information n'était pas
    retenue. Deux causes possibles : le modèle n'appelait pas l'outil (c'est
    une décision de plus qu'il peut sauter), ou la réponse partait chez un
    autre agent, qui n'a pas cet outil. La mémoire est commune aux trois
    agents : sa mise à jour ne doit dépendre ni du modèle de l'agent ni du
    routage.

Quand : seulement si le dernier message de l'assistant posait une question
(memoire.pose_une_question). Sinon, pas d'appel : on économise un appel au
LLM sur tous les autres messages.

    réponse de la personne
        → 1 appel LLM, sortie structurée ExtraitProfil (champs vides = rien)
        → garde-fous (registre national, IBAN, longueur)
        → profil de la session
"""

import time
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from agents import contient_donnee_sensible, public_du_profil
from generate import get_llm, get_llm_traduction, load_prompt, log_call
from memoire import pose_une_question

PROMPT_EXTRACTION = Path("prompts/profil/extraction_profil.yaml")


# Mêmes champs que l'outil mettre_a_jour_profil et le formulaire d'accueil.
# None = la personne n'en a pas parlé : le profil n'est pas touché.
class ExtraitProfil(BaseModel):
    prenom: str | None = Field(default=None, description="Prénom, s'il est dit.")
    nom: str | None = Field(default=None, description="Nom de famille, s'il est dit.")
    age: str | None = Field(default=None, description="Âge ou tranche d'âge.")
    commune: str | None = Field(default=None, description="Commune bruxelloise où la personne habite.")
    situation_familiale: str | None = Field(default=None, description="Seule, en couple, avec enfants...")
    nb_enfants: str | None = Field(default=None, description="Nombre d'enfants à charge, en chiffres.")
    statut: str | None = Field(default=None, description="Étudiant, travail, chômage, pension...")
    logement: str | None = Field(default=None, description="Locataire, propriétaire, hébergée, sans logement...")
    sources_de_revenus: str | None = Field(default=None, description="Salaire, chômage, allocations, aucun...")
    numero_dossier: str | None = Field(default=None, description="Référence du dossier au CPAS.")


def doit_extraire(session):
    """Vrai si le dernier message de l'assistant posait une question."""
    return bool(session.historique) and pose_une_question(session.historique[-1].get("reponse"))


def extraire_et_enregistrer(message, session, llm=None):
    """
    Relève les informations de la réponse et les écrit dans le profil.
    Renvoie le dict des champs enregistrés (vide si rien, ou si pas de question).
    En cas d'erreur (JSON invalide, réseau), on n'enregistre rien et on continue :
    l'agent situation peut encore enregistrer avec son outil.
    """
    if not doit_extraire(session):
        return {}
    llm = llm or get_llm_traduction(get_llm())
    template, version = load_prompt(PROMPT_EXTRACTION)
    chaine = template | llm.with_structured_output(ExtraitProfil, include_raw=True)

    debut = time.perf_counter()
    try:
        sortie = chaine.invoke({
            "message": message,
            "question_assistant": str(session.historique[-1].get("reponse", ""))[-300:],
        })
    except Exception:
        return {}
    brut, extrait = sortie["raw"], sortie["parsed"]

    enregistres = {}
    if extrait:
        for champ, valeur in extrait.model_dump().items():
            valeur = (valeur or "").strip()
            # Mêmes garde-fous que l'outil mettre_a_jour_profil.
            if not valeur or len(valeur) > 100 or contient_donnee_sensible(valeur):
                continue
            session.profil[champ] = valeur
            enregistres[champ] = valeur
        if enregistres:
            session.profil["public"] = public_du_profil(session.profil)

    usage = getattr(brut, "usage_metadata", None) or {}
    # Log sans le contenu du profil : seulement les NOMS des champs trouvés.
    log_call({
        "date": datetime.now(timezone.utc).isoformat(),
        "etape": "extraction_profil",
        "modele": getattr(llm, "model", None) or getattr(llm, "model_name", None),
        "prompt_version": version,
        "champs": sorted(enregistres),
        "erreur_format": extrait is None,
        "tokens_entree": usage.get("input_tokens"),
        "tokens_sortie": usage.get("output_tokens"),
        "latence_s": round(time.perf_counter() - debut, 3),
    })
    return enregistres