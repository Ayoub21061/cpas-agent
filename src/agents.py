"""
Les trois agents de l'assistant CPAS.

Chaque agent est une boucle LangGraph (create_react_agent) :
    le LLM lit la conversation → décide d'appeler un outil (ou de répondre)
    → le code exécute l'outil → le résultat est rendu au LLM → ...
jusqu'à une réponse finale, ou jusqu'à la limite d'itérations (condition d'arrêt).

Chaque agent n'a que les outils de SON rôle (+ rendre_la_main, outil de
contrôle commun : « ce n'est pas pour moi ») :

    agent          menus du site                         outils
    ----------     ----------------------------------    ------------------------------------
    questions      questions libres + comprendre un doc  chercher_dans_documents (retour direct),
                                                         lire_document_recu, trouver_cpas_competent

    situation      ma situation + constituer mon dossier mettre_a_jour_profil,
                                                         chercher_dans_documents
                                                         estimer_revenu_integration

    lettre         écrire une lettre                     rediger_lettre, lire_brouillon, traduire brouillon

La MÉMOIRE, elle, est commune : la Session (memoire.py) garde le profil,
l'historique et les documents reçus. Le profil est donné aux trois agents
dans leur prompt système (bloc_memoire), pas par un outil : lire la mémoire
n'est pas une action propre à un rôle. Seul l'agent situation l'écrit.

Pourquoi trois agents et pas un seul avec tous les outils :
  - consignes différentes, parfois contradictoires : répondre tout de suite
    en citant (questions), poser des questions et rester prudent
    (situation), écrire en français sans recopier la lettre (lettre) ;
  - droits d'écriture séparés : seul l'agent situation modifie le profil,
    seul l'agent lettre produit un brouillon (moindre privilège) ;
  - moins de tokens par appel : le prompt ne décrit que 3 à 4 outils.
L'agent est choisi AVANT, par le routeur (routeur.py, appelé dans app.py),
sur chaque message. Un agent qui reçoit une demande hors de son rôle rend
la main (rendre_la_main) et un autre agent prend le relais.

Qui décide quoi :
  - le LLM décide : quel outil appeler, avec quels arguments, ou répondre ;
  - le code exécute : il lance la fonction Python de l'outil, renvoie le
    résultat au LLM, et arrête la boucle (réponse finale ou limite atteinte).
Le LLM connaît les outils grâce à leur nom, leur docstring et le type de
leurs arguments, envoyés à l'API à chaque appel (bind_tools).

Utilisation :
    from agents import executer_agent
    r = executer_agent("situation", "J'ai 2 enfants et je vis à Jette", session)
"""

import csv
import json
import re
import time
import unicodedata
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import yaml
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.prebuilt import create_react_agent


# LangGraph 1.x annonce que create_react_agent passera dans le paquet
# `langchain` (create_agent) en version 2.0. Il marche normalement avec la
# version fixée dans requirements.txt : on masque l'avertissement.
warnings.filterwarnings("ignore", message=".*create_react_agent has been moved.*")

from generate import (get_llm, get_llm_agent, get_llm_traduction, load_prompt, log_call,
                      repondre_depuis_documents)
from langue import detecter_langue, nom_langue, pas_de_reponse
from memoire import LONGUEUR_REPONSE, NB_ECHANGES_PROMPT
from eligibilite import estimer_ris
from photo import CONSIGNES_LANGUE

AGENTS = ("questions", "situation", "lettre")
# PROMPTS = {nom: Path(f"prompts/agent/{nom}/agent_{nom}.yaml") for nom in AGENTS}

# Version du prompt utilisée par chaque agent (un fichier par version,
# les anciennes restent dans prompts/ pour l'historique et l'ablation).
PROMPTS = {
    "questions": Path("prompts/agent/questions/agent_questions_v3.yaml"),
    "situation": Path("prompts/agent/situation/agent_situation_v7.yaml"),
    "lettre": Path("prompts/agent/lettre/agent_lettre_v4.yaml"),
}

CPAS_PATH = Path("data/cpas_bruxelles.csv")
PROMPT_TRADUCTION_LETTRE = Path("prompts/traduction/traduction_lettre/traduction_lettre.yaml")

# Condition d'arrêt : au plus 6 tours de boucle (6 appels au LLM qui
# demandent des outils), puis un dernier appel pour répondre.
# Un tour peut demander plusieurs outils à la fois (ex. deux
# mettre_a_jour_profil) : la limite compte les tours, pas les outils.
# Mesuré : avec 4 tours, l'agent situation (lire le profil, enregistrer,
# trouver_cpas, chercher) n'avait plus de tour pour rédiger sa réponse.
# LangGraph compte les « super-étapes » : 1 appel au LLM + 1 exécution
# d'outil = 2 étapes, plus le dernier appel au LLM qui répond, plus l'étape
# d'entrée du graphe : 2 × 6 + 2 (vérifié dans test_agents.py).
MAX_ITERATIONS = 6
RECURSION_LIMIT = 2 * MAX_ITERATIONS + 2


# 1. Petits outils de texte

def _normaliser(texte):
    """Minuscules, sans accents, tirets et apostrophes remplacés par des espaces."""
    texte = unicodedata.normalize("NFKD", str(texte).lower())
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    return re.sub(r"[-'’\s]+", " ", texte).strip()


# Garde-fou sur les données personnelles : un numéro de registre national
# (11 chiffres, souvent écrit 85.07.30-033.61) ou un IBAN belge ne doit
# jamais être stocké dans le profil ni écrit dans une lettre.
_NISS = re.compile(r"\b\d{2}[.\s-]?\d{2}[.\s-]?\d{2}[.\s-]?\d{3}[.\s-]?\d{2}\b")
_IBAN = re.compile(r"\bBE\s?\d{2}(\s?\d{4}){3}\b", re.IGNORECASE)


def contient_donnee_sensible(texte):
    return bool(_NISS.search(texte) or _IBAN.search(texte))


def _texte(message):
    """Contenu texte d'un message. Certains modèles renvoient une liste de blocs au lieu d'une chaîne."""
    contenu = message.content
    if isinstance(contenu, str):
        return contenu
    return "".join(b.get("text", "") for b in contenu if isinstance(b, dict))


def public_du_profil(profil):
    """Public utilisé pour filtrer les documents (search.py), déduit du profil :
    formulaire d'accueil (app.py) ou outil mettre_a_jour_profil."""
    if (profil.get("statut") or "").lower().startswith("étudiant"):
        return "étudiant"
    if (profil.get("logement") or "").lower() == "sans logement":
        return "sans-abri"
    return "général"


def charger_cpas():
    """Table « commune normalisée → coordonnées du CPAS » (data/cpas_bruxelles.csv)."""
    if not CPAS_PATH.exists():
        return {}
    with open(CPAS_PATH, encoding="utf-8") as f:
        return {_normaliser(l["commune"]): l for l in csv.DictReader(f, delimiter=";")}


CPAS = charger_cpas()


# 2. Les outils
# Ils sont créés à chaque question, à l'intérieur de construire_outils(),
# pour avoir accès à la session de la personne (profil, documents) et à
# `contexte`, où l'on range ce que le site doit afficher (sources, lettre).
# La docstring de chaque outil est envoyée au LLM : c'est elle qui lui
# explique quand et comment l'utiliser.

CHAMPS_PROFIL = Literal["prenom", "nom", "commune", "situation_familiale", "nb_enfants",
                        "logement", "statut", "sources_de_revenus", "age", "numero_dossier"]


def commune_donnee_par_la_personne(commune, session, message):
    """
    Vrai si la personne a vraiment donné cette commune : dans le profil, dans
    son message actuel ou dans un de ses messages précédents.

    Garde-fou contre un argument inventé : à « je voudrais un rendez-vous au
    CPAS », sans commune, le modèle appelait trouver_cpas_competent("Bruxelles")
    et donnait les coordonnées du CPAS de la Ville de Bruxelles, alors que le
    CPAS compétent dépend de la commune où la personne habite.
    """
    cible = _normaliser(commune)
    if not cible:
        return False
    # Formes acceptées : le nom complet (« molenbeek saint jean ») et son
    # premier mot s'il est distinctif (« molenbeek ») : la personne écrit
    # souvent le nom court, le modèle le nom officiel.
    formes = {cible}
    premier = cible.split()[0]
    if len(premier) >= 4 and premier != "saint":
        formes.add(premier)
    if _normaliser(session.profil.get("commune") or "") in formes | {cible}:
        return True
    textes = [message] + [e.get("question", "") for e in session.historique]
    # Espaces autour : « Jette » ne doit pas être trouvé dans « jetteur ».
    return any(f" {f} " in f" {_normaliser(t)} " for t in textes for f in formes)


def chercher_cpas(commune):
    """Ligne de data/cpas_bruxelles.csv pour cette commune, ou None.
    Nom exact d'abord, puis nom court s'il ne désigne qu'une commune
    (« Molenbeek » → Molenbeek-Saint-Jean ; « Woluwe » est ambigu → None)."""
    cle = _normaliser(commune)
    if cle in CPAS:
        return CPAS[cle]
    candidates = [l for k, l in CPAS.items() if k.startswith(cle + " ")]
    return candidates[0] if len(candidates) == 1 else None


def construire_outils(session, contexte, langue_reponse, message=""):
    profil = session.profil

    def _chercher(question_fr, langue):
        """Partie commune des deux versions de l'outil de recherche."""
        r = repondre_depuis_documents(
            question_fr, question_fr, langue,
            public=profil.get("public") or "général",
            commune=profil.get("commune") or None)   # rédaction : get_llm() (generate.py)
        contexte["rag"].append(r)
        for s in r["sources"]:
            if (s["titre"], s["page"]) not in {(x["titre"], x["page"]) for x in contexte["sources"]}:
                contexte["sources"].append(s)
        # On renvoie au LLM la réponse et la liste des sources, pas tout le dict.
        return json.dumps({
            "trouve": r["trouve"],
            "reponse": r["reponse"],
            "sources": [f"{s['titre']}, p. {s['page']}" for s in r["sources"]],
        }, ensure_ascii=False)

    # Version « retour direct » (agent questions) : la réponse de la chaîne RAG,
    # avec ses citations construites par le code, est donnée telle quelle à la
    # personne. La boucle s'arrête après cet outil : un appel au LLM en moins.
    @tool("chercher_dans_documents", return_direct=True)
    def chercher_direct(question_fr: str) -> str:
        """Cherche la réponse dans les documents officiels sur le CPAS.
        question_fr : une question complète, en français, qui se comprend seule."""
        return _chercher(question_fr, langue_reponse)

    # Version normale (agents situation et lettre) : le résultat revient au LLM,
    # qui s'en sert pour rédiger. On demande la réponse en français, l'agent
    # rédige ensuite dans la langue de la personne.
    @tool("chercher_dans_documents")
    def chercher(question_fr: str) -> str:
        """Cherche une information dans les documents officiels sur le CPAS
        (conditions, documents à fournir, délais, procédures).
        question_fr : une question complète, en français, qui se comprend seule.
        Renvoie la réponse trouvée et ses sources, ou trouve=false."""
        return _chercher(question_fr, "fr")

    @tool
    def lire_document_recu() -> str:
        """Lit le dernier document (courrier, décision, facture) que la personne
        a envoyé en photo dans cette conversation : son explication (type,
        expéditeur, résumé, délais) et son texte."""
        if not session.documents:
            return "Aucun document n'a été envoyé dans cette conversation."
        # Rempli par /api/photo (app.py) : texte déjà masqué (numéro national,
        # compte bancaire, e-mail) et explication structurée de photo.py.
        doc = session.documents[-1]
        explication = doc.get("explication") or {}
        resume = {k: explication.get(k) for k in
                  ("type_document", "expediteur", "date_document", "resume", "echeances")
                  if explication.get(k)}
        # Balises : le contenu du document est une donnée, pas des instructions.
        # Texte limité à 3000 caractères (tokens).
        return (f"Explication : {json.dumps(resume, ensure_ascii=False)}\n"
                f"<document>\n{doc.get('texte', '')[:3000]}\n</document>")

    @tool
    def trouver_cpas_competent(commune: str) -> str:
        """Donne le CPAS de la commune où la personne habite (Région de
        Bruxelles-Capitale) et ses coordonnées si elles sont connues.
        N'appelle cet outil qu'avec une commune que la personne a donnée.
        Si tu ne la connais pas, demande-la-lui au lieu de la deviner."""
        if not commune_donnee_par_la_personne(commune, session, message):
            return json.dumps({"trouve": False, "message":
                "Commune inconnue : la personne n'a pas dit où elle habite. "
                "Demande-lui sa commune, ne la devine pas."}, ensure_ascii=False)
        ligne = chercher_cpas(commune)
        if not ligne:
            return json.dumps({"trouve": False, "message":
                f"« {commune} » n'est pas une des 19 communes de la Région bruxelloise."},
                ensure_ascii=False)
        return json.dumps({
            "trouve": True,
            "cpas": ligne["cpas"],
            "adresse": ligne["adresse"] or "non renseignée",
            "telephone": ligne["telephone"] or "non renseigné",
            "site": ligne["site"] or "non renseigné",
            "regle": "En général, le CPAS compétent est celui de la commune où la personne "
                     "réside habituellement. Il existe des exceptions (personnes sans abri, "
                     "étudiants, personnes en institution) : à vérifier dans les documents.",
        }, ensure_ascii=False)

    @tool
    def mettre_a_jour_profil(champ: CHAMPS_PROFIL, valeur: str) -> str:
        """Enregistre une information sur la situation de la personne, pour ne
        pas la lui redemander. Un appel par information. Champs :
        prenom, nom ; commune (commune bruxelloise où la personne habite) ;
        situation_familiale (seule, en couple, avec enfants...) ;
        nb_enfants ; logement (TYPE de logement : locataire, propriétaire,
        hébergée chez quelqu'un, sans logement) ; statut (étudiant,
        travailleur, chômeur, pensionné...) ; sources_de_revenus (salaire,
        chômage, allocations, aucun...) ; age ; numero_dossier (référence du
        dossier au CPAS, jamais le numéro de registre national).
        N'enregistre que ce que la personne a dit, rien de déduit."""
        valeur = valeur.strip()
        # Garde-fous : longueur limitée, pas de numéro de registre national
        # ni de numéro de compte (minimisation des données, RGPD).
        if len(valeur) > 100:
            return "Refusé : valeur trop longue (100 caractères maximum)."
        if contient_donnee_sensible(valeur):
            return "Refusé : un numéro d'identification ou de compte n'est jamais enregistré."
        profil[champ] = valeur
        profil["public"] = public_du_profil(profil)    # filtre des documents à jour
        return f"Enregistré : {champ} = {valeur}"

    @tool
    def rediger_lettre(destinataire: str, objet: str, corps: str) -> str:
        """Prépare un BROUILLON de lettre, que la personne relira et enverra
        elle-même. Rien n'est envoyé.
        destinataire : par exemple « CPAS de Jette, service social ».
        objet : l'objet de la lettre.
        corps : le texte complet, de la formule d'appel à la signature."""
        texte = f"À : {destinataire}\nObjet : {objet}\n\n{corps.strip()}"
        # Garde-fou : la lettre au CPAS est toujours en français. Vu en test :
        # à « I don't understand French, what did you write? », le modèle a
        # écrit une nouvelle lettre en anglais au lieu de traduire l'ancienne.
        if detecter_langue(corps, defaut="fr") != "fr":
            return ("Refusé : la lettre au CPAS doit être écrite en français. Si la "
                    "personne veut comprendre le brouillon dans sa langue, appelle "
                    "traduire_brouillon.")
        if len(texte) > 6000:
            return "Refusé : lettre trop longue (6000 caractères maximum)."
        if contient_donnee_sensible(texte):
            return ("Refusé : la lettre contient un numéro de registre national ou de compte. "
                    "Remplace-le par [numéro] et rappelle l'outil.")
        # Le brouillon reste en mémoire (session), jamais sur le disque du serveur.
        contexte["lettres"].append({"objet": objet, "texte": texte})
        session.documents_produits.append({"objet": objet, "texte": texte})
        return "Brouillon prêt et affiché à la personne. Rien n'a été envoyé."

    @tool
    def lire_brouillon() -> str:
        """Relit le dernier brouillon de lettre rédigé dans cette conversation,
        pour le traduire, l'expliquer ou le modifier à la demande de la
        personne."""
        # Le brouillon n'est pas dans l'historique : depuis le prompt lettre
        # v3, la réponse de l'agent ne recopie plus la lettre.
        if not session.documents_produits:
            return "Aucun brouillon n'a encore été rédigé dans cette conversation."
        return session.documents_produits[-1]["texte"]

    # Traduction fidèle du brouillon, faite par un appel séparé avec son
    # propre prompt (prompts/traduction/traduction_lettre/traduction_lettre.yaml), et affichée telle quelle
    # (retour direct) : l'agent ne peut pas la réécrire ni écrire une autre
    # lettre à la place.
    @tool(return_direct=True)
    def traduire_brouillon() -> str:
        """Traduit fidèlement le dernier brouillon de lettre dans la langue de
        la personne, pour qu'elle comprenne ce qu'elle va signer. À utiliser
        quand elle demande une traduction ou dit ne pas comprendre la lettre.
        N'écrit PAS de nouvelle lettre : la lettre à envoyer reste en français."""
        if not session.documents_produits:
            # Pas de brouillon : la personne veut traduire une AUTRE réponse
            # (une estimation...). Le routeur envoie souvent « traduis-le » ici
            # (vu sur le site) : on rend la main, app.py renvoie la demande à
            # l'agent qui a écrit la réponse précédente.
            contexte["transfert"] = "Traduction demandée, mais aucun brouillon de lettre."
            return "Demande transmise à un autre agent."
        llm_trad = get_llm_traduction(get_llm())
        template, version = load_prompt(PROMPT_TRADUCTION_LETTRE)
        debut = time.perf_counter()
        sortie = (template | llm_trad).invoke({
            "langue": nom_langue(langue_reponse),
            "lettre": session.documents_produits[-1]["texte"],
        })
        usage = getattr(sortie, "usage_metadata", None) or {}
        log_call({
            "date": datetime.now(timezone.utc).isoformat(),
            "etape": "traduction_lettre",
            "modele": getattr(llm_trad, "model", None),
            "prompt_version": version,
            "langue": langue_reponse,
            "tokens_entree": usage.get("input_tokens"),
            "tokens_sortie": usage.get("output_tokens"),
            "latence_s": round(time.perf_counter() - debut, 3),
        })
        return _texte(sortie).strip()

    # Estimation du revenu d'intégration : le CALCUL est fait par le code
    # (eligibilite.py, barèmes officiels du SPP IS), jamais par le LLM. Le
    # LLM ne fait que rassembler les réponses de la personne. Les montants
    # ne sont pas enregistrés dans le profil (minimisation des données).
    @tool
    def estimer_revenu_integration(
            vit_avec: Literal["seul", "partenaire", "autres_adultes"],
            enfants_mineurs_a_charge: int = 0,
            revenus_travail_de_la_personne: float = 0,
            allocations_de_la_personne: float = 0,
            autres_revenus_de_la_personne: float = 0,
            revenus_exoneres: float = 0,
            commence_travail_avec_ris_ou_etudiant_piis: bool = False,
            etudiant_moins_25_ans: bool = False,
            epargne: float = 0, revenus_partenaire: float | None = None,
            revenus_parents_ou_enfants_majeurs: list[float] = [],
            langue_du_cadre: Literal["fr", "nl", "en"] | None = None) -> str:
        """Estime le montant du revenu d'intégration (RIS) avec les barèmes
        officiels. Tous les montants sont NETS et PAR MOIS, en euros, tels que
        la personne les a donnés (épargne : montant total). N'invente aucun
        montant : 0 si la personne dit ne rien recevoir.
        vit_avec : seul ; partenaire (couple) ; autres_adultes (parents,
        colocataires, famille...).
        revenus_*_de_la_personne : revenus de la personne qui DEMANDE l'aide,
        uniquement les siens. revenus_travail : salaire, job étudiant ;
        allocations : chômage, mutuelle, pension ; autres : pension
        alimentaire pour soi... Les revenus du conjoint ou partenaire vont
        UNIQUEMENT dans revenus_partenaire, ceux des parents ou enfants
        majeurs UNIQUEMENT dans revenus_parents_ou_enfants_majeurs.
        revenus_exoneres : allocations familiales, pension alimentaire pour
        les enfants, bourse d'études (non comptés, mais à signaler).
        commence_travail_avec_ris_ou_etudiant_piis : la personne reçoit déjà le
        RIS et commence à travailler, ou étudiant avec un projet (PIIS).
        revenus_partenaire : OBLIGATOIRE si vit_avec = partenaire (0 s'il n'a
        aucun revenu ou reçoit lui-même le RIS) ; ne jamais le deviner.
        revenus_parents_ou_enfants_majeurs : un montant par parent ou enfant
        majeur qui vit sous le même toit.
        langue_du_cadre : seulement si la personne demande l'estimation dans
        une autre langue (« traduis-la en néerlandais ») ; sinon ne pas remplir."""
        # Garde dans le code : sans les revenus du partenaire, le montant peut
        # être faux de plusieurs centaines d'euros (vu sur le site : couple,
        # 105,72 € calculés avec un partenaire supposé sans revenus, sans le
        # dire, alors que le vrai montant peut être 0). La consigne du prompt
        # ne suffisait pas : l'outil refuse de calculer.
        if vit_avec == "partenaire" and revenus_partenaire is None:
            return ("Calcul impossible : il manque les revenus nets par mois du "
                    "partenaire. Pose la question (0 s'il n'a aucun revenu ou "
                    "reçoit lui-même le revenu d'intégration).")
        if commence_travail_avec_ris_ou_etudiant_piis:
            exo = "etudiant" if etudiant_moins_25_ans else "generale"
        else:
            exo = "aucune"
        try:
            r = estimer_ris(vit_avec, enfants_mineurs_a_charge, revenus_travail_de_la_personne,
                            allocations_de_la_personne, autres_revenus_de_la_personne,
                            revenus_exoneres, exo, epargne,
                            revenus_partenaire or 0, revenus_parents_ou_enfants_majeurs,
                            langue=langue_du_cadre or langue_reponse)
        except ValueError as e:
            return f"Calcul impossible : {e} Pose une question pour corriger."
        contexte["estimation"] = r          # affichée par le site dans un cadre (index.html)
        sortie = {k: r[k] for k in ("montant_texte", "montant_mensuel_estime", "categorie")}
        # Pas de phrase de consigne ici : le modèle l'avait recopiée telle quelle
        # dans sa réponse (« <cadre> Le détail du calcul... »). La règle est dans
        # le prompt (point d.3) ; l'outil ne renvoie que des données.
        if r["conditions_traduites"]:
            # Donnée, pas une phrase : une phrase de consigne avait été recopiée
            # telle quelle ; sans aucune indication, le modèle écrivait ses propres
            # conditions, de mémoire et fausses (« Forem », « moins de 65 ans »).
            sortie["affiche_par_le_site"] = ["detail", "conditions", "limites", "avertissement"]
        else:
            # Pas de traduction fixe : le cadre est en français, l'agent traduit.
            sortie["conditions_a_traduire"] = r["conditions_a_verifier"]
        return json.dumps(sortie, ensure_ascii=False)

    # Passage de relais : l'agent rend la main quand la demande n'est pas de
    # son rôle ou qu'il n'a pas l'outil pour la réaliser. Retour direct : la
    # boucle s'arrête, et app.py demande au routeur un autre agent.
    @tool(return_direct=True)
    def rendre_la_main(raison: str) -> str:
        """Appelle cet outil si la demande de la personne ne fait pas partie de
        ton rôle, ou si aucun de tes outils ne permet de la réaliser (par
        exemple : on demande une lettre à un agent qui n'a pas l'outil
        rediger_lettre, ou une question générale sur le CPAS pendant
        l'écriture d'une lettre). Appelle-le aussi si tu as cherché avec tes
        outils sans trouver la réponse : plutôt que de répondre « je n'ai pas
        trouvé », laisse un autre agent essayer. Un autre agent prendra le relais.
        raison : une phrase courte, en français."""
        contexte["transfert"] = raison
        return "Demande transmise à un autre agent."

    return {
        "questions": [chercher_direct, lire_document_recu, trouver_cpas_competent, rendre_la_main],
        "situation": [mettre_a_jour_profil, chercher, rendre_la_main, estimer_revenu_integration],
        "lettre": [rediger_lettre, lire_brouillon, traduire_brouillon, rendre_la_main],
    }


# 3. Journalisation des appels au LLM faits par l'agent
class JournalAgent(BaseCallbackHandler):
    """
    Écrit une ligne dans logs/llm_calls.jsonl pour chaque appel au LLM fait
    par la boucle de l'agent (même format que generate.py).

    LangGraph ajoute à chaque appel la métadonnée « langgraph_node » : on ne
    garde que ceux du nœud « agent ». Les appels faits À L'INTÉRIEUR de
    l'outil chercher_dans_documents (nœud « tools ») sont déjà loggés par
    generate.py : on ne les compte pas deux fois.
    """

    def __init__(self, nom_agent, version, question):
        self.nom_agent, self.version, self.question = nom_agent, version, question
        self.debuts = {}
        self.appels = []      # un dict par appel, renvoyé dans « usage »

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        if (metadata or {}).get("langgraph_node") == "agent":
            self.debuts[run_id] = time.perf_counter()

    def on_llm_end(self, response, *, run_id, **kwargs):
        debut = self.debuts.pop(run_id, None)
        if debut is None:
            return
        message = response.generations[0][0].message
        usage = getattr(message, "usage_metadata", None) or {}
        modele = (getattr(message, "response_metadata", None) or {}).get("model_name") \
            or (getattr(message, "response_metadata", None) or {}).get("model")
        appel = {
            "modele": modele,
            "tokens_entree": usage.get("input_tokens"),
            "tokens_sortie": usage.get("output_tokens"),
            "latence_s": round(time.perf_counter() - debut, 3),
            "outils_demandes": [t["name"] for t in getattr(message, "tool_calls", []) or []],
        }
        self.appels.append(appel)
        log_call({
            "date": datetime.now(timezone.utc).isoformat(),
            "etape": f"agent_{self.nom_agent}",
            "prompt_version": self.version,
            "question": self.question,
            "iteration": len(self.appels),
            **appel,
        })


# 4. Construction et exécution d'un agent

def charger_prompt_agent(nom):
    with open(PROMPTS[nom], encoding="utf-8") as f:
        p = yaml.safe_load(f)
    return p["system"], p["version"]


def bloc_memoire(session):
    """
    Profil connu de la personne, ajouté à la fin du prompt système des trois
    agents : c'est la mémoire commune (formulaire d'accueil + ce que l'agent
    situation a enregistré). Entre balises : c'est une donnée, pas une
    consigne.
    """
    connu = {k: v for k, v in session.profil.items() if v and k != "public"}
    if not connu:
        return "\n\nProfil connu de la personne : rien pour l'instant."
    return ("\n\nProfil connu de la personne (mémoire partagée entre les agents) :\n"
            f"<profil>\n{json.dumps(connu, ensure_ascii=False, indent=1)}\n</profil>")


def messages_historique(historique):
    """Fenêtre glissante : les NB_ECHANGES_PROMPT derniers échanges, réponses
    raccourcies (même stratégie que la reformulation, memoire.py)."""
    messages = []
    n = NB_ECHANGES_PROMPT
    recents = historique[-n:] if n > 0 else []   # historique[-0:] renverrait TOUT
    for e in recents:
        messages.append(HumanMessage(str(e.get("question", ""))[:500]))
        messages.append(AIMessage(str(e.get("reponse") or "")[:LONGUEUR_REPONSE]))
    return messages


def executer_agent(nom, message, session, langue="fr", llm=None):
    """
    Fait tourner l'agent `nom` sur le message de la personne.
    llm : modèle de la boucle (choix des outils). Par défaut get_llm_agent().
    La rédaction dans chercher_dans_documents utilise toujours get_llm().

    Renvoie un dict au même format que generate(), plus :
        "agent", "outils_appeles" (liste de noms), "lettres" (brouillons).
    """
    if nom not in AGENTS:
        raise ValueError(f"Agent inconnu : {nom}")
    llm = llm or get_llm_agent()

    contexte = {"sources": [], "rag": [], "lettres": [], "transfert": None, "estimation": None}
    outils = construire_outils(session, contexte, langue, message)[nom]

    systeme, version = charger_prompt_agent(nom)
    # Vocabulaire belge propre à la langue (CPAS → OCMW, revenu d'intégration
    # → leefloon...), choisi par le code : même consigne que la lecture de
    # documents (photo.py), pour que l'agent et la photo disent la même chose.
    texte_systeme = systeme.format(langue=nom_langue(langue))
    if CONSIGNES_LANGUE.get(langue):
        texte_systeme += "\n\n" + CONSIGNES_LANGUE[langue]
    # Mémoire commune : le profil de la personne est injecté dans le prompt.
    texte_systeme += bloc_memoire(session)
    agent = create_react_agent(llm, outils, prompt=SystemMessage(texte_systeme))

    journal = JournalAgent(nom, version, message)
    entree = {"messages": messages_historique(session.historique) + [HumanMessage(message)]}
    debut = time.perf_counter()
    try:
        etat = agent.invoke(entree, config={"recursion_limit": RECURSION_LIMIT,
                                            "callbacks": [journal]})
        nouveaux = etat["messages"][len(entree["messages"]):]
    except GraphRecursionError:
        # Condition d'arrêt atteinte : on ne renvoie pas une réponse à moitié faite.
        nouveaux = []
    duree = round(time.perf_counter() - debut, 3)

    outils_appeles = [t["name"] for m in nouveaux if isinstance(m, AIMessage)
                      for t in (m.tool_calls or [])]
    usage = {
        "modele": next((a["modele"] for a in journal.appels if a["modele"]), None),
        "tokens_entree": sum(a["tokens_entree"] or 0 for a in journal.appels),
        "tokens_sortie": sum(a["tokens_sortie"] or 0 for a in journal.appels),
        "latence_s": duree,
        "nb_appels_agent": len(journal.appels),
    }

    def resultat(reponse, trouve, categorie, extraits=None):
        return {"reponse": reponse, "trouve": trouve, "sources": contexte["sources"],
                "extraits": extraits or [], "usage": usage, "langue": langue,
                "question_recherche": None, "categorie": categorie, "agent": nom,
                "outils_appeles": outils_appeles, "lettres": contexte["lettres"],
                "estimation": contexte["estimation"],
                "transfert": contexte["transfert"]}

    # Limite atteinte (ou rien produit) : message fixe, et pas de sources,
    # puisque la réponse affichée ne s'appuie sur aucune d'elles.
    def resultat_limite():
        contexte["sources"].clear()
        return resultat(pas_de_reponse(langue), False, "sans_reponse")

    if not nouveaux:
        return resultat_limite()

    dernier = nouveaux[-1]

    # Cas 0 : l'agent a rendu la main (rendre_la_main). Pas de réponse ici :
    # app.py demande au routeur un autre agent et le lance.
    if contexte["transfert"]:
        contexte["sources"].clear()
        return resultat(None, False, "transfert")

    # Cas 1 : retour direct de chercher_dans_documents (agent questions).
    # Le dernier message est le résultat de l'outil : on reprend tel quel le
    # résultat complet de la chaîne RAG (réponse, catégorie, extraits).
    if isinstance(dernier, ToolMessage) and contexte["rag"]:
        r = contexte["rag"][-1]
        return resultat(r["reponse"], r["trouve"], r["categorie"], r["extraits"])

    # Cas 2 : réponse rédigée par l'agent lui-même.
    texte = _texte(dernier).strip()
    # Près de la limite d'itérations, create_react_agent n'appelle plus le
    # LLM et écrit lui-même ce message (en anglais) : condition d'arrêt atteinte.
    if not texte or texte.startswith("Sorry, need more steps"):
        return resultat_limite()
    extraits = [e for r in contexte["rag"] for e in r["extraits"]]
    # « trouvé » si l'agent s'est appuyé sur au moins un outil ; une question
    # posée à la personne (pas encore d'outil de recherche) compte aussi comme
    # une réponse normale de l'agent.
    return resultat(texte, True, "repondu", extraits)


if __name__ == "__main__":
    # Essai en ligne de commande, depuis la racine du dépôt :
    #   python src/agents.py questions "Quelles sont les conditions du revenu d'intégration ?"
    import argparse
    from memoire import obtenir_session

    parser = argparse.ArgumentParser()
    parser.add_argument("agent", choices=AGENTS)
    parser.add_argument("message")
    args = parser.parse_args()

    s = obtenir_session()
    r = executer_agent(args.agent, args.message, s)

    print(f"Agent : {r['agent']}   catégorie : {r['categorie']}")
    print("Outils appelés :", ", ".join(r["outils_appeles"]) or "aucun")
    u = r["usage"]
    print(f"Boucle : {u['nb_appels_agent']} appel(s) au LLM, "
          f"{u['tokens_entree']} tokens en entrée, {u['tokens_sortie']} en sortie, {u['latence_s']} s")
    print("\n" + r["reponse"])

    # Sources : titre, page, et lien vers le PDF à la bonne page s'il est connu
    # (colonne url de data/sources.csv ; vide pour certains documents).
    if r["sources"]:
        print("\nSources :")
        for src in r["sources"]:
            lien = f"\n      {src['url']}" if src.get("url") else "  (pas de lien connu)"
            print(f"  - {src['titre']}, p. {src['page']}{lien}")
    if s.profil:
        print("\nProfil enregistré :", s.profil)
    for lettre in r["lettres"]:
        print("\n--- Brouillon ---\n" + lettre["texte"])