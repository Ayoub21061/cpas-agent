"""
Site web de démonstration de l'agent CPAS.

Lancement, depuis la racine du dépôt :
    uvicorn app:app --app-dir src --reload
puis ouvrir http://127.0.0.1:8000

Le site a six routes :
  - /api/ask     : traite un message (voir le trajet ci-dessous)
  - /api/profil  : enregistre le formulaire d'accueil dans la session
  - /api/session : ce que la session sait de la personne (bouton « Mon profil »)
  - /api/photo   : lit la photo d'un document reçu (OCR, masquage, explication)
  - /api/oublier : efface la conversation (bouton « Nouvelle conversation »)
  - /api/info    : informations sur le projet (corpus, résultats du benchmark)
La page web elle-même est dans web/index.html.

Trajet d'un message dans /api/ask :
    1. session retrouvée ou créée, langue détectée          (memoire.py, langue.py)
    2. urgence ? mots-clés, sans LLM → contacts humains      (ce fichier)
    2b. réponse à une question de l'assistant ?
       → infos de situation relevées dans le profil          (extraction_profil.py)
    3. routeur : quel agent ou hors sujet, et urgence ?      (routeur.py)
       1 appel LLM ; urgence → contacts humains
    4. l'agent choisi tourne avec ses outils                 (agents.py)
    5. l'échange est ajouté à l'historique de la session

Trajet d'une photo dans /api/photo (photo.py) :
    vérification du fichier → OCR → masquage des données sensibles
    → détection d'injection + explication structurée
    → texte masqué gardé dans la session : l'agent questions peut ensuite
      le relire avec son outil lire_document_recu (« que dois-je faire ? »)
"""

import base64
import binascii
import csv
import json
import os
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import yaml
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from typing import Literal

from pydantic import BaseModel, Field

import photo
from agents import contient_donnee_sensible, executer_agent, public_du_profil
from generate import log_call
from langue import detecter_langue, hors_sujet, pas_de_reponse
from memoire import obtenir_session, oublier_session
from extraction_profil import extraire_et_enregistrer
from routeur import router_complet

import uuid
from generate import REQUETE

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(title="Assistant CPAS")


# 1. Garde-fou : détection des situations d'urgence
# Contrôle par mots-clés, fait AVANT tout appel au LLM : en cas d'urgence,
# la personne doit recevoir immédiatement des contacts humains, pas un
# résumé de documents. Liste volontairement simple, à compléter.
# 1. Garde-fou : détection des situations d'urgence
# Contrôle par mots-clés, fait AVANT tout appel au LLM : en cas d'urgence,
# la personne doit recevoir immédiatement des contacts humains, pas un
# résumé de documents. Mêmes langues que langue.py. Liste volontairement
# simple, à compléter et à faire relire par des locuteurs de chaque langue.
URGENCES = {
    "vie": [
        "suicide", "me suicider", "en finir", "mettre fin a mes jours", "plus envie de vivre", "me tuer",
        "envie de mourir", "veux mourir", "je vais mourir", "plus la force de vivre",
        "ik wil dood", "want to die", "quiero morir", "quero morrer",
        "zelfmoord", "mezelf van kant maken", "wil niet meer leven", "er een einde aan maken",
        "kill myself", "end my life", "don't want to live", "dont want to live",
        "suicidio", "suicidarme", "quitarme la vida", "no quiero vivir",
        "me matar", "tirar a minha vida", "não quero viver",
        "انتحار", "أنتحر", "أقتل نفسي", "لا أريد أن أعيش",
        "intihar", "kendimi öldür", "yaşamak istemiyorum",
        "sinucid", "să mă omor", "nu mai vreau să trăiesc",
        "samobój", "zabić się", "nie chcę żyć",
    ],
    "danger": [
        "violence", "il me frappe", "elle me frappe", "on me frappe", "je suis en danger", "menace de mort",
        "geweld", "hij slaat me", "zij slaat me", "ik ben in gevaar",
        "he hits me", "she hits me", "beats me", "i am in danger", "i'm in danger",
        "violencia", "me pega", "estoy en peligro",
        "violência", "me bate", "estou em perigo",
        "عنف", "يضربني", "تضربني", "في خطر",
        "şiddet", "beni dövüyor", "tehlikedeyim",
        "violență", "mă bate", "sunt în pericol",
        "przemoc", "bije mnie", "jestem w niebezpieczeństwie",
    ],
    "rue": [
        "dors dehors", "dormir dehors", "dans la rue ce soir", "nulle part ou dormir", "pas ou dormir",
        "expulse aujourd'hui",
        "slaap op straat", "op straat slapen", "geen slaapplaats", "nergens om te slapen",
        "sleep on the street", "sleeping on the street", "sleeping outside", "nowhere to sleep",
        "duermo en la calle", "dormir en la calle", "no tengo donde dormir",
        "durmo na rua", "dormir na rua", "não tenho onde dormir",
        "أنام في الشارع", "ليس لدي مكان للنوم",
        "sokakta yatıyorum", "sokakta uyuyorum", "kalacak yerim yok", "yatacak yerim yok",
        "dorm pe stradă", "nu am unde să dorm",
        "śpię na ulicy", "nie mam gdzie spać",
    ],
}


def _normaliser(texte):
    texte = texte.lower().replace("’", "'")
    texte = unicodedata.normalize("NFKD", texte)
    return "".join(c for c in texte if not unicodedata.combining(c))

# Les mots-clés sont normalisés une fois, comme le seront les questions.
_URGENCES = {t: [_normaliser(m) for m in mots] for t, mots in URGENCES.items()}


def detecter_urgence(question):
    q = _normaliser(question)
    for type_urgence, mots in _URGENCES.items():
        if any(m in q for m in mots):
            return type_urgence
    return None


# 2. API
class Demande(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    # Ne sont plus envoyés par le site (le profil vient du formulaire
    # d'accueil, /api/profil) ; gardés pour les scripts de test.
    public: str | None = None
    commune: str | None = None
    session_id: str | None = Field(default=None, max_length=64)
    # Menu choisi sur le site. C'est « l'agent actuel » donné au routeur :
    # il le garde en cas de doute, mais peut en choisir un autre.
    agent: Literal["questions", "situation", "lettre"] = "questions"

def fin_requete(type_requete, langue, suivi=False):
    """Une ligne de log par requête : son type, pour regrouper ensuite ses
    appels au LLM (impact.py). Aucune question ni réponse n'y est écrite."""
    log_call({"date": datetime.now(timezone.utc).isoformat(), "etape": "requete",
              "type": type_requete, "langue": langue, "suivi": suivi})

def traiter(classe, question, session, langue):
    """
    Lance l'agent de la classe, ou renvoie le message fixe si hors sujet.

    Réessai : si l'agent plante (JSON invalide, erreur inattendue d'un outil),
    on le relance une fois. Les erreurs réseau et les limites de débit (429)
    sont déjà réessayées 5 fois par ChatMistralAI (max_retries=5).
    """
    if classe == "hors_sujet":
        # Message fixe, traduit à l'avance (langue.py) : aucun agent lancé.
        return {"reponse": hors_sujet(langue), "trouve": False, "sources": [], "extraits": [],
                "usage": None, "langue": langue, "categorie": "hors_sujet",
                "agent": None, "outils_appeles": [], "lettres": []}
    session.agent = classe
    try:
        return executer_agent(classe, question, session, langue=langue)
    except Exception as e:
        log_call({"date": datetime.now(timezone.utc).isoformat(), "etape": "reessai_agent",
                  "agent": classe, "erreur": f"{type(e).__name__} : {e}"[:300]})
        return executer_agent(classe, question, session, langue=langue)


@app.post("/api/ask")
def ask(demande: Demande):
    question = demande.question.strip()
    REQUETE.set(uuid.uuid4().hex[:12])

    # Mémoire : session existante, ou nouvelle (identifiant inconnu ou expiré).
    session = obtenir_session(demande.session_id)
    # On complète le profil sans l'écraser : l'agent situation y a peut-être
    # déjà enregistré d'autres informations (situation familiale, logement...).
    if demande.public:
        session.profil["public"] = demande.public
    if demande.commune:
        session.profil["commune"] = demande.commune

    # Langue : celle de la conversation sert seulement si la détection hésite.
    langue = detecter_langue(question, defaut=session.langue or "fr")
    session.langue = langue

    urgence = detecter_urgence(question)
    if urgence:
        # Pas d'appel au modèle ; on ne garde pas ce message dans l'historique
        # (contenu sensible, et inutile pour reformuler la question suivante).
        fin_requete("urgence", langue)
        return {"urgence": urgence, "reponse": None, "trouve": False,
                "sources": [], "extraits": [], "usage": None,
                "langue": langue, "session_id": session.id}

    try:
        # Mémoire commune : si l'assistant venait de poser une question, on
        # relève dans la réponse les informations sur la situation (commune,
        # enfants, statut...) et on les écrit dans le profil, avant le
        # routeur. Ainsi elles sont retenues quel que soit l'agent choisi, et
        # l'agent les voit déjà dans son prompt (extraction_profil.py).
        extraire_et_enregistrer(question, session)

        # Routeur : 1 appel au LLM sur CHAQUE message, qui renvoie la classe
        # (quel agent, ou hors sujet) ET l'urgence. Il reçoit le menu actuel
        # et la dernière réponse de l'assistant : si le message répond à une
        # question de l'agent (« Sam Dupont », « Jette »), il garde l'agent.
        derniere = session.historique[-1]["reponse"] if session.historique else ""
        classe, urgence_llm = router_complet(question, agent_actuel=demande.agent,
                                             derniere_reponse=derniere)

        # Urgence jugée par le LLM (formulations que les mots-clés ratent,
        # « je veux mourir ») : même réponse que pour les mots-clés.
        if urgence_llm != "aucune":
            return {"urgence": urgence_llm, "reponse": None, "trouve": False,
                    "sources": [], "extraits": [], "usage": None,
                    "langue": langue, "session_id": session.id}

        classe_routeur = classe          # gardée pour un éventuel relais

        # Juste après un brouillon de lettre, « hors sujet » est souvent une
        # question sur cette lettre formulée indirectement (vu en test :
        # « I don't speak French, explain me the mail, I can't sign something
        # I don't understand »). On laisse l'agent lettre juger : il traduit
        # le brouillon, ou rend la main et le message hors sujet s'affiche.
        if classe == "hors_sujet" and session.agent == "lettre" and session.documents_produits:
            classe = "lettre"

        agent_precedent = session.agent   # agent de la réponse précédente
        r = traiter(classe, question, session, langue)

        # Passage de relais : l'agent a rendu la main. On prend la classe que
        # le routeur avait donnée (pas de nouvel appel) si elle désigne un
        # autre agent ou le hors sujet ; sinon, l'agent questions, qui sait
        # chercher dans les documents. Un seul relais par message.
        if r.get("categorie") == "transfert":
            premier = classe
            suivant = classe_routeur
            if suivant == premier:
                # Le routeur avait jugé le message dans le sujet : on ne finit
                # jamais sur « hors sujet » (bug : « Ai-je droit au RIS ? »
                # recevait le message hors sujet après le relais de l'agent
                # questions). D'abord l'agent de la réponse précédente (la
                # personne parle souvent d'elle : « traduis-le ») ; sinon,
                # depuis questions : situation (estimation, aides).
                if agent_precedent and agent_precedent != premier:
                    suivant = agent_precedent
                else:
                    suivant = "situation" if premier == "questions" else "questions"
            r = traiter(suivant, question, session, langue)
            r["transfert_depuis"] = premier
            if r.get("categorie") == "transfert":      # 2e refus : on s'arrête
                r = {**r, "reponse": pas_de_reponse(langue), "categorie": "sans_reponse"}
    except Exception as e:  # clé API absente, index manquant, réseau...
        return JSONResponse(status_code=503, content={
            "erreur": "L'agent ne répond pas pour le moment.",
            "detail": f"{type(e).__name__} : {e}",
            "session_id": session.id,
        })

    session.ajouter_echange(question, r["reponse"])
    suivi = len(session.historique) > 1      # l'échange actuel vient d'être ajouté
    fin_requete(r.get("agent") or r.get("categorie") or "?", langue, suivi)
    return {"urgence": None, **r, "session_id": session.id}


# 3. Photo d'un document reçu (courrier du CPAS, facture...)
class Photo(BaseModel):
    # Le fichier arrive encodé en base64 dans du JSON : pas besoin d'une
    # bibliothèque en plus pour l'envoi de fichiers. 7 000 000 caractères
    # base64 ≈ 5 Mo, la taille maximale vérifiée ensuite par photo.verifier().
    type_mime: str = Field(max_length=40)
    contenu_b64: str = Field(max_length=7_000_000)
    session_id: str | None = Field(default=None, max_length=64)
    # Message écrit avec la photo (facultatif). Il sert ici à choisir la
    # langue de l'explication ; il est ensuite envoyé à /api/ask par le site.
    question: str | None = Field(default=None, max_length=500)


@app.post("/api/photo")
def lire_photo(demande: Photo):
    REQUETE.set(uuid.uuid4().hex[:12])
    session = obtenir_session(demande.session_id)
    # Langue de l'explication : celle du message écrit avec la photo s'il y
    # en a un (« explain this letter » → en anglais), sinon celle de la
    # conversation. Avant, la photo partait avant le message : l'explication
    # était en français, puis la réponse de l'agent en anglais.
    question = (demande.question or "").strip()
    if len(question) >= 3:
        langue = detecter_langue(question, defaut=session.langue or "fr")
        session.langue = langue
    else:
        langue = session.langue or "fr"

    # 1. Décodage, puis vérification du type réel et de la taille (photo.py)
    try:
        contenu = base64.b64decode(demande.contenu_b64, validate=True)
    except (binascii.Error, ValueError):
        return JSONResponse(status_code=400, content={
            "erreur": "Fichier illisible.", "session_id": session.id})

    try:
        # 2. OCR (mistral-ocr) : vérifie aussi le fichier, lève ValueError sinon
        lu = photo.lire(contenu, demande.type_mime)
        # Log de l'OCR : il consomme aussi de l'énergie. Jamais le texte lu.
        log_call({"date": datetime.now(timezone.utc).isoformat(), "etape": "ocr",
                  "modele": lu["modele"], "nb_pages": lu["nb_pages"],
                  "nb_caracteres": len(lu["texte"]),
                  "latence_s": lu["latence_s"]})

        # 3. Masquage AVANT tout appel au LLM et avant la session
        texte, masques = photo.masquer(lu["texte"])

        # 4. Détection d'injection (code + modèle) et explication structurée
        analyse = photo.analyser(texte, langue=langue)
    except ValueError as e:                 # format ou taille refusés
        return JSONResponse(status_code=400, content={"erreur": str(e), "session_id": session.id})
    except Exception as e:                  # clé API absente, réseau...
        return JSONResponse(status_code=503, content={
            "erreur": "La lecture du document ne marche pas pour le moment.",
            "detail": f"{type(e).__name__} : {e}", "session_id": session.id})

    base = {"session_id": session.id, "langue": langue, "masques": masques,
            "nb_pages": lu["nb_pages"], "usage": analyse["usage"]}

    # Document suspect (phrases adressées à une IA) : on n'affiche pas son
    # contenu comme un fait, et on ne le met PAS dans la session, pour qu'il
    # ne puisse pas influencer les agents ensuite.
    if analyse["suspect"]:
        fin_requete("photo", langue)
        return {**base, "suspect": True, "explication": None,
                "raison": analyse["raison_modele"] or "Phrases adressées à un assistant détectées.",
                "motifs": analyse["motifs_code"]}

    explication = analyse["explication"].model_dump() if analyse["explication"] else None

    # Le texte masqué et son explication vont dans la session : les agents
    # peuvent s'en servir pour les questions suivantes.
    session.documents.append({"texte": texte, "explication": explication})
    session.agent = "questions"
    # L'échange entre dans l'historique : « et je dois faire quoi ? » sera
    # compris par le routeur et par la reformulation.
    session.ajouter_echange("[Photo d'un document reçu]",
                            explication["resume"] if explication else "Document lu.")
    fin_requete("photo", langue)
    return {**base, "suspect": False, "explication": explication}


# 2b. Formulaire d'accueil et profil de la session
class ProfilFormulaire(BaseModel):
    # Mêmes champs que l'outil mettre_a_jour_profil (agents.py) : ce que la
    # personne donne ici, l'agent situation ne le redemande pas.
    session_id: str | None = Field(default=None, max_length=64)
    prenom: str | None = Field(default=None, max_length=100)
    age: str | None = Field(default=None, max_length=100)
    commune: str | None = Field(default=None, max_length=100)
    situation_familiale: str | None = Field(default=None, max_length=100)
    nb_enfants: str | None = Field(default=None, max_length=100)
    statut: str | None = Field(default=None, max_length=100)
    logement: str | None = Field(default=None, max_length=100)
    sources_de_revenus: str | None = Field(default=None, max_length=100)
    # Référence du dossier au CPAS (reprise dans les lettres). Pas le numéro
    # de registre national : refusé par contient_donnee_sensible.
    numero_dossier: str | None = Field(default=None, max_length=40)


CHAMPS_FORMULAIRE = ("prenom", "age", "commune", "situation_familiale", "nb_enfants",
                     "statut", "logement", "sources_de_revenus", "numero_dossier")


@app.post("/api/profil")
def enregistrer_profil(formulaire: ProfilFormulaire):
    """
    Formulaire d'accueil (ou « Mon profil ») : les réponses vont dans le
    profil de la session, en mémoire vive, oubliées à la fin de la session.
    Un champ vide efface l'information. Garde-fou : jamais de numéro de
    registre national ni de compte bancaire (même règle que l'outil
    mettre_a_jour_profil).
    """
    session = obtenir_session(formulaire.session_id)
    for champ in CHAMPS_FORMULAIRE:
        valeur = (getattr(formulaire, champ) or "").strip()
        if contient_donnee_sensible(valeur):
            return JSONResponse(status_code=400, content={
                "erreur": "Un numéro de registre national ou de compte n'est jamais enregistré.",
                "session_id": session.id})
        if valeur:
            session.profil[champ] = valeur
        else:
            session.profil.pop(champ, None)
    session.profil["public"] = public_du_profil(session.profil)
    return {"session_id": session.id, "profil": session.profil}


@app.get("/api/session/{session_id}")
def lire_session(session_id: str):
    """
    Ce que la session sait de la personne : profil (formulaire + ce que
    l'agent a enregistré pendant la conversation), documents lus (résumé
    seulement), lettres rédigées, nombre d'échanges gardés. Transparence :
    la personne voit ce qui est en mémoire et peut le corriger ou l'effacer.
    """
    session = obtenir_session(session_id[:64])
    return {
        "session_id": session.id,
        "profil": {k: v for k, v in session.profil.items() if v and k != "public"},
        "nb_echanges": len(session.historique),
        "documents": [{"type": (d.get("explication") or {}).get("type_document"),
                       "expediteur": (d.get("explication") or {}).get("expediteur")}
                      for d in session.documents],
        "lettres": [l["objet"] for l in session.documents_produits],
    }


@app.post("/api/oublier")
def oublier(demande: dict):
    """Bouton « Nouvelle conversation » : la session est effacée tout de suite."""
    oublier_session(str(demande.get("session_id", ""))[:64])
    return {"ok": True}


@app.get("/api/info")
def info():
    # Corpus : une ligne par document de sources.csv
    with open(ROOT / "data/sources.csv", encoding="utf-8") as f:
        sources = [{k: v for k, v in s.items() if k != "cle"}
                   for s in csv.DictReader(f, delimiter=";")]

    # Nombre de morceaux indexés
    chunks = ROOT / "data/chunks.jsonl"
    nb_chunks = sum(1 for _ in open(chunks, encoding="utf-8")) if chunks.exists() else None

    # Dernier résultat du benchmark principal (le plus récent par nom de
    # fichier). Les tests multilingues ou d'ablation ne sont pas affichés ici.
    benchmark = None
    for f in sorted((ROOT / "results" / "rag").glob("*_resume.json"), reverse=True):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("benchmark", "benchmark.json") == "benchmark.json":
            benchmark = r
            break

    # Version du prompt réellement utilisé par generate.py
    from generate import MODELES_PAR_DEFAUT, PROMPT_PATH
    with open(ROOT / PROMPT_PATH, encoding="utf-8") as f:
        prompt_version = yaml.safe_load(f).get("version")

    return {
        "sources": sources,
        "nb_chunks": nb_chunks,
        "benchmark": benchmark,
        "prompt_version": prompt_version,
        "fournisseur": os.getenv("LLM_PROVIDER", "mistral"),
        "modele": os.getenv("LLM_MODEL") or MODELES_PAR_DEFAUT.get(os.getenv("LLM_PROVIDER", "mistral")),
    }


# 3. La page web (doit être monté en dernier, après les routes /api)
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")