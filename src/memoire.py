"""
Mémoire de l'agent : les informations partagées pendant une session.

Une Session contient ce que tous les agents (questions, situation, lettre)
peuvent lire et compléter : profil, langue, étape, documents lus, historique.
Elle est gardée en mémoire du serveur, jamais sur disque, et expire après
30 minutes d'inactivité (minimisation des données, RGPD).

Correspondance LangGraph : Session = le "state" du graphe, et _SESSIONS joue
le rôle du checkpointer (session.id = thread_id).
"""

import time
import uuid
from dataclasses import dataclass, field

DUREE_SESSION = 30 * 60      # secondes d'inactivité avant oubli
NB_ECHANGES_GARDES = 10      # historique conservé dans la session
NB_ECHANGES_PROMPT = 4       # historique envoyé au modèle (2 → 4 : une lettre demande plusieurs questions)
LONGUEUR_REPONSE = 300       # caractères gardés par réponse dans le prompt


@dataclass
class Session:
    id: str
    langue: str | None = None
    profil: dict = field(default_factory=dict)       # public, commune...
    etape: str | None = None                         # pour l'agent situation, plus tard
    documents: list = field(default_factory=list)    # résumés des documents lus
    documents_produits: list = field(default_factory=list)  # brouillons de lettres (agent lettre)
    agent: str | None = None                         # dernier agent utilisé (menu du site)
    # Agent dont la tâche n'est pas finie (il a posé une question et attend la
    # réponse). Tant qu'il est rempli, les messages lui reviennent directement
    # (app.py) ; il se vide quand l'agent finit ou rend la main.
    tache_en_cours: str | None = None
    historique: list = field(default_factory=list)   # [{"question", "reponse"}]
    derniere_activite: float = field(default_factory=time.time)


    def ajouter_echange(self, question, reponse):
        self.historique.append({"question": question, "reponse": reponse or ""})
        self.historique = self.historique[-NB_ECHANGES_GARDES:]


_SESSIONS: dict[str, Session] = {}


def nettoyer():
    """Oublie les sessions inactives depuis plus de DUREE_SESSION."""
    limite = time.time() - DUREE_SESSION
    for sid in [k for k, s in _SESSIONS.items() if s.derniere_activite < limite]:
        del _SESSIONS[sid]


def obtenir_session(session_id=None):
    """Session existante, ou nouvelle si l'identifiant est inconnu ou expiré.
    Un identifiant inventé par le client ne crée jamais de session à son nom."""
    nettoyer()
    session = _SESSIONS.get(session_id) if session_id else None
    if session is None:
        session = Session(id=uuid.uuid4().hex)
        _SESSIONS[session.id] = session
    session.derniere_activite = time.time()
    return session


def oublier_session(session_id):
    """Bouton « effacer la conversation » : tout est supprimé immédiatement."""
    _SESSIONS.pop(session_id, None)


def pose_une_question(texte, nb_lignes=3):
    """
    Vrai si l'assistant pose une question à la personne : un « ? » dans les
    dernières lignes de sa réponse.

    Pas seulement « finit par ? » : le modèle ajoute souvent une précision
    après sa question, par exemple
        « Dans quelle situation familiale vous trouvez-vous ?
          (Seule, en couple, avec enfants, etc.) »
    (vu dans scenario_reel.py : la tâche en cours n'était pas détectée).
    """
    if not texte:
        return False
    lignes = [l for l in str(texte).splitlines() if l.strip()]
    return any("?" in l for l in lignes[-nb_lignes:])


def formater_historique(historique):
    """Derniers échanges, réponses raccourcies, pour le prompt de reformulation."""
    lignes = []
    for e in historique[-NB_ECHANGES_PROMPT:]:
        lignes.append(f"Personne : {str(e.get('question', ''))[:500]}")
        lignes.append(f"Assistant : {str(e.get('reponse') or '')[:LONGUEUR_REPONSE]}")
    return "\n".join(lignes)