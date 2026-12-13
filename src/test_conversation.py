"""
Test d'une conversation complète sur plusieurs messages, à travers l'API
(app.py), SANS clé API : le routeur et les agents sont remplacés par des
faux LLM qui jouent un scénario écrit à l'avance.

Ce test vérifie la boucle d'agent sur plusieurs tours :
  - une tâche en cours reste chez son agent, même si le routeur se trompe ;
  - un agent qui n'a pas l'outil nécessaire rend la main, et un autre agent
    prend le relais dans le même message ;
  - l'urgence est vérifiée à chaque message, même pendant une tâche.

Lancement, depuis la racine du dépôt :
    python src/test_conversation.py
"""

import test_agents as T          # fausse recherche + logs dans un fichier temporaire
import agents
import app
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

# Scénario : chaque appel au modèle de la boucle prend le faux LLM suivant
# dans cette file ; chaque appel au routeur prend la décision suivante.
file_agents = []
file_routeur = []
agents.get_llm_agent = lambda: file_agents.pop(0)
app.router_complet = lambda q, agent_actuel, derniere_reponse: file_routeur.pop(0)

client = TestClient(app.app)


def envoyer(message, menu, session_id=None):
    r = client.post("/api/ask", json={"question": message, "agent": menu,
                                      "session_id": session_id})
    return r.json()


def test_scenario_lettre_sur_plusieurs_tours():
    # 1. Menu « Ma situation », demande de lettre. Le routeur choisit « lettre » ;
    #    l'agent lettre lit le profil puis pose une question → tâche en cours.
    file_routeur.append(("lettre", "aucune"))
    file_agents.append(T.faux_llm(T.appel("lire_profil"),
                                  AIMessage(content="Quel est l'objet de la lettre ?")))
    r = envoyer("Je voudrais écrire au CPAS", "situation")
    sid = r["session_id"]
    assert r["agent"] == "lettre" and r["outils_appeles"] == ["lire_profil"]
    assert app.obtenir_session(sid).tache_en_cours == "lettre"

    # 2. Réponse longue. Le routeur se trompe (« situation ») : la tâche en
    #    cours garde le message chez l'agent lettre, qui écrit le brouillon.
    file_routeur.append(("situation", "aucune"))
    file_agents.append(T.faux_llm(
        T.appel("rediger_lettre", destinataire="CPAS de Jette", objet="Rendez-vous",
                corps="Madame, Monsieur,\nJe souhaite un rendez-vous.\n[Nom]"),
        AIMessage(content="Voici votre brouillon.")))
    r = envoyer("C'est pour demander un rendez-vous avec une assistante sociale, "
                "je vis seule avec mes deux enfants", "lettre", sid)
    assert r["agent"] == "lettre" and len(r["lettres"]) == 1
    assert app.obtenir_session(sid).tache_en_cours is None     # tâche finie

    # 3. Pendant une nouvelle tâche, message d'urgence : contacts, pas d'agent.
    file_routeur.append(("lettre", "vie"))
    r = envoyer("je n'en peux plus de tout ça", "lettre", sid)
    assert r["urgence"] == "vie" and r["reponse"] is None


def test_apres_un_brouillon_hors_sujet_va_a_l_agent_lettre():
    # Brouillon écrit, puis une question indirecte sur la lettre que le
    # routeur classe « hors sujet » : l'agent lettre la reçoit et traduit.
    file_routeur.append(("lettre", "aucune"))
    file_agents.append(T.faux_llm(
        T.appel("rediger_lettre", destinataire="CPAS", objet="Rendez-vous",
                corps="Madame, Monsieur,\nJe souhaite un rendez-vous.\n[Nom]"),
        AIMessage(content="Votre brouillon est prêt.")))
    sid = envoyer("Écris une lettre pour un rendez-vous", "lettre")["session_id"]

    agents.get_llm = lambda: None
    agents.get_llm_traduction = lambda _llm: T.faux_llm(AIMessage(content="Translation: ..."))
    file_routeur.append(("hors_sujet", "aucune"))
    file_agents.append(T.faux_llm(T.appel("traduire_brouillon")))
    r = envoyer("I don't speak French, explain me the mail", "lettre", sid)
    assert r["agent"] == "lettre" and r["outils_appeles"] == ["traduire_brouillon"]

    # Vraiment hors sujet après un brouillon : l'agent rend la main → message hors sujet.
    file_routeur.append(("hors_sujet", "aucune"))
    file_agents.append(T.faux_llm(T.appel("rendre_la_main", raison="Football, pas une lettre")))
    r = envoyer("Who won the football match?", "lettre", sid)
    assert r["categorie"] == "hors_sujet"


def test_scenario_relais_entre_agents():
    # L'agent situation reçoit une demande qu'il ne sait pas traiter (le
    # routeur l'y avait envoyée) : il rend la main, le routeur avait dit
    # « situation » aussi, donc relais vers l'agent questions.
    file_routeur.append(("situation", "aucune"))
    file_agents.append(T.faux_llm(T.appel("rendre_la_main", raison="Question générale")))
    file_agents.append(T.faux_llm(T.appel("chercher_dans_documents",
                                          question_fr="Délai de décision du CPAS ?")))
    r = envoyer("Combien de temps le CPAS a-t-il pour décider ?", "situation")
    assert r["transfert_depuis"] == "situation" and r["agent"] == "questions"
    assert r["trouve"]


def test_relais_depuis_questions_va_a_situation_jamais_hors_sujet():
    # « Ai-je droit au RIS ? » : le routeur dit « questions », l'agent questions
    # rend la main (demande personnelle). Avant : le relais finissait sur le
    # message « hors sujet ». Maintenant : l'agent situation prend le relais.
    file_routeur.append(("questions", "aucune"))
    file_agents.append(T.faux_llm(T.appel("rendre_la_main", raison="Demande personnelle")))
    file_agents.append(T.faux_llm(AIMessage(content="Avec qui vivez-vous ?")))
    r = envoyer("Ai-je droit au RIS ?", "questions")
    assert r["transfert_depuis"] == "questions" and r["agent"] == "situation"
    assert r["categorie"] != "hors_sujet"


def test_traduire_sans_brouillon_revient_a_l_agent_precedent():
    # Estimation (agent situation), puis « Peux-tu me le traduire en
    # néerlandais ? » que le routeur envoie à l'agent lettre. Sans brouillon,
    # l'agent lettre rend la main, et la demande revient à l'agent situation
    # (avant : « Aucun brouillon n'a encore été rédigé »).
    file_routeur.append(("situation", "aucune"))
    file_agents.append(T.faux_llm(AIMessage(content="Voici votre estimation.")))
    sid = envoyer("Je vis seul et je touche 900 euros", "situation")["session_id"]

    file_routeur.append(("lettre", "aucune"))
    file_agents.append(T.faux_llm(T.appel("traduire_brouillon")))
    file_agents.append(T.faux_llm(AIMessage(content="Het kader staat hieronder.")))
    r = envoyer("Peux-tu me le traduire en néerlandais stp ?", "situation", sid)
    assert r["transfert_depuis"] == "lettre" and r["agent"] == "situation"
    assert "brouillon" not in (r["reponse"] or "")


def test_changement_de_menu_abandonne_la_tache():
    file_routeur.append(("lettre", "aucune"))
    file_agents.append(T.faux_llm(AIMessage(content="Quel est l'objet de la lettre ?")))
    sid = envoyer("Je veux écrire une lettre", "lettre")["session_id"]
    assert app.obtenir_session(sid).tache_en_cours == "lettre"
    # L'utilisateur clique sur « Poser une question » : la tâche est abandonnée.
    file_routeur.append(("questions", "aucune"))
    file_agents.append(T.faux_llm(T.appel("chercher_dans_documents", question_fr="RI ?")))
    r = envoyer("Quelles sont les conditions du RI ?", "questions", sid)
    assert r["agent"] == "questions"


if __name__ == "__main__":
    for nom, f in list(globals().items()):
        if nom.startswith("test_") and callable(f):
            f()
            print("ok ", nom)
    assert not file_agents and not file_routeur, "scénario pas entièrement consommé"