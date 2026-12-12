"""
Test du routeur et des trois agents SANS clé API et sans index : un faux LLM joue un
scénario écrit à l'avance (quels outils il appelle, puis sa réponse), et la
recherche dans les documents est remplacée par une fausse fonction.

Ce test vérifie la tuyauterie (boucle, outils, garde-fous, format de sortie),
pas la qualité des réponses : celle-ci se mesure avec evaluate.py.

Lancement, depuis la racine du dépôt :
    python src/test_agents.py
"""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import tempfile
from pathlib import Path

import agents
import generate
import routeur
from memoire import obtenir_session

# Les logs du test vont dans un fichier temporaire, pas dans logs/llm_calls.jsonl
# (sinon les mesures d'impact compteraient des appels qui n'ont pas eu lieu).
generate.LOG_PATH = Path(tempfile.mkdtemp()) / "llm_calls_test.jsonl"


class FauxLLM(GenericFakeChatModel):
    """Faux modèle de chat : renvoie les messages de la liste, dans l'ordre.
    bind_tools ne fait rien (le scénario contient déjà les appels d'outils)."""

    def bind_tools(self, tools, **kwargs):
        return self


def faux_llm(*messages):
    return FauxLLM(messages=iter(messages))


def appel(nom, **arguments):
    """Message du LLM qui demande l'outil `nom` avec ces arguments."""
    return AIMessage(content="", tool_calls=[{"name": nom, "args": arguments, "id": f"id_{nom}"}])


def fausse_recherche(question_recherche, question_reponse, langue, **kwargs):
    """Remplace la chaîne RAG : réponse fixe avec une source."""
    return {"reponse": f"Réponse sur : {question_recherche}", "trouve": True,
            "categorie": "repondu", "langue": langue, "usage": None,
            "question_recherche": question_recherche,
            "extraits": [{"titre": "Guide du revenu d'intégration", "page": 4, "distance": 0.25}],
            "sources": [{"titre": "Guide du revenu d'intégration", "page": 4, "date": "2024",
                         "editeur": "SPP IS", "extrait": "...", "url": ""}]}


agents.repondre_depuis_documents = fausse_recherche


def test_questions_retour_direct():
    """L'agent questions appelle la recherche : sa réponse est rendue telle quelle."""
    s = obtenir_session()
    llm = faux_llm(appel("chercher_dans_documents",
                         question_fr="Quelles sont les conditions du revenu d'intégration ?"))
    r = agents.executer_agent("questions", "conditions RI ?", s, llm=llm)
    assert r["outils_appeles"] == ["chercher_dans_documents"], r["outils_appeles"]
    assert r["reponse"].startswith("Réponse sur : Quelles sont les conditions"), r["reponse"]
    assert r["trouve"] and r["categorie"] == "repondu" and len(r["sources"]) == 1
    assert r["usage"]["nb_appels_agent"] == 1     # retour direct : pas de 2e appel


def test_questions_document_puis_recherche():
    """Document reçu : l'agent le lit, puis cherche."""
    s = obtenir_session()
    s.documents.append({"texte": "Décision du CPAS : refus du revenu d'intégration."})
    llm = faux_llm(appel("lire_document_recu"),
                   appel("chercher_dans_documents", question_fr="Comment contester un refus ?"))
    r = agents.executer_agent("questions", "Je ne comprends pas ce courrier", s, llm=llm)
    assert r["outils_appeles"] == ["lire_document_recu", "chercher_dans_documents"]
    assert r["trouve"]


def test_situation_profil_et_garde_fou():
    """L'agent situation enregistre la commune, refuse un numéro de registre national."""
    s = obtenir_session()
    llm = faux_llm(appel("lire_profil"),
                   appel("mettre_a_jour_profil", champ="commune", valeur="Jette"),
                   appel("mettre_a_jour_profil", champ="age", valeur="85.07.30-033.61"),
                   appel("trouver_cpas_competent", commune="jette"),
                   AIMessage(content="Vous pourriez avoir droit au revenu d'intégration."))
    r = agents.executer_agent("situation", "J'habite à Jette", s, llm=llm)
    assert s.profil.get("commune") == "Jette"
    assert "age" not in s.profil, "le numéro de registre national a été enregistré"
    assert r["reponse"].startswith("Vous pourriez"), r["reponse"]


def test_lettre_brouillon():
    """L'agent lettre produit un brouillon, gardé en mémoire et renvoyé au site."""
    s = obtenir_session()
    s.profil.update({"prenom": "Sam", "nom": "Dupont"})
    llm = faux_llm(appel("lire_profil"),
                   appel("rediger_lettre", destinataire="CPAS de Jette", objet="Demande de rendez-vous",
                         corps="Madame, Monsieur,\nJe souhaite un rendez-vous.\nSam Dupont"),
                   AIMessage(content="Voici votre brouillon. Vérifiez la date."))
    r = agents.executer_agent("lettre", "Une lettre pour un rendez-vous", s, llm=llm)
    assert len(r["lettres"]) == 1 and "Objet : Demande de rendez-vous" in r["lettres"][0]["texte"]
    assert s.documents_produits


def test_lettre_traduire_le_brouillon():
    """« I don't understand French » après un brouillon : traduction fidèle par
    traduire_brouillon, affichée telle quelle (retour direct)."""
    s = obtenir_session()
    s.documents_produits.append({"objet": "RDV", "texte": "Objet : Demande de rendez-vous"})
    traduction = "Here is the translation of your draft. Subject: Appointment request."
    agents.get_llm = lambda: None
    agents.get_llm_traduction = lambda _llm: faux_llm(AIMessage(content=traduction))
    llm = faux_llm(appel("traduire_brouillon"))
    r = agents.executer_agent("lettre", "I don't understand French, what did you write?",
                              s, llm=llm, langue="en")
    assert r["outils_appeles"] == ["traduire_brouillon"]
    assert r["reponse"] == traduction and not r["lettres"] and r["tache_en_cours"] is False


def test_lettre_en_anglais_refusee():
    """Garde-fou : rediger_lettre refuse une lettre qui n'est pas en français."""
    s = obtenir_session()
    llm = faux_llm(appel("rediger_lettre", destinataire="CPAS", objet="Appointment",
                         corps="Dear Sir or Madam, I would like to request an appointment "
                               "with a social worker. Kind regards, Sam Dupont"),
                   AIMessage(content="I will translate it instead."))
    r = agents.executer_agent("lettre", "write it in English", s, llm=llm, langue="en")
    assert not r["lettres"] and not s.documents_produits


def test_condition_arret():
    """Un LLM qui appelle des outils sans fin est arrêté par la limite d'itérations."""
    s = obtenir_session()
    llm = faux_llm(*[appel("lire_profil") for _ in range(20)])
    r = agents.executer_agent("situation", "boucle", s, llm=llm)
    assert r["categorie"] == "sans_reponse" and not r["trouve"]


def test_agent_rend_la_main():
    """L'agent situation reçoit une demande de lettre : il rend la main."""
    s = obtenir_session()
    llm = faux_llm(appel("rendre_la_main", raison="Demande de lettre, pas mon rôle"))
    r = agents.executer_agent("situation", "Écris-moi une lettre", s, llm=llm)
    assert r["categorie"] == "transfert" and r["transfert"] and r["reponse"] is None


def test_tache_en_cours():
    """Question posée à la personne → tâche en cours ; brouillon produit → terminée."""
    s = obtenir_session()
    r = agents.executer_agent("lettre", "Une lettre", s,
                              llm=faux_llm(AIMessage(content="Pour quel objet ?")))
    assert r["tache_en_cours"] is True
    r = agents.executer_agent("lettre", "Un rendez-vous", s, llm=faux_llm(
        appel("rediger_lettre", destinataire="CPAS", objet="RDV", corps="Madame, Monsieur"),
        AIMessage(content="Voici le brouillon. Des questions ?")))
    assert r["tache_en_cours"] is False


def test_question_suivie_d_une_precision():
    """Question suivie d'une précision entre parenthèses (vu dans scenario_reel.py)."""
    s = obtenir_session()
    texte = "Dans quelle situation familiale vous trouvez-vous ?\n(Seule, en couple, etc.)"
    r = agents.executer_agent("situation", "J'ai 2 enfants", s, llm=faux_llm(AIMessage(content=texte)))
    assert r["tache_en_cours"] is True


def test_commune_inventee_refusee():
    """Pas de commune donnée : l'outil refuse « Bruxelles » deviné par le modèle."""
    s = obtenir_session()
    outil = [t for t in agents.construire_outils(s, {"sources": [], "rag": [], "lettres": [],
                                                     "transfert": None}, "fr",
                                                 "J'aimerais un rendez-vous au CPAS")["situation"]
             if t.name == "trouver_cpas_competent"][0]
    assert '"trouve": false' in outil.invoke({"commune": "Bruxelles"})
    # Commune donnée dans le message : acceptée (accents et casse ignorés).
    outil = [t for t in agents.construire_outils(s, {"sources": [], "rag": [], "lettres": [],
                                                     "transfert": None}, "fr",
                                                 "J'habite à schaerbeek")["situation"]
             if t.name == "trouver_cpas_competent"][0]
    assert '"trouve": true' in outil.invoke({"commune": "Schaerbeek"})
    # Nom court dans le message, nom officiel dans l'appel : accepté et trouvé.
    outil = [t for t in agents.construire_outils(s, {"sources": [], "rag": [], "lettres": [],
                                                     "transfert": None}, "fr",
                                                 "Je vis à Molenbeek")["situation"]
             if t.name == "trouver_cpas_competent"][0]
    assert "Molenbeek-Saint-Jean" in outil.invoke({"commune": "Molenbeek-Saint-Jean"})
    assert "Molenbeek-Saint-Jean" in outil.invoke({"commune": "Molenbeek"})


def test_boucle_plusieurs_outils():
    """La boucle enchaîne plusieurs outils avant de répondre (agent situation)."""
    s = obtenir_session()
    llm = faux_llm(appel("lire_profil"),
                   appel("mettre_a_jour_profil", champ="nb_enfants", valeur="2"),
                   appel("chercher_dans_documents", question_fr="Aides pour un parent seul ?"),
                   appel("trouver_cpas_competent", commune="Jette"),
                   AIMessage(content="Vous pourriez avoir droit au revenu d'intégration."))
    r = agents.executer_agent("situation", "J'ai 2 enfants, j'habite à Jette", s, llm=llm)
    assert r["outils_appeles"] == ["lire_profil", "mettre_a_jour_profil",
                                   "chercher_dans_documents", "trouver_cpas_competent"]
    assert r["usage"]["nb_appels_agent"] == 5 and r["sources"]


def classement(classe, urgence="aucune"):
    """Réponse du faux LLM au routeur : la sortie structurée ClassementMessage
    arrive sous forme d'appel d'outil, comme avec un vrai modèle Mistral."""
    return appel("ClassementMessage", classe=classe, raison="test", urgence=urgence)


def test_routeur_change_d_agent():
    """Demande de lettre dans le menu situation → agent lettre."""
    llm = faux_llm(classement("lettre"))
    assert routeur.router("Tu peux m'écrire une lettre ?", "situation", llm=llm) == "lettre"


def test_routeur_hors_sujet():
    llm = faux_llm(classement("hors_sujet"))
    assert routeur.router("Qui a gagné le Ballon d'or ?", "questions", llm=llm) == "hors_sujet"


def test_routeur_json_invalide_garde_agent_actuel():
    """Le modèle répond du texte au lieu du JSON : on garde l'agent actuel."""
    llm = faux_llm(AIMessage(content="Je pense que c'est une lettre."))
    assert routeur.router("2", "situation", llm=llm) == "situation"


def test_routeur_reponse_courte_garde_agent():
    """« Jette » après une question : agent actuel, même si le modèle dit hors sujet."""
    llm = faux_llm(classement("hors_sujet"), classement("hors_sujet"))
    assert routeur.router("Jette", "situation", "Dans quelle commune habitez-vous ?", llm=llm) == "situation"
    assert routeur.router("Sam Dupont", "lettre", "Quel nom dois-je mettre ?", llm=llm) == "lettre"


def test_routeur_urgence_jugee_par_le_llm():
    """Formulation que les mots-clés ratent : l'urgence vient du modèle."""
    llm = faux_llm(classement("situation", urgence="vie"))
    assert routeur.router_complet("Je n'en peux plus, je veux que tout s'arrête", "situation",
                                  llm=llm) == ("situation", "vie")


def test_routeur_urgence_meme_en_reponse_courte():
    """Réponse courte après une question : l'agent est gardé, mais l'urgence
    est quand même jugée (la règle ne saute plus l'appel au LLM)."""
    llm = faux_llm(classement("hors_sujet", urgence="vie"))
    assert routeur.router_complet("à quoi bon vivre", "situation", "Avez-vous des revenus ?",
                                  llm=llm) == ("situation", "vie")


def test_routeur_message_long_passe_par_le_llm():
    """Après une question, un message long (nouvelle demande) va quand même au LLM."""
    llm = faux_llm(classement("lettre"))
    assert routeur.router("En fait je voudrais plutôt que tu m'écrives une lettre", "situation",
                          "Combien d'enfants avez-vous ?", llm=llm) == "lettre"


if __name__ == "__main__":
    for nom, f in list(globals().items()):
        if nom.startswith("test_") and callable(f):
            f()
            print("ok ", nom)