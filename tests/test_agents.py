"""
Test du routeur et des trois agents SANS clé API et sans index : un faux LLM joue un
scénario écrit à l'avance (quels outils il appelle, puis sa réponse), et la
recherche dans les documents est remplacée par une fausse fonction.

Ce test vérifie la tuyauterie (boucle, outils, garde-fous, format de sortie),
pas la qualité des réponses : celle-ci se mesure avec evaluate.py.

Lancement, depuis la racine du dépôt :
    python tests/test_agents.py
"""

# Les modules de l'application sont dans src/ : on ajoute ce dossier au
# chemin de recherche de Python pour pouvoir les importer d'ici.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import json
import tempfile
from pathlib import Path

import agents
import generate
import extraction_profil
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
    llm = faux_llm(appel("mettre_a_jour_profil", champ="commune", valeur="Jette"),
                   appel("mettre_a_jour_profil", champ="age", valeur="85.07.30-033.61"),
                   AIMessage(content="Vous pourriez avoir droit au revenu d'intégration."))
    r = agents.executer_agent("situation", "J'habite à Jette", s, llm=llm)
    assert s.profil.get("commune") == "Jette"
    assert "age" not in s.profil, "le numéro de registre national a été enregistré"
    assert r["reponse"].startswith("Vous pourriez"), r["reponse"]


def test_lettre_brouillon():
    """L'agent lettre produit un brouillon, gardé en mémoire et renvoyé au site."""
    s = obtenir_session()
    s.profil.update({"prenom": "Sam", "nom": "Dupont"})
    llm = faux_llm(appel("rediger_lettre", destinataire="CPAS de Jette", objet="Demande de rendez-vous",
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
    assert r["reponse"] == traduction and not r["lettres"]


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
    llm = faux_llm(*[appel("mettre_a_jour_profil", champ="age", valeur="30") for _ in range(20)])
    r = agents.executer_agent("situation", "boucle", s, llm=llm)
    assert r["categorie"] == "sans_reponse" and not r["trouve"]


def test_agent_rend_la_main():
    """L'agent situation reçoit une demande de lettre : il rend la main."""
    s = obtenir_session()
    llm = faux_llm(appel("rendre_la_main", raison="Demande de lettre, pas mon rôle"))
    r = agents.executer_agent("situation", "Écris-moi une lettre", s, llm=llm)
    assert r["categorie"] == "transfert" and r["transfert"] and r["reponse"] is None


def test_commune_inventee_refusee():
    """Pas de commune donnée : l'outil refuse « Bruxelles » deviné par le modèle."""
    s = obtenir_session()
    outil = [t for t in agents.construire_outils(s, {"sources": [], "rag": [], "lettres": [],
                                                     "transfert": None}, "fr",
                                                 "J'aimerais un rendez-vous au CPAS")["questions"]
             if t.name == "trouver_cpas_competent"][0]
    assert '"trouve": false' in outil.invoke({"commune": "Bruxelles"})
    # Commune donnée dans le message : acceptée (accents et casse ignorés).
    outil = [t for t in agents.construire_outils(s, {"sources": [], "rag": [], "lettres": [],
                                                     "transfert": None}, "fr",
                                                 "J'habite à schaerbeek")["questions"]
             if t.name == "trouver_cpas_competent"][0]
    assert '"trouve": true' in outil.invoke({"commune": "Schaerbeek"})
    # Nom court dans le message, nom officiel dans l'appel : accepté et trouvé.
    outil = [t for t in agents.construire_outils(s, {"sources": [], "rag": [], "lettres": [],
                                                     "transfert": None}, "fr",
                                                 "Je vis à Molenbeek")["questions"]
             if t.name == "trouver_cpas_competent"][0]
    assert "Molenbeek-Saint-Jean" in outil.invoke({"commune": "Molenbeek-Saint-Jean"})
    assert "Molenbeek-Saint-Jean" in outil.invoke({"commune": "Molenbeek"})


def test_boucle_plusieurs_outils():
    """La boucle enchaîne plusieurs outils avant de répondre (agent situation)."""
    s = obtenir_session()
    llm = faux_llm(appel("mettre_a_jour_profil", champ="nb_enfants", valeur="2"),
                   appel("mettre_a_jour_profil", champ="commune", valeur="Jette"),
                   appel("chercher_dans_documents", question_fr="Aides pour un parent seul ?"),
                   appel("chercher_dans_documents", question_fr="Documents pour le RI ?"),
                   AIMessage(content="Vous pourriez avoir droit au revenu d'intégration."))
    r = agents.executer_agent("situation", "J'ai 2 enfants, j'habite à Jette", s, llm=llm)
    assert r["outils_appeles"] == ["mettre_a_jour_profil", "mettre_a_jour_profil",
                                   "chercher_dans_documents", "chercher_dans_documents"]
    assert r["usage"]["nb_appels_agent"] == 5 and r["sources"]


def test_chaque_agent_a_seulement_ses_outils():
    """Outils propres à chaque rôle ; seul rendre_la_main est commun aux trois."""
    s = obtenir_session()
    outils = {nom: {t.name for t in liste} for nom, liste in agents.construire_outils(
        s, {"sources": [], "rag": [], "lettres": [], "transfert": None}, "fr").items()}
    assert outils["questions"] & outils["situation"] & outils["lettre"] == {"rendre_la_main"}
    assert "mettre_a_jour_profil" in outils["situation"] and "mettre_a_jour_profil" not in (
        outils["questions"] | outils["lettre"])
    assert "rediger_lettre" in outils["lettre"] and "rediger_lettre" not in (
        outils["questions"] | outils["situation"])


def test_memoire_commune_dans_le_prompt():
    """Le profil (mémoire commune) est donné aux trois agents dans leur prompt."""
    s = obtenir_session()
    assert "rien pour l'instant" in agents.bloc_memoire(s)
    s.profil.update({"commune": "Jette", "numero_dossier": "2026/04512", "public": "général"})
    bloc = agents.bloc_memoire(s)
    assert "Jette" in bloc and "2026/04512" in bloc and "général" not in bloc


def test_extraction_profil_apres_une_question():
    """Réponse à une question de l'assistant : le profil est mis à jour par le
    code, sans dépendre de l'agent (garde-fou registre national compris)."""
    s = obtenir_session()
    s.ajouter_echange("J'ai besoin d'aide", "Dans quelle commune habitez-vous ?")
    llm = faux_llm(appel("ExtraitProfil", commune="Jette", nb_enfants="2",
                         numero_dossier="85.07.30-033.61"))
    trouve = extraction_profil.extraire_et_enregistrer("Jette, avec mes 2 enfants", s, llm=llm)
    assert trouve == {"commune": "Jette", "nb_enfants": "2"}
    assert s.profil["commune"] == "Jette" and "numero_dossier" not in s.profil


def test_pas_d_extraction_sans_question():
    """Pas de question de l'assistant : aucun appel au LLM (économie)."""
    s = obtenir_session()
    s.ajouter_echange("Bonjour", "Voici les conditions du revenu d'intégration.")
    assert extraction_profil.extraire_et_enregistrer("Merci", s, llm=faux_llm()) == {}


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

def test_logs_sans_texte_de_la_personne():
    """Les logs ne gardent que des mesures : ni la question, ni la réponse,
    ni la « raison » du routeur (qui paraphrase la question)."""
    secret = "je gagne 1350 euros et je vis à Jette"
    generate.log_call({"etape": "essai", "question": secret, "reponse": secret,
                       "raison": secret, "tokens_entree": 12})
    contenu = generate.LOG_PATH.read_text(encoding="utf-8")
    assert secret not in contenu
    derniere = json.loads(contenu.strip().splitlines()[-1])
    assert derniere["etape"] == "essai" and derniere["tokens_entree"] == 12
    # Aucune ligne écrite pendant les autres tests (agents, routeur...) non plus.
    for ligne in contenu.splitlines():
        assert not ({"question", "reponse", "raison"} & json.loads(ligne).keys())
