"""
Conversation sur plusieurs messages avec le VRAI modèle Mistral (il faut
MISTRAL_API_KEY dans .env et l'index construit).

Le script envoie les messages un par un à l'API du site (app.py), dans la
même session, et affiche pour chaque tour : l'agent qui a répondu, les
outils appelés dans l'ordre, s'il a gardé la tâche en cours, et la réponse.
C'est la trace qui montre la boucle d'agent : plusieurs outils par tour, la
tâche qui reste chez l'agent lettre, le relais entre agents.

Lancement, depuis la racine du dépôt :
    python evaluation/scenario_reel.py
"""

# Les modules de l'application sont dans src/ : on ajoute ce dossier au
# chemin de recherche de Python pour pouvoir les importer d'ici.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient

import app

# (message, menu choisi sur le site)
SCENARIO = [
    ("J'ai 2 enfants et j'habite à Jette", "situation"),
    ("Je suis seule avec eux et je n'ai plus de revenus depuis un mois", "situation"),
    ("Tu peux m'écrire une lettre pour demander un rendez-vous au CPAS ?", "situation"),
    ("Je m'appelle Sam Dupont, c'est pour un rendez-vous avec une assistante sociale", "lettre"),
    ("Au fait, combien de temps le CPAS a-t-il pour répondre à ma demande ?", "lettre"),
]


if __name__ == "__main__":
    client = TestClient(app.app)
    session_id = None
    menu_suivant = None
    for numero, (message, menu) in enumerate(SCENARIO, start=1):
        # Comme le site : si l'agent a changé au tour précédent, le menu suit.
        menu = menu_suivant or menu
        r = client.post("/api/ask", json={"question": message, "agent": menu,
                                          "session_id": session_id}).json()
        session_id = r.get("session_id", session_id)
        session = app.obtenir_session(session_id)

        print(f"\n=== Tour {numero} (menu : {menu}) ===")
        print(f"Personne : {message}")
        if r.get("erreur"):
            print("ERREUR :", r["erreur"], r.get("detail"))
            continue
        if r.get("urgence"):
            print("URGENCE :", r["urgence"])
            continue
        relais = f" (relais depuis {r['transfert_depuis']})" if r.get("transfert_depuis") else ""
        print(f"Agent : {r.get('agent')}{relais}   catégorie : {r.get('categorie')}")
        print("Outils :", " → ".join(r.get("outils_appeles") or []) or "aucun")
        print("Tâche en cours après ce tour :", session.tache_en_cours)
        print("Réponse :", (r.get("reponse") or "")[:400])
        for lettre in r.get("lettres") or []:
            print("--- Brouillon ---\n" + lettre["texte"][:600])
        menu_suivant = r.get("agent") or menu

    print("\nProfil final :", app.obtenir_session(session_id).profil)