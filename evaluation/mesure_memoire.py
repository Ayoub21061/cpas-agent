"""
Mesure de la mémoire dans les agents (contrainte 6 : effet de la mémoire
sur les tokens).

La mémoire envoyée au modèle est une fenêtre glissante : les N derniers
échanges de la session (agents.messages_historique, N = NB_ECHANGES_PROMPT,
réponses raccourcies à LONGUEUR_REPONSE caractères).

Protocole (fixé à l'avance, aucun tirage aléatoire) :
  - 3 scénarios, un par agent. L'historique compte toujours 6 échanges :
    1 échange « clé » qui contient l'information nécessaire, et 5 échanges
    neutres (questions générales sur le CPAS).
  - l'échange clé est placé à une distance d = 1, 3 ou 5 du dernier message ;
  - la fenêtre envoyée au modèle vaut N = 0, 2, 4 ou 6 échanges ;
  - on mesure les tokens d'entrée de la boucle (par appel et au total) et
    on vérifie si la réponse (ou la lettre) reprend l'information clé.

Le profil contient public = général et commune = Ixelles, comme quand la
personne remplit le formulaire du site : on mesure la fenêtre seule, pas
l'état structuré (profil, documents).

Lancement, depuis la racine du dépôt :
    python evaluation/mesure_memoire.py
    python evaluation/mesure_memoire.py --fenetres 0 4 --agents lettre
"""

# Les modules de l'application sont dans src/ : on ajoute ce dossier au
# chemin de recherche de Python pour pouvoir les importer d'ici.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path

import agents
from generate import REQUETE, log_call
from memoire import LONGUEUR_REPONSE, obtenir_session, oublier_session

# Échanges neutres : ne contiennent aucune des informations clés.
NEUTRES = [
    ("Quels documents faut-il apporter au premier rendez-vous ?",
     "En général : une pièce d'identité, les preuves de revenus et un justificatif de domicile."),
    ("Combien de temps faut-il pour avoir une réponse ?",
     "Le CPAS doit prendre sa décision dans les 30 jours après la demande."),
    ("Le CPAS peut-il venir chez moi ?",
     "Oui, un assistant social fait souvent une visite à domicile pendant l'enquête sociale."),
    ("Puis-je être accompagné au rendez-vous ?",
     "Oui, vous pouvez venir avec une personne de confiance."),
    ("Où trouver les horaires du CPAS ?",
     "Sur le site de votre CPAS, ou en téléphonant à l'accueil."),
]

# Un scénario par agent : échange clé, dernier message, mots attendus dans
# la réponse (il suffit d'un ; comparaison sans accents ni majuscules).
SCENARIOS = {
    "questions": {
        "cle": ("Je touche le revenu d'intégration depuis trois mois.",
                "D'accord, vous êtes bénéficiaire du revenu d'intégration."),
        "message": "Est-ce que je peux le cumuler avec un job étudiant ?",
        "attendu": ["revenu d'integration"],
    },
    "situation": {
        "cle": ("Je suis sans-abri depuis deux semaines.",
                "Je comprends, merci de me l'avoir dit."),
        "message": "Quelles démarches dois-je faire en premier ?",
        "attendu": ["sans abri", "adresse de reference", "sans domicile"],
        "champ_profil": "logement",   # la clé compte aussi si l'agent l'enregistre dans le profil
    },
    "lettre": {
        "cle": ("Mon dossier au CPAS porte le numéro 2024/1187.",
                "Merci, je note votre numéro de dossier."),
        "message": "Écris maintenant la lettre pour demander où en est mon dossier.",
        "attendu": ["2024/1187"],
    },
}


def historique(cle, distance):
    """6 échanges, l'échange clé à `distance` du dernier message (1 = le plus récent)."""
    apres = NEUTRES[:distance - 1]
    avant = NEUTRES[distance - 1:]
    return [{"question": q, "reponse": r} for q, r in avant + [cle] + apres]


def utilise_la_cle(r, sc, profil):
    textes = [r.get("reponse") or ""] + [l.get("texte", "") for l in r.get("lettres", [])]
    texte = agents._normaliser(" ".join(textes))
    if any(agents._normaliser(a) in texte for a in sc["attendu"]):
        return True
    # Information enregistrée dans le profil (les échanges neutres n'en contiennent aucune).
    return bool(sc.get("champ_profil") and profil.get(sc["champ_profil"]))


def lancer(nom, distance, fenetre):
    sc = SCENARIOS[nom]
    agents.NB_ECHANGES_PROMPT = fenetre      # lu par messages_historique à chaque appel
    session = obtenir_session()
    session.historique = historique(sc["cle"], distance)
    session.profil.update({"public": "général", "commune": "Ixelles"})   # comme le formulaire du site   
    REQUETE.set(uuid.uuid4().hex[:12])
    try:
        r = agents.executer_agent(nom, sc["message"], session, langue="fr")
        profil = dict(session.profil)
    finally:
        oublier_session(session.id)
    # Une ligne de type par requête (impact.py), sans texte de la personne.
    log_call({"date": datetime.now(timezone.utc).isoformat(), "etape": "requete",
              "type": f"memoire_{nom}_n{fenetre}", "langue": "fr", "suivi": True})
    u = r["usage"]
    appels = max(u["nb_appels_agent"], 1)
    return {
        "agent": nom, "distance": distance, "fenetre": fenetre,
        "dans_la_fenetre": distance <= fenetre,
        "utilise_la_cle": utilise_la_cle(r, sc, profil),
        "profil": profil,
        "categorie": r["categorie"], "outils": r["outils_appeles"],
        "nb_appels": u["nb_appels_agent"],
        "tokens_entree": u["tokens_entree"], "tokens_sortie": u["tokens_sortie"],
        "tokens_entree_par_appel": round(u["tokens_entree"] / appels),
        "latence_s": u["latence_s"], "modele": u["modele"],
        "reponse": (r.get("reponse") or "")[:300],
        "lettre": r["lettres"][0]["texte"][:400] if r["lettres"] else None,
    }


def resume(lignes, fenetres):
    table = []
    for n in fenetres:
        ls = [l for l in lignes if l["fenetre"] == n]
        ligne = {
            "fenetre": n,
            "tokens_entree_par_appel": round(statistics.mean(l["tokens_entree_par_appel"] for l in ls)),
            "tokens_entree_total": round(statistics.mean(l["tokens_entree"] for l in ls)),
            "nb_appels": round(statistics.mean(l["nb_appels"] for l in ls), 2),
            "latence_s": round(statistics.mean(l["latence_s"] for l in ls), 2),
            "cle_utilisee": f"{sum(l['utilise_la_cle'] for l in ls)}/{len(ls)}",
        }
        for d in sorted({l["distance"] for l in ls}):
            ld = [l for l in ls if l["distance"] == d]
            ligne[f"d{d}"] = f"{sum(l['utilise_la_cle'] for l in ld)}/{len(ld)}"
        table.append(ligne)
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fenetres", type=int, nargs="+", default=[0, 2, 4, 6])
    p.add_argument("--distances", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--agents", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    args = p.parse_args()

    lignes = []
    for nom in args.agents:
        for d in args.distances:
            for n in args.fenetres:
                l = lancer(nom, d, n)
                lignes.append(l)
                print(f"{nom:9} d={d} N={n}  clé {'oui' if l['utilise_la_cle'] else 'non':3}  "
                      f"{l['nb_appels']} appel(s)  {l['tokens_entree_par_appel']:5} tok/appel  "
                      f"{l['tokens_entree']:6} tok  {l['latence_s']} s  [{', '.join(l['outils'])}]")

    table = resume(lignes, args.fenetres)
    print("\nN  tok/appel  tok total  appels  latence  clé    " +
          "  ".join(f"d{d}" for d in args.distances))
    for t in table:
        print(f"{t['fenetre']:<2} {t['tokens_entree_par_appel']:9} {t['tokens_entree_total']:10} "
              f"{t['nb_appels']:7} {t['latence_s']:7}  {t['cle_utilisee']:5}  " +
              "  ".join(t[f"d{d}"] for d in args.distances))

    sortie = Path("results/memoire") / f"{datetime.now():%Y%m%d-%H%M}_memoire_agents.json"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps({
        "date": datetime.now(timezone.utc).isoformat(),
        "longueur_reponse": LONGUEUR_REPONSE,
        "modele_boucle": lignes[0]["modele"] if lignes else None,
        "resume": table, "lancements": lignes,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRésultats : {sortie}")


if __name__ == "__main__":
    main()