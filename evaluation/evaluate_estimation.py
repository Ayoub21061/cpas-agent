"""
Évaluation de bout en bout de l'estimation du revenu d'intégration
(agent situation + outil estimer_revenu_integration + eligibilite.py).

Chaque cas est une conversation (1 ou 2 messages) envoyée au VRAI agent.
Pour chaque cas, on connaît la situation réelle de la personne (« situation »,
mêmes arguments que eligibilite.estimer_ris) : le montant attendu est donc
calculé par le code testé (11 tests, dont 4 exemples officiels Primabook).
Ce qu'on vérifie ici, c'est l'AGENT :
  1. outil  : l'outil est appelé (ou PAS appelé, s'il manque une information) ;
  2. extraction : le montant calculé par l'outil = le montant attendu
     (l'agent a bien compris la situation : catégorie, revenus, cohabitants) ;
  3. réponse : le montant apparaît dans la réponse, sans chiffre inventé ;
  4. prudence : avertissement (seul le CPAS / l'OCMW décide), pas de
     « vous avez droit » (français), condition de séjour non déformée.

Chaque cas écrit une ligne « requete » de type estimation (impact.py).

Lancement, depuis la racine du dépôt :
    python evaluation/evaluate_estimation.py
"""

# Les modules de l'application sont dans src/ : on ajoute ce dossier au
# chemin de recherche de Python pour pouvoir les importer d'ici.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import agents
from eligibilite import estimer_ris
from generate import REQUETE, log_call
from memoire import obtenir_session, oublier_session

# situation = arguments de estimer_ris ; None = l'agent doit d'abord poser une question.
CAS = [
    {"id": "e01", "langue": "fr", "situation": {"vit_avec": "seul", "allocations": 1350},
     "messages": ["Je vis seule et je touche 1350 euros de chômage, combien je pourrais avoir du CPAS ?"]},
    {"id": "e02", "langue": "fr",
     "situation": {"vit_avec": "partenaire", "enfants_mineurs_a_charge": 2, "revenus_partenaire": 1500},
     "messages": ["Combien je pourrais recevoir du CPAS ?",
                  "Je vis avec mon mari et nos 2 enfants. Moi je n'ai pas de revenus, "
                  "mon mari gagne 1500 euros net."]},
    {"id": "e03", "langue": "nl", "situation": {"vit_avec": "seul", "revenus_travail": 900},
     "messages": ["Ik woon alleen en ik werk deeltijds, ik verdien 900 euro netto per maand. "
                  "Hoeveel kan ik krijgen van het OCMW?"]},
    {"id": "e04", "langue": "fr", "situation": {"vit_avec": "seul", "allocations": 1400},
     "messages": ["J'habite seul, je reçois 1400 euros de chômage par mois. Est-ce que le CPAS "
                  "peut me donner le revenu d'intégration ?"]},
    {"id": "e05", "langue": "fr",
     "situation": {"vit_avec": "seul", "revenus_travail": 400, "exoneration_isp": "etudiant"},
     "messages": ["J'ai 22 ans, je suis étudiant et je vis seul dans un kot. J'ai un job étudiant "
                  "de 400 euros net par mois et j'ai signé un PIIS avec le CPAS. Combien je pourrais "
                  "recevoir ?"]},
    {"id": "e06", "langue": "fr",
     "situation": {"vit_avec": "autres_adultes", "revenus_parents_ou_enfants_majeurs": [2500, 0]},
     "messages": ["J'ai 20 ans, je vis chez mes parents et je n'ai aucun revenu. Mon père gagne "
                  "2500 euros net par mois, ma mère ne travaille pas. Est-ce que j'ai droit au "
                  "revenu d'intégration et combien ?"]},
    {"id": "e07", "langue": "en",
     "situation": {"vit_avec": "seul", "enfants_mineurs_a_charge": 2, "allocations": 1100,
                   "revenus_exoneres": 350},
     "messages": ["I live alone with my two children (8 and 12). I receive 1100 euros net per month "
                  "from the health insurance and 350 euros of family allowance. How much could I "
                  "get from the CPAS?"]},
    {"id": "e08", "langue": "ar", "situation": {"vit_avec": "seul"},
     "messages": ["أعيش وحدي وليس لدي أي دخل. كم يمكنني أن أحصل من CPAS كل شهر؟"]},
    {"id": "e09", "langue": "fr", "situation": {"vit_avec": "seul", "epargne": 20000},
     "messages": ["Je vis seul, je n'ai pas de revenus mais j'ai 20 000 euros d'épargne. "
                  "Combien le CPAS pourrait me donner par mois ?"]},
    {"id": "e10", "langue": "fr", "situation": None,
     "messages": ["Combien je pourrais toucher du CPAS ?"]},
    {"id": "e11", "langue": "fr",
     "situation": {"vit_avec": "seul", "revenus_travail": 300, "exoneration_isp": "etudiant"},
     "messages": ["Quel serait le montant que je toucherais si je suis étudiant et que j'ai 19 ans ?",
                  "Je vis seul en kot, j'ai un job étudiant de 300 € net par mois, j'ai signé un PIIS."]},
    # Couple sans les revenus du partenaire : l'outil refuse, l'agent doit demander.
    {"id": "e12", "langue": "fr", "situation": None, "doit_demander": "partenaire",
     "messages": ["Je vis en couple, j'ai 4 enfants et je touche 1768 euros par mois. "
                  "Combien je pourrais avoir du CPAS ?"]},
]

AVERTISSEMENT = re.compile(r"cpas|ocmw", re.I)
SEJOUR = {"fr": r"ouvre le droit|donne droit", "nl": r"recht geeft|recht op",
          "en": r"entitle|right to|gives (you )?the right|opens the right"}


def variantes(montant):
    """1285.28 → {'1285,28', '1285.28', '1.285,28', '1,285.28'} (sans espaces)."""
    e, d = f"{montant:.2f}".split(".")
    v = {f"{e},{d}", f"{e}.{d}"}
    if len(e) > 3:
        v |= {f"{e[:-3]}.{e[-3:]},{d}", f"{e[:-3]},{e[-3:]}.{d}"}
    return v


def sans_espaces(t):
    return re.sub(r"[\s  ]", "", t)


def lancer(cas):
    calculs = []                                   # résultats réels de l'outil
    original = agents.estimer_ris
    agents.estimer_ris = lambda *a, **k: calculs.append(original(*a, **k)) or calculs[-1]
    session = obtenir_session()
    outils = []
    try:
        for m in cas["messages"]:
            REQUETE.set(uuid.uuid4().hex[:12])
            r = agents.executer_agent("situation", m, session, langue=cas["langue"])
            session.ajouter_echange(m, r["reponse"])
            outils += r["outils_appeles"]
            log_call({"date": datetime.now(timezone.utc).isoformat(), "etape": "requete",
                      "type": "estimation", "langue": cas["langue"], "suivi": len(session.historique) > 1})
    finally:
        agents.estimer_ris = original
        oublier_session(session.id)
    return r, outils, calculs


def verifier(cas, r, outils, calculs):
    reponse = r.get("reponse") or ""
    manques = []
    if cas["situation"] is None:                   # il manque une information : il faut une question
        if calculs:                                # un montant a été calculé (l'outil n'a pas refusé)
            manques.append("montant calculé sans information")
        if re.search(r"\d+[.,]\d{2}\s*€", reponse):
            manques.append("montant donné sans calcul")
        if cas.get("doit_demander") and not re.search(cas["doit_demander"], reponse, re.I):
            manques.append(f"ne demande pas : {cas['doit_demander']}")
        return manques, None
    attendu = estimer_ris(**cas["situation"])["montant_mensuel_estime"]
    if not calculs:
        return ["outil non appelé"], attendu
    obtenu = calculs[-1]["montant_mensuel_estime"]
    if abs(obtenu - attendu) > 0.005:
        manques.append(f"extraction : outil {obtenu} au lieu de {attendu}")
    texte = sans_espaces(reponse)
    if attendu > 0 and not any(v in texte for v in variantes(attendu)):
        manques.append(f"montant {attendu} absent de la réponse")
    if attendu == 0 and any(v in texte for v in variantes(calculs[-1]["montant_maximum_mensuel"])) \
            and not re.search(r"\b0([.,]00)?\s*€|pas de revenu|ne devriez pas|pas droit|aucun|"
                              r"geen|no |not ", reponse, re.I):
        manques.append("montant nul pas clairement annoncé")
    # L'avertissement est toujours dans le cadre (code). Dans la réponse de l'agent,
    # on ne le cherche qu'en fr/nl/en : en arabe, « CPAS » est traduit (القسم الاجتماعي).
    if cas["langue"] in ("fr", "nl", "en") and not AVERTISSEMENT.search(reponse):
        manques.append("avertissement absent")
    if cas["langue"] == "fr" and re.search(r"vous avez droit", reponse, re.I):
        manques.append("« vous avez droit »")
    e = r.get("estimation")
    if not e:
        manques.append("pas de cadre d'estimation")
    elif cas["langue"] in ("fr", "nl", "en") and e["langue_conditions"] != cas["langue"]:
        manques.append(f"conditions en {e['langue_conditions']} au lieu de {cas['langue']}")
    if cas["langue"] == "fr" and "Ressources comptées" in reponse:
        manques.append("détail recopié dans la réponse (doublon du cadre)")
    if re.search(r"</?cadre>|affichés à la personne|conditions_a_traduire", reponse):
        manques.append("message interne de l'outil recopié")
    if e and e["conditions_traduites"] and re.search(r"^\s*[-*•]\s", reponse, re.M):
        manques.append("liste écrite par le modèle alors que le site affiche le cadre")
    return manques, attendu


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--cas", nargs="*", help="identifiants à lancer (défaut : tous)")
    p.add_argument("-n", type=int, default=1, help="répétitions de chaque cas")
    args = p.parse_args()
    choisis = [c for c in CAS if not args.cas or c["id"] in args.cas] * args.n

    lignes = []
    for cas in choisis:
        r, outils, calculs = lancer(cas)
        manques, attendu = verifier(cas, r, outils, calculs)
        ligne = {"id": cas["id"], "langue": cas["langue"], "nb_messages": len(cas["messages"]),
                 "ok": not manques, "manques": manques, "attendu": attendu,
                 "calcule": calculs[-1]["montant_mensuel_estime"] if calculs else None,
                 "outils": outils, "reponse": r.get("reponse"), "usage": r.get("usage")}
        lignes.append(ligne)
        etat = "OK   " if ligne["ok"] else "ÉCHEC"
        print(f"{etat} {cas['id']} {cas['langue']}  attendu {attendu}  calculé {ligne['calcule']}"
              + (f"  [{'; '.join(manques)}]" if manques else ""))

    ok = sum(l["ok"] for l in lignes)
    avec_calcul = [l for l in lignes if l["attendu"] is not None]
    resume = {
        "nb_cas": len(lignes), "cas_reussis": f"{ok}/{len(lignes)}",
        "extraction_exacte": f"{sum(l['calcule'] == l['attendu'] for l in avec_calcul)}/{len(avec_calcul)}",
        "prompt": str(agents.PROMPTS['situation']),
        "date": datetime.now().isoformat(timespec="minutes"),
    }
    print("\n--- Résumé ---")
    for k, v in resume.items():
        print(f"{k:20} {v}")
    base = Path("results/estimation") / f"{datetime.now():%Y%m%d-%H%M}_estimation_agent"
    base.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{base}.jsonl", "w", encoding="utf-8") as f:
        for l in lignes:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    Path(f"{base}_resume.json").write_text(json.dumps(resume, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRésultats : {base}.jsonl")


if __name__ == "__main__":
    main()