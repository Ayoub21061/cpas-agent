"""
Compare des configurations évaluées sur le même benchmark : qualité (résumé
d'evaluate.py) et empreinte moyenne PAR QUESTION de l'appel de rédaction
(EcoLogits, mêmes hypothèses que impact.py). Sert au tableau des réductions
et au front de Pareto (score / gCO2e).

Lancement, depuis la racine du dépôt :
    python evaluation/reduction.py results/rag/A.jsonl results/rag/B.jsonl [--zone FRA]
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from impact import cout, estimer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fichiers", nargs="+", type=Path)
    parser.add_argument("--zone", default=None)
    args = parser.parse_args()

    lignes = []
    for f in args.fichiers:
        cas = [json.loads(l) for l in open(f, encoding="utf-8")]
        resume = json.loads(Path(str(f).replace(".jsonl", "_resume.json")).read_text(encoding="utf-8"))
        n = len(cas)
        wh = gco2e = argent = 0.0
        for c in cas:                       # question refusée sans appel : 0
            u = c.get("usage")
            if not u:
                continue
            imp = estimer(u, args.zone)
            if imp:
                wh += imp["wh"][0]
                gco2e += imp["gco2e"][0]
            prix = cout(u)
            if prix:
                argent += prix[0]
        lignes.append({
            "fichier": f.name, "modele": resume.get("modele"), "nb_questions": n,
            "exactitude_decision": resume.get("exactitude_decision"),
            "hit_at_k": resume.get("hit_at_k"),
            "precision_citations": resume.get("precision_citations"),
            "couverture_faits": resume.get("couverture_faits"),
            "latence_moyenne_s": resume.get("latence_moyenne_s"),
            "mwh_par_question": 1000 * wh / n,
            "mgco2e_par_question": 1000 * gco2e / n,
            "cout_par_question": argent / n,
        })

    print(f"{'modèle':22} {'décision':>8} {'hit':>5} {'précision':>9} {'faits':>6} "
          f"{'lat s':>6} {'mWh/q':>7} {'mgCO2e/q':>9} {'coût/q':>10}")
    for l in lignes:
        print(f"{l['modele']:22} {l['exactitude_decision']:>8} {l['hit_at_k']:>5} "
              f"{l['precision_citations']:>9} {l['couverture_faits']:>6} {l['latence_moyenne_s']:>6} "
              f"{l['mwh_par_question']:>7.2f} {l['mgco2e_par_question']:>9.3f} {l['cout_par_question']:>10.7f}")

    sortie = Path("results/impact") / f"{datetime.now():%Y%m%d-%H%M}_reduction_{args.zone or 'defaut'}.json"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps({"zone": args.zone or "défaut EcoLogits",
                                  "perimetre": "appel de rédaction seulement (generate)",
                                  "configurations": lignes}, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print(f"\nEnregistré dans {sortie}")
