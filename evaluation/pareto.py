"""
Front de Pareto qualité / énergie des configurations de la chaîne RAG.

Entrée : un fichier produit par reduction.py (mêmes questions, même zone),
qui donne pour chaque configuration la qualité (evaluate.py) et l'énergie
moyenne par question de l'appel de rédaction (EcoLogits).

Score de qualité (0 à 1) : moyenne de 4 métriques d'evaluate.py, toutes
« plus haut = mieux » :
    exactitude_decision, hit_at_k, precision_citations, couverture_faits
Une configuration est sur le front si aucune autre n'est à la fois moins
gourmande (mWh par question) et au moins aussi bonne (score).

Sorties :
    results/impact/<date>_pareto_<zone>.png   le graphique (pour le rapport)
    results/impact/<date>_pareto_<zone>.json  le tableau, avec « sur_le_front »

Lancement, depuis la racine du dépôt :
    python evaluation/pareto.py results/impact/<date>_reduction_FRA.json

matplotlib sert seulement à l'analyse : il n'est pas dans requirements.txt
(image Docker plus légère). Installation locale : pip install matplotlib
"""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

METRIQUES = ["exactitude_decision", "hit_at_k", "precision_citations", "couverture_faits"]

# Une couleur par modèle, toujours dans le même ordre (le modèle garde sa
# couleur même si une configuration manque).
COULEURS = {"ministral-3b-latest": "#257de0", "mistral-small-latest": "#f47230"}
COULEUR_AUTRE = "#00b894"
GRIS_FRONT = "#9c9c9c"
TEXTE = "#333333"


def score(c):
    return round(sum(c[m] for m in METRIQUES) / len(METRIQUES), 3)


def etiquette(c):
    k = re.search(r"_k(\d+)", c["fichier"])
    return f"k={k.group(1)}" if k else c["fichier"]


def sur_le_front(configs):
    """Non dominée : aucune autre n'a mWh <= et score >=, avec au moins une inégalité stricte."""
    for c in configs:
        c["sur_le_front"] = not any(
            o is not c
            and o["mwh_par_question"] <= c["mwh_par_question"]
            and o["score"] >= c["score"]
            and (o["mwh_par_question"] < c["mwh_par_question"] or o["score"] > c["score"])
            for o in configs)


def tracer(configs, zone, sortie):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    front = sorted((c for c in configs if c["sur_le_front"]), key=lambda c: c["mwh_par_question"])
    if len(front) > 1:
        ax.plot([c["mwh_par_question"] for c in front], [c["score"] for c in front],
                color=GRIS_FRONT, linewidth=2, linestyle="--", zorder=1, label="front de Pareto")

    for modele in sorted({c["modele"] for c in configs}):
        cs = [c for c in configs if c["modele"] == modele]
        ax.scatter([c["mwh_par_question"] for c in cs], [c["score"] for c in cs],
                   s=70, color=COULEURS.get(modele, COULEUR_AUTRE), edgecolors="white",
                   linewidths=2, zorder=2, label=modele)
        for c in cs:
            ax.annotate(etiquette(c), (c["mwh_par_question"], c["score"]),
                        textcoords="offset points", xytext=(7, 5), fontsize=8, color=TEXTE)

    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter
    lisible = FuncFormatter(lambda v, _: f"{v:g}")          # 3, 4, 10, 20 au lieu de 3×10⁰
    ax.xaxis.set_major_formatter(lisible)
    ax.xaxis.set_minor_formatter(lisible)
    ax.tick_params(axis="x", which="minor", labelsize=7)
    ax.set_xlabel("Énergie par question (mWh, échelle log) — appel de rédaction", color=TEXTE)
    ax.set_ylabel("Score de qualité (0 à 1)", color=TEXTE)
    ax.set_title(f"Qualité et énergie des configurations (zone {zone})", color=TEXTE, fontsize=11)
    ax.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="center left")
    fig.tight_layout()
    fig.savefig(sortie)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reduction", type=Path, help="fichier results/impact/<date>_reduction_<zone>.json")
    args = p.parse_args()

    donnees = json.loads(args.reduction.read_text(encoding="utf-8"))
    zone = donnees.get("zone") or "monde"
    configs = donnees["configurations"]
    for c in configs:
        c["score"] = score(c)
    sur_le_front(configs)
    configs.sort(key=lambda c: c["mwh_par_question"])

    print(f"{'configuration':32} {'score':>6} {'mWh/q':>8} {'mgCO2e/q':>9} {'latence':>8}  front")
    for c in configs:
        print(f"{c['modele'] + ' ' + etiquette(c):32} {c['score']:6.3f} {c['mwh_par_question']:8.2f} "
              f"{c['mgco2e_par_question']:9.3f} {c['latence_moyenne_s']:7.2f}s  "
              f"{'oui' if c['sur_le_front'] else 'non'}")

    base = Path("results/impact") / f"{datetime.now():%Y%m%d-%H%M}_pareto_{zone}"
    base.parent.mkdir(parents=True, exist_ok=True)
    base.with_suffix(".json").write_text(json.dumps({
        "source": args.reduction.name, "zone": zone, "perimetre": donnees.get("perimetre"),
        "score": "moyenne de " + ", ".join(METRIQUES), "configurations": configs,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    tracer(configs, zone, base.with_suffix(".png"))
    print(f"\nRésultats : {base}.json et {base}.png")


if __name__ == "__main__":
    main()