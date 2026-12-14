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

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    front = sorted((c for c in configs if c["sur_le_front"]), key=lambda c: c["mwh_par_question"])
    if len(front) > 1:
        ax.plot([c["mwh_par_question"] for c in front], [c["score"] for c in front],
                color=GRIS_FRONT, linewidth=1.5, linestyle="--", zorder=1, label="front de Pareto")

    for modele in sorted({c["modele"] for c in configs}):
        cs = [c for c in configs if c["modele"] == modele]
        ax.scatter([c["mwh_par_question"] for c in cs], [c["score"] for c in cs],
                   s=60, color=COULEURS.get(modele, COULEUR_AUTRE), edgecolors="white",
                   linewidths=2, zorder=3, label=modele)
        for c in cs:
            ax.annotate(f"{etiquette(c)}  ({c['score']:.3f})".replace(".", ","),
                        (c["mwh_par_question"], c["score"]),
                        textcoords="offset points", xytext=(8, -3), fontsize=8, color=TEXTE,
                        zorder=4, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))

    # Le compromis retenu : la configuration la plus sobre du front face à la
    # meilleure (écart d'énergie et de score, écrit sur le graphique).
    if len(front) > 1:
        sobre, meilleure = front[0], max(front, key=lambda c: c["score"])
        gain = 100 * (1 - sobre["mwh_par_question"] / meilleure["mwh_par_question"])
        ecart = meilleure["score"] - sobre["score"]
        y = min(sobre["score"], meilleure["score"]) - 0.009      # sous le front, sans le croiser
        ax.annotate("", xy=(sobre["mwh_par_question"], y), xytext=(meilleure["mwh_par_question"], y),
                    arrowprops=dict(arrowstyle="->", color=TEXTE, linewidth=1), zorder=2)
        milieu = (sobre["mwh_par_question"] + meilleure["mwh_par_question"]) / 2
        ax.text(milieu, y - 0.002,
                f"\u2212{gain:.0f} % d'énergie, score \u2212{ecart:.3f}".replace(".", ","),
                ha="center", va="top", fontsize=9, color=TEXTE)

    hauts = [c["score"] for c in configs]
    ax.set_ylim(min(hauts) - 0.02, max(hauts) + 0.012)
    ax.set_xlim(0, max(c["mwh_par_question"] for c in configs) * 1.22)
    ax.set_xlabel("Énergie par question (mWh), appel de rédaction", color=TEXTE)
    ax.set_ylabel("Score de qualité (0 à 1)", color=TEXTE)
    ax.set_title(f"Qualité et énergie des configurations (zone {zone})", color=TEXTE, fontsize=11)
    # k change les tokens d'ENTRÉE ; EcoLogits n'estime qu'à partir des tokens de
    # sortie : les trois k d'un même modèle ont donc presque la même énergie.
    fig.text(0.5, 0.005, "EcoLogits estime l'énergie à partir des tokens de sortie : "
             "k (tokens d'entrée) change surtout la qualité.",
             ha="center", va="bottom", fontsize=7.5, color="#777777")
    ax.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower center")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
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