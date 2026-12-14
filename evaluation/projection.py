"""
Projection de l'empreinte sur un an, et réduction R2 (garde-fous sans LLM).
Les HYPOTHÈSES d'usage sont en tête de fichier : à justifier dans le rapport.

Lancement, avec les deux résumés d'impact.py (même période, deux mix électriques) :
    python evaluation/projection.py results/impact/..._impact_par_etape_FRA.json results/impact/..._impact_par_etape_WOR.json
"""
import argparse
import json
from pathlib import Path

# Bénéficiaires du RIS en Région bruxelloise au 1/1/2025 (baromètre social).
# Population de base : sous-estime les demandeurs non encore aidés et les
# travailleurs sociaux, qui pourraient aussi utiliser l'agent.
BENEFICIAIRES = 47_304
SCENARIOS = {                         # part d'utilisateurs, requêtes par mois
    "bas": (0.05, 2),
    "central": (0.20, 4),
    "haut": (0.50, 8),
}
# Répartition des requêtes par type (hypothèse ; total = 1)
MIX = {
    "questions (fr)": 0.35, "questions (autre langue)": 0.15,
    "situation (fr)": 0.12, "situation (autre langue)": 0.05,
    "lettre (fr)": 0.05, "photo": 0.15, "hors_sujet": 0.10, "urgence": 0.03,
}
# Type utilisé quand un type n'a pas encore été mesuré
SUBSTITUT = "situation (fr)"
TYPES_AGENTS = [t for t in MIX if t.split(" ")[0] in ("questions", "situation", "lettre")]


def charger(chemin):
    d = json.loads(Path(chemin).read_text(encoding="utf-8"))
    return {l["type"]: l for l in d["par_type_de_requete"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fra", type=Path)
    parser.add_argument("wor", type=Path)
    args = parser.parse_args()
    fra, wor = charger(args.fra), charger(args.wor)
    assert abs(sum(MIX.values()) - 1) < 1e-9, "MIX doit totaliser 1"

    manquants = [t for t in MIX if t not in fra]
    if manquants:
        print(f"ATTENTION : types non mesurés, remplacés par « {SUBSTITUT} » : {manquants}\n")
    val = lambda d, t, k: (d.get(t) or d[SUBSTITUT])[k]

    # Empreinte moyenne d'une requête, pondérée par le mix
    wh = sum(p * val(fra, t, "wh") for t, p in MIX.items())
    g_fra = sum(p * val(fra, t, "gco2e") for t, p in MIX.items())
    g_wor = sum(p * val(wor, t, "gco2e") for t, p in MIX.items())

    # R2 : si hors sujet et urgences passaient par un agent (coût moyen d'une requête d'agent)
    poids = sum(MIX[t] for t in TYPES_AGENTS)
    wh_agent = sum(MIX[t] * val(fra, t, "wh") for t in TYPES_AGENTS) / poids
    wh_sans_garde_fous = wh + MIX["hors_sujet"] * (wh_agent - val(fra, "hors_sujet", "wh")) \
                            + MIX["urgence"] * (wh_agent - val(fra, "urgence", "wh"))

    print(f"Requête moyenne : {wh*1000:.1f} mWh, {g_fra*1000:.2f}–{g_wor*1000:.2f} mgCO2e (France–monde)")
    print(f"R2 garde-fous : sans eux, {wh_sans_garde_fous*1000:.1f} mWh par requête "
          f"(+{100*(wh_sans_garde_fous/wh-1):.0f} %)\n")

    print(f"{'scénario':8} {'requêtes/an':>12} {'kWh/an':>8} {'kgCO2e/an (France–monde)':>26}")
    sortie = {"hypotheses": {"beneficiaires": BENEFICIAIRES, "scenarios": SCENARIOS, "mix": MIX,
                             "types_substitues": manquants},
              "requete_moyenne": {"wh": wh, "gco2e_fra": g_fra, "gco2e_wor": g_wor,
                                  "wh_sans_garde_fous": wh_sans_garde_fous}, "scenarios": {}}
    for nom, (part, par_mois) in SCENARIOS.items():
        n = BENEFICIAIRES * part * par_mois * 12
        r = {"requetes": n, "kwh": n * wh / 1000, "kgco2e_fra": n * g_fra / 1000,
             "kgco2e_wor": n * g_wor / 1000}
        sortie["scenarios"][nom] = r
        print(f"{nom:8} {n:>12,.0f} {r['kwh']:>8.1f} {r['kgco2e_fra']:>12.2f} – {r['kgco2e_wor']:.2f}")

    chemin = Path("results/impact") / "projection_annuelle.json"
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(sortie, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nEnregistré dans {chemin}")
