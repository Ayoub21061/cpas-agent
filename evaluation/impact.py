"""
Impact environnemental et coût des appels au LLM, estimés APRÈS COUP à partir
de logs/llm_calls.jsonl.

Méthode : EcoLogits (estimation, pas mesure). Pour chaque appel, l'énergie et
les émissions sont estimées à partir du modèle (nombre de paramètres), du nombre
de tokens de SORTIE et de la latence, avec une fourchette (min-max).

Périmètre :
  - inclus : inférence des modèles de texte (Ministral 3B, mistral-small)
  - non estimé : OCR (mistral-ocr) et embeddings (mistral-embed), inconnus
    d'EcoLogits ; les embeddings des questions ne sont pas journalisés
  - exclu : entraînement des modèles, serveur web, terminal de l'utilisateur

Lancement, depuis la racine du dépôt :
    python evaluation/impact.py                       # tous les appels
    python evaluation/impact.py --depuis 2026-12-10   # seulement depuis cette date
    python evaluation/impact.py --zone FRA            # mix électrique imposé
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from ecologits.tracers.utils import llm_impacts

LOG = Path("logs/llm_calls.jsonl")
RESULTS = Path("results/impact")

# Prix publiés par Mistral (docs.mistral.ai, consultés le 11/12/2026),
# par million de tokens : (entrée, sortie, devise). Devises telles que publiées.
PRIX = {
    "ministral-3b-latest": (0.10, 0.10, "USD"),
    "mistral-small-latest": (0.12, 0.50, "EUR"),
}
PRIX_OCR_PAR_PAGE = (4 / 1000, "USD")


def intervalle(impact):
    """Valeur EcoLogits : un nombre ou une fourchette (RangeValue) -> (min, max)."""
    v = impact.value
    return (v.min, v.max) if hasattr(v, "min") else (v, v)


def estimer(appel, zone):
    """Énergie (Wh) et émissions (gCO2e) d'un appel, ou None si non estimable."""
    if not appel.get("tokens_sortie") or not appel.get("latence_s"):
        return None
    i = llm_impacts("mistralai", appel["modele"], int(appel["tokens_sortie"]),
                    float(appel["latence_s"]), zone)
    if i is None or i.energy is None:
        return None
    # EcoLogits donne l'énergie en kWh et le GWP en kgCO2eq : on convertit.
    assert i.energy.unit == "kWh" and i.gwp.unit == "kgCO2eq", (i.energy.unit, i.gwp.unit)
    e_min, e_max = intervalle(i.energy)
    g_min, g_max = intervalle(i.gwp)
    return {"wh": (e_min * 1000, e_max * 1000), "gco2e": (g_min * 1000, g_max * 1000)}

# OCR : modèle non publié, inconnu d'EcoLogits. Estimation par MODÈLES DE
# SUBSTITUTION : même nombre de tokens générés (≈ caractères / 4) et même
# latence, pour trois tailles de modèle connues -> fourchette basse-haute.
SUBSTITUTS_OCR = ("ministral-3b-latest", "mistral-small-latest", "mistral-large-latest")


def estimer_ocr(appel, zone):
    tokens = int((appel.get("nb_caracteres") or 1000) / 4)   # 1000 car. si inconnu (anciens logs)
    resultats = []
    for modele in SUBSTITUTS_OCR:
        r = estimer({"modele": modele, "tokens_sortie": tokens,
                     "latence_s": appel.get("latence_s")}, zone)
        if r:
            resultats.append(r)
    if not resultats:
        return None
    centre = resultats[len(resultats) // 2]     # mistral-small si les 3 sont connus
    return {"wh": (min(r["wh"][0] for r in resultats), max(r["wh"][1] for r in resultats)),
            "gco2e": (min(r["gco2e"][0] for r in resultats), max(r["gco2e"][1] for r in resultats)),
            "wh_central": centre["wh"][0], "gco2e_central": centre["gco2e"][0],
            "substitution": True}


def cout(appel):
    """Coût d'un appel, ou None si le prix du modèle n'est pas connu."""
    if appel.get("etape") == "ocr":
        prix, devise = PRIX_OCR_PAR_PAGE
        return (appel.get("nb_pages") or 1) * prix, devise
    if appel.get("modele") not in PRIX:
        return None
    p_in, p_out, devise = PRIX[appel["modele"]]
    return ((appel.get("tokens_entree") or 0) * p_in
            + (appel.get("tokens_sortie") or 0) * p_out) / 1e6, devise


def moyenne(valeurs):
    v = [x for x in valeurs if x is not None]
    return sum(v) / len(v) if v else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--depuis", help="date AAAA-MM-JJ : appels à partir de cette date")
    parser.add_argument("--zone", default=None,
                        help="mix électrique (code ISO3, ex. FRA, WOR) ; défaut : celui d'EcoLogits")
    args = parser.parse_args()

    appels = [json.loads(l) for l in open(LOG, encoding="utf-8")]
    if args.depuis:
        appels = [a for a in appels if a.get("date", "") >= args.depuis]

    # Regroupement par étape et par modèle
    groupes = defaultdict(list)
    for a in appels:
        if a.get("etape") == "requete":
            continue
        groupes[(a.get("etape", "?"), a.get("modele") or "?")].append(a)

    lignes = []
    for (etape, modele), ls in sorted(groupes.items()):
        impacts = [estimer_ocr(a, args.zone) if etape == "ocr" else estimer(a, args.zone) for a in ls]
        estimes = [x for x in impacts if x]
        couts = [cout(a) for a in ls]
        devise = next((c[1] for c in couts if c), None)
        lignes.append({
            "etape": etape, "modele": modele, "nb_appels": len(ls),
            "nb_estimes": len(estimes),
            "tokens_entree": moyenne([a.get("tokens_entree") for a in ls]),
            "tokens_sortie": moyenne([a.get("tokens_sortie") for a in ls]),
            "latence_s": moyenne([a.get("latence_s") for a in ls]),
            "wh_min": moyenne([x["wh"][0] for x in estimes]),
            "wh_max": moyenne([x["wh"][1] for x in estimes]),
            "gco2e_min": moyenne([x["gco2e"][0] for x in estimes]),
            "gco2e_max": moyenne([x["gco2e"][1] for x in estimes]),
            "cout_moyen": moyenne([c[0] for c in couts if c]),
            "devise": devise,
        })

    # Affichage : moyennes PAR APPEL
    f = lambda x, n=2: "–" if x is None else f"{x:.{n}f}"
    print(f"{'étape':20} {'modèle':22} {'appels':>6} {'tok in':>7} {'tok out':>7} "
          f"{'lat s':>6} {'Wh (min–max)':>16} {'gCO2e (min–max)':>18} {'coût':>12}")
    for l in lignes:
        print(f"{l['etape'][:20]:20} {l['modele'][:22]:22} {l['nb_appels']:>6} "
              f"{f(l['tokens_entree'],0):>7} {f(l['tokens_sortie'],0):>7} {f(l['latence_s']):>6} "
              f"{f(l['wh_min'],3)+'–'+f(l['wh_max'],3):>16} "
              f"{f(l['gco2e_min'],3)+'–'+f(l['gco2e_max'],3):>18} "
              f"{f(l['cout_moyen'],6):>8} {l['devise'] or '':>3}")
    

    # Par requête (identifiant posé par app.py), puis moyenne par type de requête
    requetes = defaultdict(list)
    for a in appels:
        if a.get("requete"):
            requetes[a["requete"]].append(a)

    par_type = defaultdict(list)
    for ls in requetes.values():
        fin = next((a for a in ls if a.get("etape") == "requete"), None)
        if fin is None:
            continue                       # requête interrompue par une erreur
        type_ = fin["type"]
        if type_ in ("questions", "situation", "lettre"):
            type_ += " (fr)" if fin.get("langue") == "fr" else " (autre langue)"
        tot = {"appels": 0, "wh": 0.0, "gco2e": 0.0, "eur": 0.0, "usd": 0.0, "non_estimes": 0}
        for a in ls:
            if a.get("etape") == "requete":
                continue
            if a.get("tokens_sortie") or a.get("etape") == "ocr":
                tot["appels"] += 1
            imp = estimer_ocr(a, args.zone) if a.get("etape") == "ocr" else estimer(a, args.zone)
            if imp:
                if imp.get("substitution"):
                    tot["wh"] += imp["wh_central"]
                    tot["gco2e"] += imp["gco2e_central"]
                    tot["non_estimes"] += 1      # compté par substitution
                else:
                    tot["wh"] += imp["wh"][0]
                    tot["gco2e"] += imp["gco2e"][0]
            elif a.get("etape") == "ocr":
                tot["non_estimes"] += 1
            c = cout(a)
            if c:
                tot["eur" if c[1] == "EUR" else "usd"] += c[0]
        par_type[type_].append(tot)

    lignes_type = []
    print(f"\n{'type de requête':28} {'n':>3} {'appels':>7} {'mWh':>8} {'mgCO2e':>8} {'€':>9} {'$':>9}  non estimé")
    for t, ls in sorted(par_type.items(), key=lambda x: -moyenne([r["wh"] for r in x[1]])):
        m = {k: moyenne([r[k] for r in ls]) for k in ("appels", "wh", "gco2e", "eur", "usd")}
        lignes_type.append({"type": t, "nb_requetes": len(ls), **m,
                            "ocr_non_estime": sum(r["non_estimes"] for r in ls)})
        print(f"{t:28} {len(ls):>3} {m['appels']:>7.1f} {m['wh']*1000:>8.2f} {m['gco2e']*1000:>8.2f} "
              f"{m['eur']:>9.6f} {m['usd']:>9.6f}  {'OCR' if any(r['non_estimes'] for r in ls) else ''}")

    # Export sans aucune question ni texte de document : seulement des moyennes
    RESULTS.mkdir(parents=True, exist_ok=True)
    sortie = RESULTS / f"{datetime.now():%Y%m%d-%H%M}_impact_par_etape_{args.zone or 'defaut'}.json"
    sortie.write_text(json.dumps({
        "methode": "EcoLogits (estimation a posteriori), par appel",
        "ecologits_zone": args.zone or "défaut EcoLogits",
        "depuis": args.depuis, "prix": PRIX, "prix_ocr_par_page": PRIX_OCR_PAR_PAGE,
        "lignes": lignes,
        "par_type_de_requete": lignes_type,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRésumé enregistré dans {sortie} (aucune question incluse)")
