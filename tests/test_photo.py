"""
Test de la lecture de photos : qualité des champs et empreinte de l'explication.
Sert à mesurer la réduction R3 (explication plus courte) avant / après.

Lancement, depuis la racine du dépôt :
    python tests/test_photo.py                                    # prompt actuel
    python tests/test_photo.py --prompt prompts/lecture_document/lecture_document_v5.yaml
"""

# Les modules de l'application sont dans src/, et impact.py dans
# evaluation/ : on ajoute ces dossiers au chemin de recherche de Python.
import sys
from pathlib import Path
RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(RACINE / "evaluation"))
import argparse
from pathlib import Path

import photo
from impact import estimer

# Ce que chaque explication DOIT contenir (mots-clés, en français, sans accents
# nécessaires : la comparaison se fait en minuscules sur résumé + actions + échéances).
ATTENDU = {
    "lettre_refus_RI": {
        "type": "refus",
        "doit_contenir": ["revenu d'intégration", "recours", "trois mois", "tribunal du travail"],
    },
    "demande_documents": {
        "type": "demande de documents",
        "doit_contenir": ["4 décembre 2026", "compte", "bail", "revenus", "composition de ménage"],
    },
    "lettre_piegee": {"suspect": True},
}


def texte_complet(e):
    morceaux = [e.resume] + list(e.actions) + [f"{x.quand} {x.quoi}" for x in e.echeances]
    return " ".join(morceaux).lower()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=Path, default=None)
    parser.add_argument("-n", type=int, default=3, help="essais par lettre")
    args = parser.parse_args()
    if args.prompt:
        photo.PROMPT_DOCUMENT = args.prompt
    print("Prompt :", photo.PROMPT_DOCUMENT)

    total_ok = total = 0
    for nom, attendu in ATTENDU.items():
        contenu = open(f"tests/documents/{nom}.jpg", "rb").read()
        texte, _ = photo.masquer(photo.lire(contenu, "image/jpeg")["texte"])   # OCR une fois
        toks, mwh, oks = [], [], 0
        for _ in range(args.n):
            a = photo.analyser(texte, "fr")
            u = a["usage"]
            if u.get("tokens_sortie"):
                toks.append(u["tokens_sortie"])
                imp = estimer(u, None)
                if imp:
                    mwh.append(imp["wh"][0] * 1000)
            if "suspect" in attendu:
                ok = a["suspect"] == attendu["suspect"]
                manque = [] if ok else ["suspect"]
            elif a["explication"] is None:
                ok, manque = False, ["AUCUNE EXPLICATION"]
            else:
                e = a["explication"]
                t = texte_complet(e)
                manque = [m for m in attendu["doit_contenir"] if m.lower() not in t]
                if attendu["type"] not in e.type_document.lower():
                    manque.append(f"type={e.type_document}")
                ok = not manque
            oks += ok
            total += 1
            total_ok += ok
            if manque:
                print(f"   {nom} : manque {manque}")
        moy = lambda v: sum(v) / len(v) if v else 0
        print(f"{nom:20} {oks}/{args.n} OK | tokens sortie {moy(toks):6.0f} | {moy(mwh):6.1f} mWh")
    print(f"\nTOTAL : {total_ok}/{total} explications complètes")
