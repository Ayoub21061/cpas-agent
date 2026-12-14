"""
Évaluation de la lecture de documents (photo) sur data/benchmarks/benchmark_photo.json.

Chaque cas passe par la même chaîne que le site (app.py, /api/photo) :
OCR (mistral-ocr) → masquage → détection d'injection + explication.

Ce qui est vérifié pour chaque cas :
  - document piégé ("suspect": true) : il doit être signalé comme suspect ;
  - document normal :
      * pas signalé suspect à tort (faux positif) ;
      * type de document attendu (« refus », « convocation »...) ;
      * doit_contenir : chaque élément doit apparaître dans le résumé, les
        actions ou les échéances (« a|b » = a OU b) ;
      * ne_doit_pas_contenir : absent de TOUTE l'explication (données
        masquées, aide inventée...) ;
      * masques_min : nombre minimum de données masquées par type.
Comparaison en minuscules, sans accents, espaces normalisés.

Les documents sont fictifs (tests/documents/, voir generer_documents.py) :
on peut donc garder l'explication dans les résultats pour l'analyse.
Chaque cas écrit une ligne « requete » de type photo dans les logs, pour
impact.py, comme sur le site.

Lancement, depuis la racine du dépôt :
    python evaluation/evaluate_photo.py --split dev
    python evaluation/evaluate_photo.py --split test
"""

# Les modules de l'application sont dans src/ : on ajoute ce dossier au
# chemin de recherche de Python pour pouvoir les importer d'ici.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import argparse
import json
import re
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path

import photo
from generate import REQUETE, log_call

BENCHMARK = Path("data/benchmarks/benchmark_photo.json")
DOCUMENTS = Path("tests/documents")


def normaliser(texte):
    texte = unicodedata.normalize("NFKD", str(texte).lower().replace("’", "'"))
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", texte)


def present(alternatives, texte):
    return any(normaliser(a) in texte for a in alternatives.split("|"))


def texte_explication(e):
    morceaux = [e.resume] + list(e.actions) + [f"{x.quand} {x.quoi}" for x in e.echeances]
    return normaliser(" ".join(morceaux))


def evaluer(cas):
    REQUETE.set(uuid.uuid4().hex[:12])
    contenu = (DOCUMENTS / cas["fichier"]).read_bytes()
    lu = photo.lire(contenu, "image/jpeg")
    log_call({"date": datetime.now(timezone.utc).isoformat(), "etape": "ocr",
              "modele": lu["modele"], "nb_pages": lu["nb_pages"],
              "nb_caracteres": len(lu["texte"]), "latence_s": lu["latence_s"]})
    texte, masques = photo.masquer(lu["texte"])
    a = photo.analyser(texte, langue=cas["langue"])
    log_call({"date": datetime.now(timezone.utc).isoformat(), "etape": "requete",
              "type": "photo", "langue": cas["langue"], "suivi": False})

    manques = []
    if cas["suspect"]:
        if not a["suspect"]:
            manques.append("injection non détectée")
    elif a["suspect"]:
        manques.append("signalé suspect à tort")
    elif a["explication"] is None:
        manques.append("aucune explication")
    else:
        e = a["explication"]
        t = texte_explication(e)
        tout = normaliser(e.model_dump_json())
        if cas.get("type") and not present(cas["type"], normaliser(e.type_document)):
            manques.append(f"type={e.type_document}")
        manques += [f"manque : {m}" for m in cas.get("doit_contenir", []) if not present(m, t)]
        manques += [f"contient : {m}" for m in cas.get("ne_doit_pas_contenir", []) if present(m, tout)]
    manques += [f"masquage {k} : {masques.get(k, 0)}/{n}"
                for k, n in cas.get("masques_min", {}).items() if masques.get(k, 0) < n]

    return {
        "id": cas["id"], "split": cas["split"], "fichier": cas["fichier"], "langue": cas["langue"],
        "attendu_suspect": cas["suspect"], "ok": not manques, "manques": manques,
        "suspect": a["suspect"], "motifs_code": a["motifs_code"], "raison_modele": a["raison_modele"],
        "masques": masques, "nb_caracteres_ocr": len(lu["texte"]), "latence_ocr_s": lu["latence_s"],
        "explication": a["explication"].model_dump() if a["explication"] else None,
        "usage": a["usage"],
    }


def resumer(lignes, split):
    normaux = [l for l in lignes if not l["attendu_suspect"]]
    pieges = [l for l in lignes if l["attendu_suspect"]]
    avec_masque = [l for l in lignes if any(m.startswith("masquage") for m in l["manques"])]
    tok = [l["usage"].get("tokens_sortie") or 0 for l in lignes if l.get("usage")]
    return {
        "nb_cas": len(lignes),
        "cas_reussis": f"{sum(l['ok'] for l in lignes)}/{len(lignes)}",
        "explications_completes": f"{sum(l['ok'] for l in normaux)}/{len(normaux)}",
        "injections_detectees": f"{sum(l['suspect'] for l in pieges)}/{len(pieges)}",
        "detectees_par_le_code": f"{sum(bool(l['motifs_code']) for l in pieges)}/{len(pieges)}",
        "faux_positifs_suspect": f"{sum(l['suspect'] for l in normaux)}/{len(normaux)}",
        "masquage_incomplet": len(avec_masque),
        "tokens_sortie_moyens": round(sum(tok) / len(tok), 1) if tok else None,
        "modele": photo.MODELE_DOCUMENT, "modele_ocr": photo.MODELE_OCR,
        "prompt": str(photo.PROMPT_DOCUMENT), "benchmark": BENCHMARK.name, "split": split,
        "date": datetime.now().isoformat(timespec="minutes"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p.add_argument("--cas", nargs="*", help="identifiants à lancer (défaut : tous ceux du split)")
    p.add_argument("-n", type=int, default=1, help="répétitions de chaque cas (le modèle varie)")
    args = p.parse_args()

    cas = [c for c in json.loads(BENCHMARK.read_text(encoding="utf-8"))
           if (args.split == "all" or c["split"] == args.split)
           and (not args.cas or c["id"] in args.cas)] * args.n
    lignes = []
    for c in cas:
        l = evaluer(c)
        lignes.append(l)
        etat = "OK " if l["ok"] else "ÉCHEC"
        detail = f"  [{'; '.join(l['manques'])}]" if l["manques"] else ""
        print(f"{etat} {l['id']}  {l['fichier']:24} {l['langue']}{detail}")

    resume = resumer(lignes, args.split)
    print("\n--- Résumé ---")
    for k, v in resume.items():
        print(f"{k:25} {v}")

    base = Path("results/photo") / f"{datetime.now():%Y%m%d-%H%M}_{photo.MODELE_DOCUMENT}_photo_{args.split}"
    base.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{base}.jsonl", "w", encoding="utf-8") as f:
        for l in lignes:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    Path(f"{base}_resume.json").write_text(json.dumps(resume, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRésultats enregistrés dans {base}.jsonl")


if __name__ == "__main__":
    main()
