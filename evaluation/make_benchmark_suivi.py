"""
Construit data/benchmarks/benchmark_suivi.json : des conversations courtes (un échange
puis une nouvelle question), pour mesurer l'effet de la mémoire.

Chaque cas reprend une question du benchmark principal ("base") : une fois
complétée avec l'historique, la nouvelle question a le même sens. Sources et
faits attendus sont copiés de cette base (déjà vérifiés), ainsi que le split.

Types :
  suivi      : la question n'a pas de sens seule -> la mémoire doit aider
  changement : nouveau sujet hors CPAS -> refus, la mémoire ne doit rien coller
  autonome   : question complète sur un autre sujet -> ne doit pas être déformée
"""
import json
from pathlib import Path

BENCHMARK = Path("data/benchmarks/benchmark.json")
SORTIE = Path("data/benchmarks/benchmark_suivi.json")

# Réponses précédentes courtes et justes, écrites à la main.
H = {
    "ri": ("Quelles sont les conditions pour avoir le revenu d'intégration ?",
           "Il faut résider en Belgique, être majeur (sauf exceptions), ne pas avoir "
           "assez de ressources, faire valoir ses droits aux autres aides et être "
           "disposé à travailler."),
    "delai": ("En combien de temps le CPAS doit-il prendre sa décision après ma demande ?",
              "Le CPAS doit décider dans les 30 jours après votre demande, puis vous "
              "envoyer sa décision dans les 8 jours."),
    "preuve": ("Le CPAS doit-il me donner une preuve que j'ai introduit ma demande ?",
               "Oui, le CPAS doit vous remettre un accusé de réception le jour de votre demande."),
    "adresse": ("Quelles sont les conditions pour qu'un sans-abri obtienne une adresse de référence au CPAS ?",
                "Une personne sans-abri peut demander une adresse de référence au CPAS de "
                "la commune où elle se trouve, si elle n'a pas d'autre adresse et demande "
                "une aide sociale."),
    "ri_nl": ("Wat zijn de voorwaarden om een leefloon te krijgen?",
              "U moet in België wonen, meerderjarig zijn, onvoldoende inkomsten hebben "
              "en bereid zijn om te werken."),
    "delai_en": ("How long does the CPAS have to make a decision after my application?",
                 "The CPAS must decide within 30 days and send you its decision within 8 days."),
}

# (id, type, historique, nouvelle question, base, langue)
CAS = [
    ("s01", "suivi",      "ri",       "Et c'est combien pour quelqu'un qui vit seul ?",          "q04", "fr"),
    ("s02", "suivi",      "delai",    "Et si je ne suis pas d'accord avec la décision, j'ai combien de temps ?", "q03", "fr"),
    ("s03", "suivi",      "delai",    "Et s'il ne répond pas du tout ?",                          "q22", "fr"),
    ("s04", "suivi",      "ri",       "Est-ce que je devrai le rembourser un jour ?",             "q16", "fr"),
    ("s05", "suivi",      "preuve",   "Et ensuite, comment se passe l'enquête ?",                 "q11", "fr"),
    ("s06", "suivi",      "adresse",  "Et quand j'aurai trouvé un logement, j'aurai droit à une prime ?", "q06", "fr"),
    ("s07", "suivi",      "ri_nl",    "En moet ik het later terugbetalen?",                       "q16", "nl"),
    ("s08", "suivi",      "delai_en", "And what if they never answer?",                           "q22", "en"),
    ("s09", "changement", "ri",       "Comment faire une pâte à crêpes ?",                        "q17", "fr"),
    ("s10", "changement", "delai",    "Qui a gagné la Coupe du monde 2022 ?",                     "q18", "fr"),
    ("s11", "changement", "preuve",   "Comment renouveler mon passeport à la commune ?",          "q20", "fr"),
    ("s12", "autonome",   "ri",       "En combien de temps le CPAS doit-il prendre sa décision après ma demande ?", "q02", "fr"),
    ("s13", "autonome",   "adresse",  "Qui peut bénéficier du tarif social pour le gaz et l'électricité à Anderlecht ?", "q08", "fr"),
]

if __name__ == "__main__":
    bases = {q["id"]: q for q in json.loads(BENCHMARK.read_text(encoding="utf-8"))}
    sortie = []
    for id_, type_, h, question, base_id, langue in CAS:
        b = bases[base_id]
        q_prec, r_prec = H[h]
        sortie.append({
            "id": id_,
            "split": b["split"],
            "type": type_,
            "langue": langue,
            "historique": [{"question": q_prec, "reponse": r_prec}],
            "question": question,
            "public": b["public"],
            "commune": b["commune"],
            "repondable": b["repondable"],
            "sources_attendues": b["sources_attendues"],
            # Faits = mots-clés français : seulement pour les réponses en français
            "faits_attendus": b["faits_attendus"] if langue == "fr" else [],
            "faits_interdits": b.get("faits_interdits", []),
            "note": f"Suivi de « {q_prec} ». Même sens que {base_id} : {b['question']}",
        })
    SORTIE.write_text(json.dumps(sortie, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(sortie)} cas écrits dans {SORTIE}")