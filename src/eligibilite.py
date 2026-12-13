"""
Estimation du revenu d'intégration sociale (RIS), sans LLM.

Le calcul suit la méthode officielle décrite dans Primabook (SPP Intégration
sociale, « Le calcul des ressources ») ; les montants sont lus dans
data/baremes_ris.json (un seul fichier à mettre à jour à chaque indexation).

    RI annuel = montant de la catégorie − (ressources annuelles − exonération de catégorie)
    (exonération de catégorie appliquée seulement si les ressources sont
    inférieures au montant de la catégorie ; RI mensuel = RI annuel / 12)

Ressources comptées :
  - revenus du demandeur : travail (moins l'exonération socioprofessionnelle
    éventuelle), allocations (chômage, mutuelle, pension...), autres revenus ;
  - capitaux mobiliers (épargne), par tranches ;
  - partenaire et débiteurs d'aliments majeurs qui vivent sous le même toit
    (parents, enfants majeurs...) : seulement la part de leurs revenus
    au-dessus du montant cohabitant (règle en vigueur depuis le 1/3/2026).
Ressources NON comptées (exonérées) : allocations familiales, pension
alimentaire pour les enfants, bourses d'études ; et les revenus des frères,
sœurs, colocataires, amis.

C'est une ESTIMATION : elle ne vérifie pas les conditions non financières
(âge, séjour, disposition au travail...), ne gère pas les biens immobiliers ni
le prorata d'un mois incomplet, et le CPAS peut décider autrement (équité,
cas particuliers). Le résultat le dit toujours.

Lancement, depuis la racine du dépôt (exemple) :
    python src/eligibilite.py --vit-avec seul --allocations 1350
"""
import argparse
import json
from datetime import date
from pathlib import Path

BAREMES_PATH = Path("data/baremes_ris.json")

VIT_AVEC = ("seul", "partenaire", "autres_adultes")
EXONERATIONS_ISP = ("aucune", "generale", "etudiant", "metier_en_penurie")
NOMS_CATEGORIES = {"cohabitant": "cohabitant (catégorie 1 : vous vivez avec d'autres adultes)",
                   "isole": "isolé (catégorie 2 : vous vivez seul)",
                   "famille_a_charge": "famille à charge (catégorie 3 : avec au moins un enfant mineur)"}

# Conditions non financières, traduites UNE FOIS par nous : le modèle ne les
# reformule plus (il avait écrit « titre de séjour valide », ce qui est faux :
# tous les titres de séjour n'ouvrent pas le droit). Autres langues : français,
# et l'agent les traduit dans sa réponse.
CONDITIONS = {
    "fr": [
        "résider en Belgique de manière habituelle et effective",
        "nationalité ou titre de séjour qui ouvre le droit au revenu d'intégration",
        "avoir 18 ans (ou y être assimilé : enfant à charge, enceinte, mineur émancipé)",
        "être disposé à travailler, sauf raisons de santé ou d'équité (par exemple des études)",
        "avoir demandé les autres aides auxquelles on a droit (chômage, pension alimentaire...)",
    ],
    "nl": [
        "gewoonlijk en daadwerkelijk in België verblijven",
        "een nationaliteit of verblijfsvergunning die recht geeft op het leefloon (revenu d'intégration)",
        "18 jaar zijn (of daarmee gelijkgesteld: kind ten laste, zwanger, ontvoogde minderjarige)",
        "bereid zijn om te werken, behalve om gezondheids- of billijkheidsredenen (bijvoorbeeld studies)",
        "de andere uitkeringen aangevraagd hebben waarop men recht heeft (werkloosheid, onderhoudsgeld...)",
    ],
    "en": [
        "live in Belgium on a habitual and actual basis",
        "have a nationality or residence permit that gives entitlement to the integration income (revenu d'intégration)",
        "be 18 (or treated as such: dependent child, pregnancy, emancipated minor)",
        "be willing to work, except for health or equity reasons (for example studies)",
        "have applied for the other benefits you are entitled to (unemployment, maintenance payments...)",
    ],
}
CONDITIONS_A_VERIFIER = CONDITIONS["fr"]
AVERTISSEMENTS = {
    "fr": "Estimation indicative : seule la décision du CPAS, après l'enquête sociale, fait foi.",
    "nl": "Indicatieve schatting: alleen de beslissing van het OCMW, na het sociaal onderzoek, telt.",
    "en": "Indicative estimate: only the decision of the CPAS, after the social enquiry, counts.",
}
LIMITES = [
    "les biens immobiliers (maison, terrain) ne sont pas pris en compte ici",
    "le CPAS peut, par équité, ne pas compter les revenus des parents ou enfants majeurs",
    "pour un mois incomplet, le CPAS calcule au prorata",
]


def eur(x):
    """Montant à la belge : 1 367,34 (espace insécable fine pour les milliers)."""
    return f"{x:,.2f}".replace(",", "\u202f").replace(".", ",")


def charger_baremes(chemin=BAREMES_PATH):
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)


def categorie(vit_avec, enfants_mineurs_a_charge):
    """Catégorie du RIS : famille à charge dès qu'il y a un enfant mineur
    non marié à charge ; sinon isolé si la personne vit seule, sinon cohabitant
    (y compris un couple sans enfant)."""
    if enfants_mineurs_a_charge > 0:
        return "famille_a_charge"
    return "isole" if vit_avec == "seul" else "cohabitant"


def revenu_capitaux(epargne, tranches):
    """Revenu annuel fictif des capitaux mobiliers (par tranches)."""
    total, bas = 0.0, 0.0
    for t in tranches:
        haut = t["jusqu_a"] if t["jusqu_a"] is not None else float("inf")
        if epargne > bas:
            total += (min(epargne, haut) - bas) * t["taux"]
        bas = haut
    return total


def estimer_ris(vit_avec="seul", enfants_mineurs_a_charge=0,
                revenus_travail=0.0, allocations=0.0, autres_revenus=0.0,
                revenus_exoneres=0.0, exoneration_isp="aucune", epargne=0.0,
                revenus_partenaire=0.0, revenus_parents_ou_enfants_majeurs=(),
                baremes=None, langue="fr"):
    """
    Tous les montants sont NETS et MENSUELS (sauf l'épargne : capital total).
    revenus_partenaire : 0 si le partenaire n'a pas de revenus ou reçoit
    lui-même le RIS. revenus_parents_ou_enfants_majeurs : un montant par
    personne qui vit sous le même toit.
    Renvoie un dict : montant estimé, catégorie, détail du calcul, conditions
    à vérifier, limites, date et sources des barèmes.
    """
    b = baremes or charger_baremes()
    if vit_avec not in VIT_AVEC:
        raise ValueError(f"vit_avec doit être l'un de {VIT_AVEC}")
    if exoneration_isp not in EXONERATIONS_ISP:
        raise ValueError(f"exoneration_isp doit être l'une de {EXONERATIONS_ISP}")
    montants = [revenus_travail, allocations, autres_revenus, revenus_exoneres,
                epargne, revenus_partenaire, *revenus_parents_ou_enfants_majeurs]
    if any(m is None or m < 0 for m in montants) or enfants_mineurs_a_charge < 0:
        raise ValueError("Les montants et le nombre d'enfants ne peuvent pas être négatifs.")
    if vit_avec != "partenaire" and revenus_partenaire:
        raise ValueError("revenus_partenaire seulement si la personne vit avec un partenaire.")

    cat = categorie(vit_avec, enfants_mineurs_a_charge)
    montant_annuel = b["montants_annuels"][cat]
    detail = [f"Catégorie : {NOMS_CATEGORIES[cat]}, montant maximum "
              f"{eur(montant_annuel / 12)} € par mois."]

    # 1. Revenus du demandeur (mensuels)
    exo_isp = 0.0 if exoneration_isp == "aucune" else b["exoneration_isp_mensuelle"][exoneration_isp]
    travail_compte = max(0.0, revenus_travail - exo_isp)
    if revenus_travail:
        texte = f"Vos revenus du travail : {eur(revenus_travail)} €"
        if exo_isp:
            texte += f", moins l'exonération socioprofessionnelle ({eur(exo_isp)} €) = {eur(travail_compte)} €"
        detail.append(texte + " par mois.")
    if allocations:
        detail.append(f"Vos allocations (chômage, mutuelle, pension...) : {eur(allocations)} € par mois, comptées en entier.")
    if autres_revenus:
        detail.append(f"Vos autres revenus : {eur(autres_revenus)} € par mois.")
    if revenus_exoneres:
        detail.append(f"Non comptés (allocations familiales, pension alimentaire des enfants, "
                      f"bourse d'études) : {eur(revenus_exoneres)} € par mois.")
    ressources = (travail_compte + allocations + autres_revenus) * 12

    # 2. Capitaux mobiliers
    if epargne:
        capitaux = revenu_capitaux(epargne, b["capitaux_mobiliers"]["tranches"])
        ressources += capitaux
        detail.append(f"Épargne de {eur(epargne)} € : revenu compté {eur(capitaux)} € par an "
                      f"(0 % jusqu'à 6 200 €, 6 % jusqu'à 12 500 €, 10 % au-delà).")

    # 3. Partenaire et débiteurs d'aliments majeurs cohabitants
    seuil = b["seuil_cohabitant_mensuel"]["montant"]
    cohabitants = ([("partenaire", revenus_partenaire)] if revenus_partenaire else []) + \
                  [("parent ou enfant majeur", r) for r in revenus_parents_ou_enfants_majeurs if r]
    for qui, r in cohabitants:
        part = max(0.0, r - seuil)
        ressources += part * 12
        detail.append(f"Revenus du {qui} : {eur(r)} € ; seule la part au-dessus de "
                      f"{eur(seuil)} € compte, soit {eur(part)} € par mois.")

    # 4. Exonération de catégorie et résultat
    exo_cat = b["exoneration_categorie_annuelle"][cat]
    if ressources >= montant_annuel:
        ri_annuel = 0.0
        detail.append(f"Ressources comptées : {eur(ressources)} € par an, au moins égales au "
                      f"montant de la catégorie ({eur(montant_annuel)} €) : pas de revenu d'intégration.")
    else:
        compte = max(0.0, ressources - exo_cat)
        ri_annuel = montant_annuel - compte
        detail.append(f"Ressources comptées : {eur(ressources)} € par an, moins l'exonération de "
                      f"{eur(exo_cat)} € = {eur(compte)} €.")
        detail.append(f"{eur(montant_annuel)} − {eur(compte)} = {eur(ri_annuel)} € par an.")

    mensuel = round(ri_annuel / 12, 2)
    return {
        "montant_mensuel_estime": mensuel,
        "montant_texte": f"{eur(mensuel)} €",
        "eligible_selon_ressources": mensuel > 0,
        "categorie": cat,
        "montant_maximum_mensuel": round(montant_annuel / 12, 2),
        "detail": detail,
        "conditions_a_verifier": CONDITIONS_A_VERIFIER,
        "limites": LIMITES,
        "baremes_du": b["valable_depuis"],
        "baremes_anciens": (date.today() - date.fromisoformat(b["valable_depuis"])).days > 365,
        "sources": b["sources"],
        "avertissement": "Estimation indicative : seule la décision du CPAS, après l'enquête sociale, fait foi.",
        "conditions_a_verifier": CONDITIONS.get(langue, CONDITIONS["fr"]),
        "conditions_traduites": langue in CONDITIONS,
        "langue_conditions": langue if langue in CONDITIONS else "fr",
        "avertissement": AVERTISSEMENTS.get(langue, AVERTISSEMENTS["fr"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--vit-avec", choices=VIT_AVEC, default="seul")
    p.add_argument("--enfants", type=int, default=0)
    p.add_argument("--travail", type=float, default=0)
    p.add_argument("--allocations", type=float, default=0)
    p.add_argument("--autres", type=float, default=0)
    p.add_argument("--exoneres", type=float, default=0)
    p.add_argument("--exoneration-isp", choices=EXONERATIONS_ISP, default="aucune")
    p.add_argument("--epargne", type=float, default=0)
    p.add_argument("--partenaire", type=float, default=0)
    p.add_argument("--parents-enfants-majeurs", type=float, nargs="*", default=[])
    a = p.parse_args()
    r = estimer_ris(a.vit_avec, a.enfants, a.travail, a.allocations, a.autres, a.exoneres,
                    a.exoneration_isp, a.epargne, a.partenaire, a.parents_enfants_majeurs)
    print("\n".join(r["detail"]))
    print(f"\n=> Montant estimé : {r['montant_texte']} par mois "
          f"(barèmes du {r['baremes_du']})")
    print(r["avertissement"])