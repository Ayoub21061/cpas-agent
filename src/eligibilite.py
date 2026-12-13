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
# Tout le texte affiché à la personne, traduit UNE FOIS par nous (fr, nl, en).
# Les chiffres sont insérés par le code ; le modèle ne réécrit rien. Autres
# langues : français (le cadre le signale, l'agent traduit les conditions).
TEXTES = {
    "fr": {
        "categories": {"cohabitant": "cohabitant (catégorie 1 : vous vivez avec d'autres adultes)",
                       "isole": "isolé (catégorie 2 : vous vivez seul)",
                       "famille_a_charge": "famille à charge (catégorie 3 : avec au moins un enfant mineur)"},
        "categorie": "Catégorie : {nom}, montant maximum {max} € par mois.",
        "travail": "Vos revenus du travail : {v} € par mois.",
        "travail_exo": "Vos revenus du travail : {v} €, moins l'exonération socioprofessionnelle ({exo} €) = {reste} € par mois.",
        "allocations": "Vos allocations (chômage, mutuelle, pension...) : {v} € par mois, comptées en entier.",
        "autres": "Vos autres revenus : {v} € par mois.",
        "exoneres": "Non comptés (allocations familiales, pension alimentaire des enfants, bourse d'études) : {v} € par mois.",
        "epargne": "Épargne de {v} € : revenu compté {c} € par an (0 % jusqu'à 6 200 €, 6 % jusqu'à 12 500 €, 10 % au-delà).",
        "partenaire": "partenaire",
        "parent": "parent ou enfant majeur",
        "cohabitant": "Revenus du {qui} : {v} € ; seule la part au-dessus de {seuil} € compte, soit {part} € par mois.",
        "trop": "Ressources comptées : {r} € par an, au moins égales au montant de la catégorie ({max} €) : pas de revenu d'intégration.",
        "ressources": "Ressources comptées : {r} € par an, moins l'exonération de {exo} € = {c} €.",
        "calcul": "{max} − {c} = {ri} € par an.",
        "partenaire_zero": "Revenus du partenaire : 0,00 € (aucun revenu indiqué).",
        "limites": ["les biens immobiliers (maison, terrain) ne sont pas pris en compte ici",
                    "le CPAS peut, par équité, ne pas compter les revenus des parents ou enfants majeurs",
                    "pour un mois incomplet, le CPAS calcule au prorata"],
        "libelles": {"titre": "Estimation du revenu d'intégration", "par_mois": "par mois",
                     "detail": "Détail du calcul", "conditions": "Conditions à vérifier",
                     "limites": "Non pris en compte", "source": "Barèmes officiels en vigueur depuis le"},
    },
    "nl": {
        "categories": {"cohabitant": "samenwonende (categorie 1: u woont samen met andere volwassenen)",
                       "isole": "alleenstaande (categorie 2: u woont alleen)",
                       "famille_a_charge": "persoon met gezin ten laste (categorie 3: met minstens één minderjarig kind)"},
        "categorie": "Categorie: {nom}, maximumbedrag {max} € per maand.",
        "travail": "Uw inkomsten uit werk: {v} € per maand.",
        "travail_exo": "Uw inkomsten uit werk: {v} €, min de socioprofessionele vrijstelling ({exo} €) = {reste} € per maand.",
        "allocations": "Uw uitkeringen (werkloosheid, ziekenfonds, pensioen...): {v} € per maand, volledig meegeteld.",
        "autres": "Uw andere inkomsten: {v} € per maand.",
        "exoneres": "Niet meegeteld (kinderbijslag, onderhoudsgeld voor de kinderen, studiebeurs): {v} € per maand.",
        "epargne": "Spaargeld van {v} €: meegeteld inkomen {c} € per jaar (0 % tot 6 200 €, 6 % tot 12 500 €, 10 % daarboven).",
        "partenaire": "partner",
        "parent": "ouder of meerderjarig kind",
        "cohabitant": "Inkomsten van de {qui}: {v} €; alleen het deel boven {seuil} € telt, dus {part} € per maand.",
        "trop": "Meegetelde bestaansmiddelen: {r} € per jaar, minstens gelijk aan het bedrag van de categorie ({max} €): geen leefloon.",
        "ressources": "Meegetelde bestaansmiddelen: {r} € per jaar, min de vrijstelling van {exo} € = {c} €.",
        "calcul": "{max} − {c} = {ri} € per jaar.",
        "partenaire_zero": "Inkomsten van de partner: 0,00 € (geen inkomen opgegeven).",
        "limites": ["onroerende goederen (huis, grond) worden hier niet meegeteld",
                    "het OCMW kan, om billijkheidsredenen, de inkomsten van ouders of meerderjarige kinderen niet meetellen",
                    "voor een onvolledige maand rekent het OCMW pro rata"],
        "libelles": {"titre": "Schatting van het leefloon", "par_mois": "per maand",
                     "detail": "Detail van de berekening", "conditions": "Voorwaarden om na te gaan",
                     "limites": "Niet meegeteld", "source": "Officiële bedragen van kracht sinds"},
    },
    "en": {
        "categories": {"cohabitant": "cohabitant (category 1: you live with other adults)",
                       "isole": "single (category 2: you live alone)",
                       "famille_a_charge": "person with dependent family (category 3: with at least one minor child)"},
        "categorie": "Category: {nom}, maximum amount {max} € per month.",
        "travail": "Your income from work: {v} € per month.",
        "travail_exo": "Your income from work: {v} €, minus the socio-professional exemption ({exo} €) = {reste} € per month.",
        "allocations": "Your benefits (unemployment, health insurance, pension...): {v} € per month, counted in full.",
        "autres": "Your other income: {v} € per month.",
        "exoneres": "Not counted (family allowance, child maintenance, study grant): {v} € per month.",
        "epargne": "Savings of {v} €: counted income {c} € per year (0 % up to 6 200 €, 6 % up to 12 500 €, 10 % above).",
        "partenaire": "partner",
        "parent": "parent or adult child",
        "cohabitant": "Income of the {qui}: {v} €; only the part above {seuil} € counts, i.e. {part} € per month.",
        "trop": "Resources counted: {r} € per year, at least equal to the category amount ({max} €): no integration income.",
        "ressources": "Resources counted: {r} € per year, minus the exemption of {exo} € = {c} €.",
        "calcul": "{max} − {c} = {ri} € per year.",
        "partenaire_zero": "Income of the partner: 0,00 € (no income given).",
        "limites": ["property (house, land) is not taken into account here",
                    "the CPAS may, for equity reasons, not count the income of parents or adult children",
                    "for an incomplete month, the CPAS calculates pro rata"],
        "libelles": {"titre": "Estimate of the integration income", "par_mois": "per month",
                     "detail": "Calculation details", "conditions": "Conditions to check",
                     "limites": "Not taken into account", "source": "Official amounts in force since"},
    },
}
NOMS_CATEGORIES = TEXTES["fr"]["categories"]
LIMITES = TEXTES["fr"]["limites"]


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

    T = TEXTES.get(langue, TEXTES["fr"])
    cat = categorie(vit_avec, enfants_mineurs_a_charge)
    montant_annuel = b["montants_annuels"][cat]
    detail = [T["categorie"].format(nom=T["categories"][cat], max=eur(montant_annuel / 12))]

    # 1. Revenus du demandeur (mensuels)
    exo_isp = 0.0 if exoneration_isp == "aucune" else b["exoneration_isp_mensuelle"][exoneration_isp]
    travail_compte = max(0.0, revenus_travail - exo_isp)
    if revenus_travail and exo_isp:
        detail.append(T["travail_exo"].format(v=eur(revenus_travail), exo=eur(exo_isp),
                                              reste=eur(travail_compte)))
    elif revenus_travail:
        detail.append(T["travail"].format(v=eur(revenus_travail)))
    if allocations:
        detail.append(T["allocations"].format(v=eur(allocations)))
    if autres_revenus:
        detail.append(T["autres"].format(v=eur(autres_revenus)))
    if revenus_exoneres:
        detail.append(T["exoneres"].format(v=eur(revenus_exoneres)))
    ressources = (travail_compte + allocations + autres_revenus) * 12

    # 2. Capitaux mobiliers
    if epargne:
        capitaux = revenu_capitaux(epargne, b["capitaux_mobiliers"]["tranches"])
        ressources += capitaux
        detail.append(T["epargne"].format(v=eur(epargne), c=eur(capitaux)))

    # 3. Partenaire et débiteurs d'aliments majeurs cohabitants
    seuil = b["seuil_cohabitant_mensuel"]["montant"]
    cohabitants = ([(T["partenaire"], revenus_partenaire)] if revenus_partenaire else []) + \
                  [(T["parent"], r) for r in revenus_parents_ou_enfants_majeurs if r]
    for qui, r in cohabitants:
        part = max(0.0, r - seuil)
        ressources += part * 12
        detail.append(T["cohabitant"].format(qui=qui, v=eur(r), seuil=eur(seuil), part=eur(part)))
    # Hypothèse toujours visible : en couple, un partenaire sans revenu est
    # écrit dans le détail, pour que la personne puisse corriger.
    if vit_avec == "partenaire" and not revenus_partenaire:
        detail.append(T["partenaire_zero"])

    # 4. Exonération de catégorie et résultat
    exo_cat = b["exoneration_categorie_annuelle"][cat]
    if ressources >= montant_annuel:
        ri_annuel = 0.0
        detail.append(T["trop"].format(r=eur(ressources), max=eur(montant_annuel)))
    else:
        compte = max(0.0, ressources - exo_cat)
        ri_annuel = montant_annuel - compte
        detail.append(T["ressources"].format(r=eur(ressources), exo=eur(exo_cat), c=eur(compte)))
        detail.append(T["calcul"].format(max=eur(montant_annuel), c=eur(compte), ri=eur(ri_annuel)))

    mensuel = round(ri_annuel / 12, 2)
    traduit = langue in TEXTES
    j, m, a = (int(x) for x in reversed(b["valable_depuis"].split("-")))
    return {
        "montant_mensuel_estime": mensuel,
        "montant_texte": f"{eur(mensuel)} €",
        "eligible_selon_ressources": mensuel > 0,
        "categorie": cat,
        "montant_maximum_mensuel": round(montant_annuel / 12, 2),
        "detail": detail,
        "conditions_a_verifier": CONDITIONS.get(langue, CONDITIONS["fr"]),
        "limites": T["limites"],
        "libelles": T["libelles"],
        "avertissement": AVERTISSEMENTS.get(langue, AVERTISSEMENTS["fr"]),
        # langue du cadre : celle de la personne si traduite, sinon français
        "conditions_traduites": traduit,
        "langue_conditions": langue if traduit else "fr",
        "baremes_du": b["valable_depuis"],
        "baremes_du_texte": f"{j}/{m}/{a}",
        "baremes_anciens": (date.today() - date.fromisoformat(b["valable_depuis"])).days > 365,
        "sources": b["sources"],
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