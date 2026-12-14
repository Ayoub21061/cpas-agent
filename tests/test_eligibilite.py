"""
Tests de l'estimation du RIS (eligibilite.py). Chaque résultat attendu est
calculé à la main dans le commentaire, avec les barèmes du 1/9/2026.
Aucune clé API nécessaire.

Lancement, depuis la racine du dépôt :
    python -m pytest tests/test_eligibilite.py -q
"""

# Les modules de l'application sont dans src/ : on ajoute ce dossier au
# chemin de recherche de Python pour pouvoir les importer d'ici.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pytest

from eligibilite import estimer_ris, revenu_capitaux


def montant(**kw):
    return estimer_ris(**kw)["montant_mensuel_estime"]


def test_isole_sans_revenus():
    # 16 408,11 / 12 = 1 367,34
    r = estimer_ris(vit_avec="seul")
    assert r["categorie"] == "isole"
    assert r["montant_mensuel_estime"] == 1367.34


def test_couple_sans_enfant_est_cohabitant():
    # couple sans enfant : catégorie 1 ; 10 938,74 / 12 = 911,56
    assert estimer_ris(vit_avec="partenaire")["categorie"] == "cohabitant"
    assert montant(vit_avec="partenaire") == 911.56


def test_isole_chomage_sous_le_montant():
    # 1 350 x 12 = 16 200 < 16 408,11 ; 16 200 − 250 = 15 950
    # 16 408,11 − 15 950 = 458,11 /an → 38,18 /mois
    assert montant(vit_avec="seul", allocations=1350) == 38.18


def test_isole_chomage_au_dessus_du_montant():
    # 1 400 x 12 = 16 800 ≥ 16 408,11 → pas d'exonération, pas de RIS
    r = estimer_ris(vit_avec="seul", allocations=1400)
    assert r["montant_mensuel_estime"] == 0
    assert not r["eligible_selon_ressources"]


def test_famille_avec_partenaire_qui_travaille():
    # 2 enfants → catégorie 3 ; partenaire 1 500 − 911,56 = 588,44 /mois = 7 061,28 /an
    # allocations familiales (400) non comptées ; 7 061,28 − 310 = 6 751,28
    # 22 174,69 − 6 751,28 = 15 423,41 /an → 1 285,28 /mois
    r = estimer_ris(vit_avec="partenaire", enfants_mineurs_a_charge=2,
                    revenus_partenaire=1500, revenus_exoneres=400)
    assert r["categorie"] == "famille_a_charge"
    assert r["montant_mensuel_estime"] == 1285.28


def test_etudiant_seul_avec_job_et_piis():
    # 400 − 321,99 = 78,01 /mois = 936,12 /an ; − 250 = 686,12
    # 16 408,11 − 686,12 = 15 721,99 /an → 1 310,17 /mois
    assert montant(vit_avec="seul", revenus_travail=400, exoneration_isp="etudiant") == 1310.17


def test_etudiant_chez_ses_parents_depuis_mars_2026():
    # cohabitant ; job 78,01 x 12 = 936,12 ; parent 2 500 − 911,56 = 1 588,44 x 12 = 19 061,28
    # total 19 997,40 ≥ 10 938,74 → pas de RIS (revenus des parents comptés depuis le 1/3/2026)
    assert montant(vit_avec="autres_adultes", revenus_travail=400, exoneration_isp="etudiant",
                   revenus_parents_ou_enfants_majeurs=[2500, 0]) == 0


def test_capitaux_par_tranches():
    assert revenu_capitaux(5000, [{"jusqu_a": 6200, "taux": 0}, {"jusqu_a": 12500, "taux": .06},
                                  {"jusqu_a": None, "taux": .10}]) == 0
    # 10 000 : (10 000 − 6 200) x 6 % = 228 < 250 (exonération) → montant plein
    assert montant(vit_avec="seul", epargne=10000) == 1367.34
    # 20 000 : 6 300 x 6 % + 7 500 x 10 % = 378 + 750 = 1 128 ; − 250 = 878
    # 16 408,11 − 878 = 15 530,11 → 1 294,18 /mois
    assert montant(vit_avec="seul", epargne=20000) == 1294.18


def test_exemples_officiels_primabook():
    # Exemples chiffrés de Primabook (« Le calcul des ressources »), avec les
    # barèmes de l'époque de l'exemple : le calcul doit retomber au centime près.
    import copy
    from eligibilite import charger_baremes
    b = copy.deepcopy(charger_baremes())
    b["montants_annuels"] = {"cohabitant": 809.42 * 12, "isole": 13655.61, "famille_a_charge": 18454.82}
    b["exoneration_isp_mensuelle"]["generale"] = 280.31
    b["seuil_cohabitant_mensuel"]["montant"] = 809.42
    # Monsieur J : isolé, intérim 546 €, exonération ISP → 893,11 €
    assert estimer_ris("seul", revenus_travail=546, exoneration_isp="generale", baremes=b)[
        "montant_mensuel_estime"] == 893.11
    # Monsieur D : isolé, 687 €, exonération ISP → 752,11 €
    assert estimer_ris("seul", revenus_travail=687, exoneration_isp="generale", baremes=b)[
        "montant_mensuel_estime"] == 752.11
    # Madame R, avec son partenaire (1 500 €) : 300 + 690,58 > 809,42 → pas de RIS
    assert estimer_ris("partenaire", revenus_travail=300, revenus_partenaire=1500, baremes=b)[
        "montant_mensuel_estime"] == 0
    # Madame R seule (isolé 14 569,58 /an), 300 € → 934,97 €
    b["montants_annuels"]["isole"] = 14569.58
    assert estimer_ris("seul", revenus_travail=300, baremes=b)["montant_mensuel_estime"] == 934.97


def test_resultat_toujours_prudent():
    r = estimer_ris(vit_avec="seul")
    assert "CPAS" in r["avertissement"]
    assert r["conditions_a_verifier"] and r["sources"]

def test_conditions_dans_la_langue():
    from eligibilite import CONDITIONS
    assert estimer_ris(vit_avec="seul", langue="nl")["conditions_a_verifier"] == CONDITIONS["nl"]
    assert "OCMW" in estimer_ris(vit_avec="seul", langue="nl")["avertissement"]
    # langue sans traduction fixe : français, et l'agent traduira
    r = estimer_ris(vit_avec="seul", langue="ar")
    assert not r["conditions_traduites"] and r["conditions_a_verifier"] == CONDITIONS["fr"]
    # la condition de séjour garde son sens dans chaque langue
    assert all(any(m in c for c in CONDITIONS[l]) for l, m in
               [("fr", "ouvre le droit"), ("nl", "recht geeft"), ("en", "entitlement")])


def test_entrees_invalides():
    with pytest.raises(ValueError):
        estimer_ris(vit_avec="seul", allocations=-10)
    with pytest.raises(ValueError):
        estimer_ris(vit_avec="seul", revenus_partenaire=1000)
    with pytest.raises(ValueError):
        estimer_ris(vit_avec="colocation")

def test_cadre_entierement_traduit():
    # Mêmes clés dans chaque langue, et mêmes langues pour textes et conditions.
    from eligibilite import TEXTES, CONDITIONS, AVERTISSEMENTS
    assert set(TEXTES) == set(CONDITIONS) == set(AVERTISSEMENTS)
    for l in TEXTES:
        assert set(TEXTES[l]) == set(TEXTES["fr"]), l
        assert set(TEXTES[l]["libelles"]) == set(TEXTES["fr"]["libelles"]), l
    # Toutes les lignes possibles, dans chaque langue : même montant partout,
    # et aucun mot du modèle français dans le cadre néerlandais ou anglais.
    situation = dict(vit_avec="partenaire", enfants_mineurs_a_charge=1, revenus_travail=500,
                     exoneration_isp="generale", allocations=100, autres_revenus=50,
                     revenus_exoneres=200, epargne=20000, revenus_partenaire=1200)
    montants = {l: estimer_ris(**situation, langue=l)["montant_mensuel_estime"] for l in TEXTES}
    assert len(set(montants.values())) == 1
    for l in ("nl", "en"):
        r = estimer_ris(**situation, langue=l)
        texte = " ".join(r["detail"] + r["limites"] + list(r["libelles"].values()))
        assert not any(m in texte for m in ("Vos ", "comptées", "Catégorie", "par mois")), l


def test_trop_de_ressources_traduit():
    assert "geen leefloon" in estimer_ris(vit_avec="seul", allocations=1400, langue="nl")["detail"][-1]
    assert estimer_ris(vit_avec="seul", langue="fr")["baremes_du_texte"] == "1/9/2026"

def test_partenaire_sans_revenu_toujours_affiche():
    for langue, mot in (("fr", "aucun revenu"), ("nl", "geen inkomen"), ("en", "no income")):
        d = estimer_ris(vit_avec="partenaire", enfants_mineurs_a_charge=4, revenus_travail=1768,
                        langue=langue)["detail"]
        assert any(mot in ligne for ligne in d), langue
    # avec un revenu, la ligne habituelle (part au-dessus du seuil) suffit
    d = estimer_ris(vit_avec="partenaire", revenus_partenaire=1500)["detail"]
    assert not any("aucun revenu" in ligne for ligne in d)
