"""
Détection de la langue d'une question, sans appel au LLM.

Bibliothèque Lingua : hors ligne, déterministe (même texte, même résultat),
fiable sur des phrases courtes. On la limite aux langues les plus parlées
par le public des CPAS bruxellois, ce qui la rend plus rapide et plus sûre.

Règle de prudence : si la détection n'est pas assez sûre (message très
court comme « bonjour », ou mélange de langues), on répond en français.
"""

from lingua import Language, LanguageDetectorBuilder
import re 

# code ISO → (langue Lingua, nom donné au LLM dans le prompt)
LANGUES = {
    "fr": (Language.FRENCH, "français"),
    "nl": (Language.DUTCH, "néerlandais"),
    "en": (Language.ENGLISH, "anglais"),
    "ar": (Language.ARABIC, "arabe"),
    "es": (Language.SPANISH, "espagnol"),
    "pt": (Language.PORTUGUESE, "portugais"),
    "tr": (Language.TURKISH, "turc"),
    "ro": (Language.ROMANIAN, "roumain"),
    "pl": (Language.POLISH, "polonais"),
}

# Salutations et remerciements courants. Sur un ou deux mots, Lingua n'est
# pas fiable (« hallo » → anglais, « hello » → espagnol) : une table l'est.
SALUTATIONS = {
    "bonjour": "fr", "bonsoir": "fr", "salut": "fr", "merci": "fr",
    "hallo": "nl", "dag": "nl", "goedemorgen": "nl", "goedendag": "nl", "dank": "nl", "bedankt": "nl",
    "hello": "en", "hi": "en", "hey": "en", "thanks": "en", "thank": "en",
    "hola": "es", "gracias": "es", "buenos": "es",
    "olá": "pt", "ola": "pt", "obrigado": "pt", "obrigada": "pt",
    "merhaba": "tr", "selam": "tr", "teşekkürler": "tr",
    "bună": "ro", "salutare": "ro", "mulțumesc": "ro",
    "cześć": "pl", "dzień": "pl", "dziękuję": "pl",
    "مرحبا": "ar", "السلام": "ar", "سلام": "ar", "شكرا": "ar",
}

# Message fixe pour une question qui n'a rien à voir avec le CPAS.
# Traduit à l'avance, comme PAS_DE_REPONSE : pas d'appel au LLM pour le rédiger.
# Il ne dit pas seulement « je ne peux pas », il rappelle ce que l'agent sait
# faire, pour que la personne puisse reformuler (marche aussi pour « bonjour »).
HORS_SUJET = {
    "fr": "Je suis un assistant spécialisé dans les aides du CPAS : revenu d'intégration, "
          "aide médicale, logement, énergie, dettes, frais scolaires… "
          "Je ne peux pas répondre à cette question, mais n'hésitez pas à m'interroger sur vos droits sociaux.",
    "nl": "Ik ben een assistent gespecialiseerd in de hulp van het OCMW: leefloon, "
          "medische hulp, huisvesting, energie, schulden, schoolkosten… "
          "Op deze vraag kan ik niet antwoorden, maar stel me gerust een vraag over uw sociale rechten.",
    "en": "I am an assistant specialised in CPAS support: integration income, "
          "medical aid, housing, energy, debts, school costs… "
          "I cannot answer this question, but feel free to ask me about your social rights.",
    "ar": "أنا مساعد متخصص في مساعدات مركز العمل الاجتماعي (CPAS): دخل الإدماج، "
          "المساعدة الطبية، السكن، الطاقة، الديون، المصاريف المدرسية… "
          "لا أستطيع الإجابة عن هذا السؤال، لكن يمكنك أن تسألني عن حقوقك الاجتماعية.",
    "es": "Soy un asistente especializado en las ayudas del CPAS: ingreso de integración, "
          "ayuda médica, vivienda, energía, deudas, gastos escolares… "
          "No puedo responder a esta pregunta, pero puede preguntarme sobre sus derechos sociales.",
    "pt": "Sou um assistente especializado nos apoios do CPAS: rendimento de integração, "
          "ajuda médica, habitação, energia, dívidas, despesas escolares… "
          "Não posso responder a esta pergunta, mas pode perguntar-me sobre os seus direitos sociais.",
    "tr": "CPAS yardımları konusunda uzmanlaşmış bir asistanım: entegrasyon geliri, "
          "tıbbi yardım, konut, enerji, borçlar, okul masrafları… "
          "Bu soruyu yanıtlayamam, ancak sosyal haklarınızla ilgili bana soru sorabilirsiniz.",
    "ro": "Sunt un asistent specializat în ajutoarele CPAS: venitul de integrare, "
          "ajutor medical, locuință, energie, datorii, cheltuieli școlare… "
          "Nu pot răspunde la această întrebare, dar mă puteți întreba despre drepturile dumneavoastră sociale.",
    "pl": "Jestem asystentem specjalizującym się w pomocy CPAS: dochód integracyjny, "
          "pomoc medyczna, mieszkanie, energia, długi, koszty szkolne… "
          "Nie mogę odpowiedzieć na to pytanie, ale proszę pytać mnie o swoje prawa socjalne.",
}

PAR_DEFAUT = "fr"
CONFIANCE_MIN = 0.4   # en dessous, on garde le français
ECART_MIN = 2.0 # elle doit être au moins 2 fois plus probable que la suivante

_CODES = {lingua: code for code, (lingua, _) in LANGUES.items()}
_detecteur = (LanguageDetectorBuilder
              .from_languages(*(l for l, _ in LANGUES.values()))
              .build())


def detecter_langue(texte, defaut=PAR_DEFAUT):
    """Code de la langue du texte. Si la détection n'est pas sûre, renvoie
    `defaut` (par exemple la langue de la question précédente)."""
    mots = re.findall(r"\w+", (texte or "").lower())
    if not mots:
        return defaut

    # Salutation courte ("hallo", "hello there") : le dictionnaire suffit.
    salutation = SALUTATIONS.get(mots[0])
    if salutation and len(mots) <= 3:
        return salutation

    # Un seul mot : trop court pour Lingua.
    if len(mots) < 2:
        return defaut

    # Lingua : on accepte si la première langue est assez probable
    # ET nettement devant la deuxième.
    scores = _detecteur.compute_language_confidence_values(texte)
    premiere, deuxieme = scores[0], scores[1]
    if premiere.value >= CONFIANCE_MIN and premiere.value >= ECART_MIN * deuxieme.value:
        return _CODES[premiere.language]

    return salutation or defaut


def nom_langue(code):
    """Nom de la langue en français, pour le prompt : "nl" → "néerlandais"."""
    return LANGUES.get(code, LANGUES[PAR_DEFAUT])[1]


# Message fixe renvoyé sans appel au LLM quand l'agent ne trouve rien.
# Traduit à l'avance : pas besoin d'un appel au modèle pour dire « je ne sais pas ».
PAS_DE_REPONSE = {
    "fr": "Je n'ai pas trouvé cette information dans mes documents. "
          "Le mieux est de poser la question directement à votre CPAS.",
    "nl": "Ik heb deze informatie niet gevonden in mijn documenten. "
          "Stel uw vraag het best rechtstreeks aan uw OCMW.",
    "en": "I could not find this information in my documents. "
          "The best option is to ask your CPAS directly.",
    "ar": "لم أجد هذه المعلومة في وثائقي. "
          "من الأفضل أن تطرح سؤالك مباشرة على مركز العمل الاجتماعي (CPAS) في بلديتك.",
    "es": "No he encontrado esta información en mis documentos. "
          "Lo mejor es que haga la pregunta directamente a su CPAS.",
    "pt": "Não encontrei esta informação nos meus documentos. "
          "O melhor é colocar a pergunta diretamente ao seu CPAS.",
    "tr": "Bu bilgiyi belgelerimde bulamadım. "
          "En iyisi sorunuzu doğrudan CPAS'ınıza sormanızdır.",
    "ro": "Nu am găsit această informație în documentele mele. "
          "Cel mai bine este să puneți întrebarea direct la CPAS-ul dumneavoastră.",
    "pl": "Nie znalazłem tej informacji w moich dokumentach. "
          "Najlepiej zadać to pytanie bezpośrednio w swoim CPAS.",
}


def pas_de_reponse(code):
    return PAS_DE_REPONSE.get(code, PAS_DE_REPONSE[PAR_DEFAUT])


if __name__ == "__main__":
    exemples = [
        "Quelles sont les conditions pour avoir le revenu d'intégration ?",
        "Wat zijn de voorwaarden om een leefloon te krijgen?",
        "Will I have to pay back the integration income?",
        "ما هي الشروط للحصول على دخل الإدماج؟",
        "¿Tendré que devolver el ingreso de integración?",
        "Entegrasyon geliri almak için şartlar nelerdir?",
        "bonjour",
        "hallo",
        "hello",
        "Nice to meet you!"
    ]
    for q in exemples:
        code = detecter_langue(q)
        print(f"{code}  {nom_langue(code):12} {q}")


def hors_sujet(code):
    """Message hors sujet dans la langue de la personne (français par défaut)."""
    return HORS_SUJET.get(code, HORS_SUJET[PAR_DEFAUT])