# Pli : assistant CPAS à Bruxelles

Projet du cours *AI project* (5eiai50, ECAM). Pli aide les habitants de Bruxelles
à comprendre l'aide du CPAS (ODD 1.3, protection sociale ; ODD 10.2) :

- répondre aux questions à partir de documents officiels, avec les sources ;
- comprendre la situation de la personne et estimer son revenu d'intégration
  (barèmes officiels du SPP Intégration sociale, calcul fait par le code) ;
- rédiger une lettre au CPAS ;
- expliquer un courrier reçu à partir d'une photo (OCR, masquage des données sensibles).

Pli peut se tromper : seul le CPAS décide, après une enquête sociale.

## Lancer le site avec Docker (recommandé)

Prérequis : Docker Desktop et une clé API Mistral.

```bash
cp .env.example .env        # puis mettre la clé : MISTRAL_API_KEY=...
docker compose up --build
```

Ouvrir http://localhost:8000.

- Au **premier** démarrage, l'index est construit à partir de `data/chunks.jsonl`
  (embeddings `mistral-embed`, 1 à 2 minutes). Il est ensuite gardé dans le volume
  Docker `index`.
- La clé n'est **jamais** dans l'image : elle est lue dans `.env` au démarrage
  (`env_file`). Ne jamais commiter `.env`.
- Les logs des appels au modèle (`logs/llm_calls.jsonl`, sans le texte des
  questions) sont écrits sur la machine hôte, pour les mesures d'impact.
- Après un changement de `requirements.txt` : `docker compose build` (ou `up --build`).
- Arrêter : `Ctrl+C`, ou `docker compose down`. Reconstruire l'index :
  `docker compose down -v` (supprime le volume), puis `docker compose up`.

## Lancer sans Docker

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # puis mettre la clé
python src/index.py                # une seule fois : construit data/index/
uvicorn app:app --app-dir src --reload
```

Les modèles utilisés sont choisis dans `.env` (voir `.env.example`) :
Ministral 3B pour la rédaction des réponses, mistral-small pour le routeur,
la boucle des agents et la lecture de documents, mistral-ocr pour l'OCR.

## Architecture

```
message ─► urgence ? (mots-clés, sans LLM) ─► contacts humains
        └► extraction du profil (si Pli venait de poser une question)
        └► routeur (sortie structurée) ─► agent « questions »  (recherche dans les documents)
                                        ├► agent « situation »  (profil, estimation du RIS)
                                        ├► agent « lettre »     (brouillon, traduction)
                                        └► hors sujet
photo  ─► OCR ─► masquage ─► détection d'injection (code + modèle) ─► explication structurée
```

| Fichier | Rôle |
|---|---|
| `src/app.py` | API FastAPI et trajet d'un message (`/api/ask`, `/api/photo`, `/api/profil`, `/api/session`, `/api/oublier`, `/api/info`) |
| `src/routeur.py` | routeur : agent à appeler, urgence, message suspect |
| `src/agents.py` | les 3 agents LangGraph (`create_react_agent`) et leurs outils |
| `src/memoire.py` | session, historique (fenêtre glissante), profil partagé |
| `src/extraction_profil.py` | relève la situation dans les réponses de la personne |
| `src/search.py`, `src/generate.py` | recherche hybride (vecteurs Chroma + BM25) et chaîne RAG |
| `src/eligibilite.py` | estimation du revenu d'intégration (barèmes dans `data/baremes_ris.json`) |
| `src/photo.py` | lecture de courriers : OCR, masquage, anti-injection |
| `src/langue.py` | détection de la langue |
| `prompts/` | prompts versionnés (YAML), un dossier par étape : `agent/{questions,situation,lettre}`, `answer`, `routeur`, `profil`, `hors_sujet`, `lecture_document`, `reformulation`, `traduction` |
| `pipeline/` | préparation du corpus : `extract.py` → `clean.py` → `chunk.py` |
| `evaluation/` | benchmarks, mesures d'impact (EcoLogits), Pareto, projection |
| `tests/` | tests (modèle simulé sauf mention) et courriers fictifs (`tests/documents/`) |
| `data/` | corpus (`raw/`, `sources.csv`, `chunks.jsonl`), données de l'application (barèmes, CPAS), `benchmarks/` |
| `web/index.html` | le site (une seule page) |

## Corpus

Les PDF sont dans `data/raw/`, leur fiche (titre, éditeur, date, public, URL) dans
`data/sources.csv`. Pour reconstruire les morceaux puis l'index :

```bash
python pipeline/extract.py      # extraction, nettoyage, découpage → data/chunks.jsonl
python src/index.py        # embeddings → data/index/
```

## Tests

Les tests n'appellent pas l'API (modèle simulé), sauf mention contraire.

```bash
python -m pytest tests/test_agents.py tests/test_conversation.py tests/test_routeur.py \
                 tests/test_eligibilite.py tests/test_injection.py -q
```

## Évaluation (appelle l'API Mistral)

Les résultats sont écrits dans `results/`, un sous-dossier par type d'évaluation
(`rag/`, `estimation/`, `photo/`, `memoire/`, `impact/`) : détail `.jsonl` + résumé `_resume.json`.
Règle : on règle sur **dev**, on vérifie une seule fois sur **test**.

| Commande | Ce qui est mesuré |
|---|---|
| `python evaluation/evaluate.py --split dev -k 6` | chaîne RAG sur `data/benchmarks/benchmark.json` (64 cas : 37 dev, 27 test) |
| `python evaluation/evaluate.py --split dev --recherche vecteur` | ablation : recherche par vecteurs seule (sans BM25) |
| `python evaluation/evaluate.py --benchmark data/benchmarks/benchmark_suivi.json --split all [--sans-memoire]` | ablation de la mémoire |
| `python evaluation/evaluate.py --benchmark data/benchmarks/benchmark_langues.json` | réponses dans 6 langues |
| `python evaluation/evaluate_estimation.py [-n 3]` | estimation du revenu d'intégration par l'agent (12 cas) |
| `python evaluation/evaluate_photo.py --split test` | lecture de courriers et pièges d'injection |
| `python evaluation/mesure_memoire.py` | effet de la taille de la fenêtre mémoire sur les tokens |
| `python evaluation/scenario_reel.py` | conversation de bout en bout avec le vrai modèle |

## Impact environnemental

Estimé après coup à partir de `logs/llm_calls.jsonl` avec EcoLogits (estimation,
pas mesure ; OCR et embeddings non couverts) :

```bash
python evaluation/impact.py --depuis AAAA-MM-JJ --zone FRA     # par étape et par type de requête
python evaluation/reduction.py results/rag/A.jsonl results/rag/B.jsonl --zone FRA
python evaluation/pareto.py results/impact/<date>_reduction_FRA.json  # front qualité / énergie
python evaluation/projection.py results/impact/<...>_FRA.json results/impact/<...>_WOR.json   # projection sur un an
```

## Données personnelles et sécurité

- Pas de numéro de registre national ni d'IBAN dans le profil (refusés par le code).
- Les photos sont masquées avant d'être envoyées au modèle d'explication.
- Les logs ne contiennent ni le texte des questions ni le contenu du profil.
- La session est effacée par « Nouvelle conversation » (`/api/oublier`).
