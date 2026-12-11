#!/bin/sh
# Démarrage du conteneur : vérifie la clé, construit l'index si besoin, lance le site.
set -e

if [ -z "$MISTRAL_API_KEY" ]; then
    echo "MISTRAL_API_KEY manquante : copiez .env.example en .env et ajoutez votre clé." >&2
    exit 1
fi

# L'index (embeddings Mistral) ne fait pas partie de l'image : il demande la clé.
# Il est construit au premier démarrage, puis gardé dans le volume « index ».
if [ ! -f data/index/chroma.sqlite3 ]; then
    echo "Index absent : construction à partir de data/chunks.jsonl (1 à 2 minutes)..."
    python src/index.py
fi

exec uvicorn app:app --app-dir src --host 0.0.0.0 --port 8000
