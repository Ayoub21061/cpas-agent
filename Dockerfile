# Image de l'agent CPAS : code + dépendances, AUCUN secret.
# La clé API est lue au démarrage (docker-compose.yml, fichier .env).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dépendances d'abord : cette couche reste en cache tant que
# requirements.txt ne change pas (reconstruction plus rapide).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN chmod +x docker/demarrage.sh

EXPOSE 8000
CMD ["./docker/demarrage.sh"]
