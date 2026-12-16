FROM python:3.12-slim

WORKDIR /sandbox
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir httpx beautifulsoup4 dnspython
COPY backend/security/ ./backend/security/
COPY backend/extractors/html.py ./backend/extractors/html.py

# Run as unprivileged user with no host/DB network access
RUN useradd -m scanner
USER scanner
CMD ["python", "-c", "print('Sandbox worker ready')"]
