FROM mcr.microsoft.com/playwright/python:v1.49.0-noble

WORKDIR /sandbox
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir httpx beautifulsoup4 dnspython playwright
COPY backend/security/ ./backend/security/
COPY backend/extractors/html.py ./backend/extractors/html.py
COPY backend/extractors/screenshot.py ./backend/extractors/screenshot.py

RUN useradd -m scanner && chown -R scanner:scanner /sandbox
USER scanner
CMD ["python", "-c", "print('Playwright visual sandbox ready')"]
