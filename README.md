# Day 19 — Semantic Search API

Built a search API that finds articles by meaning instead of exact keywords. So searching "combat sports cardio" actually returns Muay Thai conditioning articles even if those words don't match.

Uses OpenAI embeddings to turn text into numbers, stores them in Postgres with pgvector, then finds the closest matches when you search.

---

## How to run it

### 1. Start the database

I'm using Docker to run Postgres locally with the pgvector extension built in:

```bash
docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=devpass --name pgvec pgvector/pgvector:pg16
```

Then create the database:

```bash
docker exec -it pgvec psql -U postgres -c "CREATE DATABASE search_db;"
```

### 2. Install dependencies

```bash
python -m venv venv
.\venv\Scripts\activate

pip install -r requirements.txt
```

### 3. Add your OpenAI key

Edit the `.env` file and put your real key in:

```
OPENAI_API_KEY=sk-...
DATABASE_URL=postgresql+asyncpg://postgres:devpass@localhost:5432/search_db
```

### 4. Load the articles (run once)

This reads the 50 articles from `data/articles.json`, sends each one to OpenAI to get an embedding, and saves everything to the database. Costs less than a penny.

```bash
python scripts/ingest.py
```

### 5. Start the API

```bash
uvicorn main:app --reload
```

Go to http://localhost:8000/docs to test it in the browser.

---

## Trying it out

The easiest way is just opening `/docs` in the browser and using the built-in UI. Or use curl:

```bash
# tech stuff
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "async programming patterns", "top_k": 3}'

# Muay Thai / fitness stuff
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "conditioning for combat sports", "top_k": 3}'

# find articles similar to article #26
curl http://localhost:8000/articles/26/similar?top_k=5
```

---

## Files

```
├── main.py           — the API, has /search and /articles/{id}/similar
├── models.py         — defines the articles table
├── database.py       — database connection
├── embeddings.py     — calls OpenAI to get embeddings
├── data/
│   └── articles.json — 50 articles (25 Python/AI + 25 Muay Thai/fitness)
└── scripts/
    └── ingest.py     — run once to load articles into the database
```

---

## How it actually works

When you ingest an article, its text gets sent to OpenAI and comes back as a list of 1536 numbers. That list is called an embedding — it represents the meaning of the text as a point in space.

When you search, your query gets the same treatment. Then pgvector finds which stored articles are closest to that point using cosine similarity.

That's why "footwork drills" finds Muay Thai articles and "rate limiting" finds API articles — it's matching meaning, not words.
