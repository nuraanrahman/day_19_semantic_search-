# scripts/ingest.py
# Run this ONCE to load all articles into the database.
# It reads articles.json, creates an embedding for each one, and saves everything.
#
# Usage: python scripts/ingest.py

import asyncio
import json
import os
import sys

# Allow this script to import from the parent folder (database.py, models.py, etc.)
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from sqlalchemy import text
from database import engine, AsyncSessionLocal
from models import Base, Article
from embeddings import get_embedding


async def main():

    # ── Step 1: Set up the database ──────────────────────────────────────────
    # We need to create the pgvector extension and the articles table first.
    print("Setting up database...")
    async with engine.begin() as conn:
        # "CREATE EXTENSION IF NOT EXISTS vector" turns on the pgvector feature in Postgres
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        # Create the articles table based on models.py (skips if it already exists)
        await conn.run_sync(Base.metadata.create_all)
    print("Database ready.\n")

    # ── Step 2: Load articles from the JSON file ──────────────────────────────
    json_path = os.path.join(os.path.dirname(__file__), "..", "data", "articles.json")
    with open(json_path, "r", encoding="utf-8") as f:
        articles = json.load(f)

    total = len(articles)
    print(f"Found {total} articles to embed and store.")
    print("Each article costs about $0.000008 to embed — total < $0.001\n")

    # ── Step 3: Embed each article and save it ────────────────────────────────
    async with AsyncSessionLocal() as db:
        for i, article_data in enumerate(articles):
            title = article_data["title"]
            content = article_data["content"]

            # Ask OpenAI to turn the article text into 1536 numbers
            embedding = await get_embedding(content)

            # Save the article + its embedding to the database
            article = Article(title=title, content=content, embedding=embedding)
            db.add(article)

            # Save to database every 10 articles (avoids one giant transaction)
            if (i + 1) % 10 == 0:
                await db.commit()

            print(f"  [{i + 1}/{total}] {title}")

        # Save any remaining articles
        await db.commit()

    print(f"\nAll {total} articles stored!")

    # ── Step 4: Create a fast search index ───────────────────────────────────
    # Without this index, searching 50 articles is fine.
    # With 100,000 articles, search would be very slow without it.
    # HNSW is an algorithm that makes nearest-neighbour search fast.
    print("Creating HNSW index for fast search...")
    async with engine.begin() as conn:
        await conn.execute(text(
            "CREATE INDEX IF NOT EXISTS articles_embedding_idx "
            "ON articles USING hnsw (embedding vector_cosine_ops)"
        ))
    print("Done! You can now start the API with: uvicorn main:app --reload")


# Run the main function
asyncio.run(main())
