# main.py
# The FastAPI app. It has 3 endpoints:
#   GET  /              → health check
#   POST /search        → search articles by meaning
#   GET  /articles/{id}/similar → find articles similar to a given one

from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text, select
from pydantic import BaseModel

from database import get_db
from models import Article
from embeddings import get_embedding

app = FastAPI(title="Semantic Search API")


# ── What the /search request body looks like ─────────────────────────────────
class SearchRequest(BaseModel):
    query: str   # the search text, e.g. "async programming"
    top_k: int = 5  # how many results to return (default 5)


# ── Helper: convert a vector (list of numbers) to a Postgres string ──────────
def vector_to_string(embedding):
    # Postgres expects the vector in this format: "[0.1, 0.2, 0.3, ...]"
    return "[" + ",".join(str(x) for x in embedding) + "]"


# ── Helper: run the similarity search SQL and return results ─────────────────
async def find_similar(db, embedding, top_k, exclude_id=None):
    vec_str = vector_to_string(embedding)

    # Build the WHERE clause — exclude an article from its own similar results
    if exclude_id is not None:
        where = f"WHERE id != {exclude_id}"
    else:
        where = ""

    # The <=> operator is pgvector's cosine distance (0 = identical, 2 = opposite)
    # We do 1 - distance to turn it into similarity (1 = identical, 0 = unrelated)
    sql = text(f"""
        SELECT id, title, content,
               1 - (embedding <=> CAST(:vec AS vector)) AS similarity
        FROM articles
        {where}
        ORDER BY embedding <=> CAST(:vec AS vector)
        LIMIT :top_k
    """)

    result = await db.execute(sql, {"vec": vec_str, "top_k": top_k})
    rows = result.fetchall()

    # Build a plain list of dicts to return as JSON
    results = []
    for row in rows:
        results.append({
            "id": row.id,
            "title": row.title,
            "content_preview": row.content[:200],   # first 200 characters only
            "similarity_score": round(float(row.similarity), 4),
        })
    return results


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"message": "Semantic Search API is running. Try POST /search"}


@app.post("/search")
async def search(body: SearchRequest, db: AsyncSession = Depends(get_db)):
    # Step 1: turn the user's query into a vector (costs ~$0.000001)
    query_embedding = await get_embedding(body.query)

    # Step 2: find the most similar articles in the database
    results = await find_similar(db, query_embedding, body.top_k)

    return results


@app.get("/articles/{article_id}/similar")
async def similar_articles(article_id: int, top_k: int = 5, db: AsyncSession = Depends(get_db)):
    # Step 1: fetch the article from the database
    result = await db.execute(select(Article).where(Article.id == article_id))
    article = result.scalar_one_or_none()

    if article is None:
        raise HTTPException(status_code=404, detail="Article not found")

    # Step 2: use its stored embedding to find similar articles
    # No OpenAI call needed here — the embedding is already saved!
    embedding = list(article.embedding)
    results = await find_similar(db, embedding, top_k, exclude_id=article_id)

    return results


@app.get("/articles")
async def list_articles(db: AsyncSession = Depends(get_db)):
    # Return a simple list of all article IDs and titles
    result = await db.execute(select(Article.id, Article.title).order_by(Article.id))
    rows = result.fetchall()
    return [{"id": row.id, "title": row.title} for row in rows]
