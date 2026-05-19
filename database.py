# database.py
# This file sets up the connection to our Postgres database.

import os
from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker

# Load the DATABASE_URL from the .env file
load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

# Create the database engine (this is the actual connection to Postgres)
engine = create_async_engine(DATABASE_URL)

# A "session factory" — each request gets its own fresh session
AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


# FastAPI will call this function to get a database session for each request.
# "yield" means: give the session to the route, then close it when done.
async def get_db():
    async with AsyncSessionLocal() as session:
        yield session
