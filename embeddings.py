# embeddings.py
# This file handles talking to OpenAI to get embeddings.
#
# What is an embedding?
# It's a list of 1536 numbers that represents the "meaning" of a piece of text.
# Two texts that mean similar things will have similar numbers.

import os
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

# Create the OpenAI client using the API key from .env
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# IMPORTANT: use the exact same model for ingestion AND search.
# If they differ, the vectors won't be comparable and search will be broken.
MODEL = "text-embedding-3-small"


async def get_embedding(text):
    # Send the text to OpenAI and get back a list of 1536 numbers
    response = await client.embeddings.create(model=MODEL, input=text)
    return response.data[0].embedding
