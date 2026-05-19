# models.py
# This file describes what our database table looks like.
# SQLAlchemy reads this class and creates the actual table in Postgres.

from sqlalchemy import Column, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase
from pgvector.sqlalchemy import Vector


# Every model must inherit from Base
class Base(DeclarativeBase):
    pass


class Article(Base):
    __tablename__ = "articles"  # the name of the table in Postgres

    id = Column(Integer, primary_key=True)   # auto-incrementing ID
    title = Column(String)                   # article title
    content = Column(Text)                   # full article text
    embedding = Column(Vector(1536))         # 1536 numbers that represent the article's meaning
