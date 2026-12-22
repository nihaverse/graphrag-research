import logging
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create and return the shared SQLAlchemy engine."""

    settings = get_settings()

    engine = create_engine(
        settings.database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=2,
        pool_timeout=30,
        pool_recycle=1800,
        echo=settings.debug,
    )

    logger.info("Database engine initialized.")

    return engine


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    """Return the shared SQLAlchemy session factory."""

    return sessionmaker(
        bind=get_engine(),
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )


@contextmanager
def get_db_session() -> Iterator[Session]:
    """
    Provide a database session.

    The caller controls transaction commits.
    Exceptions trigger rollback.
    Sessions are always closed.
    """

    session = get_session_factory()()

    try:
        yield session

    except Exception:
        session.rollback()
        logger.exception("Database transaction failed.")
        raise

    finally:
        session.close()


def check_database_connection() -> bool:
    """Check whether PostgreSQL is reachable."""

    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))

        logger.info("PostgreSQL connection successful.")
        return True

    except Exception:
        logger.exception("PostgreSQL connection failed.")
        return False


def dispose_database_engine() -> None:
    """Close all pooled database connections."""

    if get_engine.cache_info().currsize:
        get_engine().dispose()
        get_engine.cache_clear()
        get_session_factory.cache_clear()

        logger.info("Database engine disposed.")
