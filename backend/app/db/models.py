from datetime import datetime, timezone
from typing import Generator, Optional
from sqlalchemy import JSON, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from backend.app.core.config import settings


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ToonifyJob(Base):
    __tablename__ = "toonify_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)
    stage: Mapped[str] = mapped_column(String(32), default="queued")
    progress: Mapped[int] = mapped_column(Integer, default=0)

    mode: Mapped[str] = mapped_column(String(20), default="portrait")
    style: Mapped[str] = mapped_column(String(32), default="jp_face")
    background_preset: Mapped[str] = mapped_column(String(32), default="none")
    caption: Mapped[str] = mapped_column(String(200), default="")

    input_key: Mapped[str] = mapped_column(String(255))
    result_key: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    sticker_key: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    video_key: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    feature_map_key: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    timings_ms: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    warnings: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class StyleFeedback(Base):
    __tablename__ = "style_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    style: Mapped[str] = mapped_column(String(32), index=True)
    event: Mapped[str] = mapped_column(String(32))
    reward: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()