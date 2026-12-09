from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    APP_NAME: str = "Joyful Toonify Studio API"
    DATABASE_URL: str = "postgresql+psycopg://toonify:toonify_pass@localhost:5432/toonify_db"
    REDIS_URL: str = "redis://localhost:6379/0"

    S3_ENDPOINT: str = "http://localhost:9000"
    S3_ACCESS_KEY: str = "minioadmin"
    S3_SECRET_KEY: str = "minioadmin123"
    S3_BUCKET: str = "toonify-media"
    S3_REGION: str = "us-east-1"

    MAX_UPLOAD_MB: int = 15
    WEIGHTS_DIR: str = "weights"
    CORS_ORIGINS: list[str] = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:3001",
    "http://127.0.0.1:3001",
    ]


settings = Settings()