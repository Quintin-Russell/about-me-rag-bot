from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings

load_dotenv()

class Settings(BaseSettings):
    google_api_key: SecretStr = Field(min_length=1)

    root: Path = Path(__file__).resolve().parent
    data_bucket_name: str = Field(min_length=1)
    db_dir_name: str = Field(min_length=1)

    agent_model_name: str = Field(min_length=1)
    embedding_model_name: str = Field(min_length=1)
    system_prompt: str = (Path(__file__).parent / "agent/prompts/system.md").read_text()
    chunk_size: int = 800
    chunk_overlap: int = 150
    relevance_threshold: float = 0.4
    timeout_limit: int = 30
    max_retry_limit: int = 2

    cors_origins: list[str]
    allowed_http_verbs: list[str] = ["POST", "GET"]
    allowed_headers: list[str] = ["Content-Type"]


    @property
    def db_dir(self) -> Path:
        return self.root / self.db_dir_name


settings = Settings()
