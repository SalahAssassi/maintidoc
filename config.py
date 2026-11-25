"""Configuration centrale de MaintiDoc, lue depuis le fichier .env."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # PostgreSQL
    postgres_user: str = "maintidoc"
    postgres_password: str = "change_me"
    postgres_db: str = "maintidoc"
    postgres_host: str = "localhost"
    postgres_port: int = 5434

    # Base vectorielle : "pgvector" ou "qdrant"
    vector_backend: str = "pgvector"
    qdrant_url: str = "http://localhost:6333"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:3b-instruct"
    embed_model: str = "bge-m3"
    embed_dim: int = 1024

    # API : clés au format "cle:utilisateur:role" séparées par des virgules.
    # Exemple : API_KEYS=cle-tech-123:ali:technicien,cle-chef-456:sara:chef_equipe
    # Les rôles sont attribués ICI, côté serveur : le client ne choisit jamais son rôle.
    api_keys: str = ""

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()