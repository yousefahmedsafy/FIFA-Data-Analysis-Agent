import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field 
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    # llms api keys
    GOOGLE_API_KEY: str = Field(default="", env="GOOGLE_API_KEY") 
    model_name: str = Field(default="gemini-3.5-flash", env="MODEL_NAME")
        # SQLite database
    SQLITE_DB_PATH: str = Field(default="data/fifa.db", env="SQLITE_DB_PATH")
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )
    @property
    def DATABASE_URL(self) -> str:
        return f"sqlite:///{self.SQLITE_DB_PATH}"

    @property
    def SQLITE_PATH(self) -> str:
        return self.SQLITE_DB_PATH

settings = Settings()

def  get_settings()-> Settings:
    load_dotenv(override=True)
    return Settings()
