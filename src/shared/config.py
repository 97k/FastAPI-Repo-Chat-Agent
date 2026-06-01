from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    groq_api_key: str = ""
    gemini_api_key: str = ""
    groq_model: str = "gemini/gemini-2.5-flash"#"gemini/gemini-3-flash-preview"#"gemini/gemini-3.5-flash"
    neo4j_auth: str = "neo4j/password"
    
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

settings = Settings()
