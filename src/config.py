"""
Configuration settings for Clinical Insights Assistant.
"""
import os
from typing import Optional


class Config:
    """Application configuration."""
    
    # API Keys
    OPENAI_API_KEY: Optional[str] = os.getenv('OPENAI_API_KEY')
    
    # LLM Settings
    LLM_MODEL: str = os.getenv('LLM_MODEL', 'gpt-3.5-turbo')
    LLM_TEMPERATURE: float = float(os.getenv('LLM_TEMPERATURE', '0.7'))
    LLM_MAX_TOKENS: int = int(os.getenv('LLM_MAX_TOKENS', '1500'))
    
    # Data Settings
    MAX_ANALYSIS_PATIENTS: int = int(os.getenv('MAX_ANALYSIS_PATIENTS', '5000'))
    DATA_CACHE_DIR: str = os.getenv('DATA_CACHE_DIR', './data')
    
    # Logging
    LOG_LEVEL: str = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE: str = os.getenv('LOG_FILE', './logs/app.log')
    
    # Analysis Thresholds
    COMPLIANCE_THRESHOLD: float = 75.0
    OUTCOME_STD_THRESHOLD: float = 2.0
    EFFICACY_THRESHOLD: float = 60.0
    ADVERSE_RISK_HIGH: float = 0.15
    
    # Streamlit Settings
    STREAMLIT_THEME: str = 'light'
    STREAMLIT_WIDE_MODE: bool = True
    
    @classmethod
    def validate(cls) -> bool:
        """Validate required configuration."""
        # GenAI is optional but warn if not available
        if not cls.OPENAI_API_KEY:
            print("Warning: OPENAI_API_KEY not set. GenAI features will be disabled.")
        
        return True


# Create logs directory if needed
os.makedirs(Config.DATA_CACHE_DIR, exist_ok=True)
os.makedirs(os.path.dirname(Config.LOG_FILE), exist_ok=True)
