"""
Application configuration and settings
"""
import os
from dotenv import load_dotenv
from typing import List

load_dotenv()


class Settings:
    """Application settings"""
    
    # Database
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", 
        "postgresql://postgres:password@localhost/expense_db"
    )
    
    # OCR Configuration
    OCR_LANGUAGES: List[str] = ["en"]  # Can add more languages
    OCR_CONFIDENCE_THRESHOLD: float = 0.5
    # Default to tesseract (lightweight) to avoid heavy model downloads in constrained containers.
    OCR_ENGINE: str = os.getenv("OCR_ENGINE", "tesseract")  # easyocr or tesseract
    
    # LLM Configuration
    LLM_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
    LLM_TEMPERATURE: float = 0.3
    
    # File Upload
    UPLOAD_DIR: str = "./uploads"
    ALLOWED_EXTENSIONS: List[str] = ["jpg", "jpeg", "png", "pdf"]
    MAX_FILE_SIZE_MB: int = 10
    
    # Expense Categories
    EXPENSE_CATEGORIES: List[str] = [
        "Food & Dining",
        "Travel",
        "Accommodation",
        "Transportation",
        "Entertainment",
        "Shopping",
        "Utilities",
        "Medical",
        "Office Supplies",
        "Other"
    ]
    
    # Data Validation
    MIN_AMOUNT: float = 0.01
    MAX_AMOUNT: float = 100000.00
    CURRENCY_SYMBOLS: List[str] = ["$", "€", "£", "¥", "₹", "₽"]
    
    # API Configuration
    API_TITLE: str = "AI Expense Claim Processing"
    API_VERSION: str = "1.0.0"
    API_DESCRIPTION: str = "AI-powered receipt and expense processing system"
    
    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    # Fields to extract from receipts
    EXTRACTION_FIELDS: List[str] = [
        "vendor_name",
        "transaction_date",
        "amount",
        "currency",
        "category",
        "description",
        "items",
        "payment_method"
    ]
    
    # Date formats to try during parsing
    DATE_FORMATS: List[str] = [
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%B %d, %Y",
        "%b %d, %Y",
        "%d %B %Y",
    ]


settings = Settings()
