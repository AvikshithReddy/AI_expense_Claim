"""
SQLAlchemy ORM models for the database
"""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, Boolean, Enum, JSON, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
import enum

Base = declarative_base()


class ProcessingStatus(str, enum.Enum):
    """Processing status states"""
    UPLOADED = "uploaded"
    PREPROCESSING = "preprocessing"
    OCR_EXTRACTION = "ocr_extraction"
    CANDIDATE_MINING = "candidate_mining"
    EXTRACTION_DECISION = "extraction_decision"
    NORMALIZATION = "normalization"
    VALIDATION = "validation"
    PROCESSED = "processed"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


class ExtractionMethod(str, enum.Enum):
    """Extraction method used"""
    NO_LLM = "no_llm"  # Rules-based only
    TEXT_LLM = "text_llm"  # Text input to LLM
    VISION_LLM = "vision_llm"  # Image input to LLM


class ExpenseCategory(str, enum.Enum):
    """Expense categories"""
    FOOD_DINING = "Food & Dining"
    TRAVEL = "Travel"
    ACCOMMODATION = "Accommodation"
    TRANSPORTATION = "Transportation"
    ENTERTAINMENT = "Entertainment"
    SHOPPING = "Shopping"
    UTILITIES = "Utilities"
    MEDICAL = "Medical"
    OFFICE_SUPPLIES = "Office Supplies"
    OTHER = "Other"


class PaymentMethod(str, enum.Enum):
    """Payment methods"""
    CASH = "Cash"
    CREDIT_CARD = "Credit Card"
    DEBIT_CARD = "Debit Card"
    DIGITAL_WALLET = "Digital Wallet"
    BANK_TRANSFER = "Bank Transfer"
    OTHER = "Other"


class Receipt(Base):
    """Receipt model for raw file storage and processing tracking"""
    __tablename__ = "receipts"
    
    id = Column(Integer, primary_key=True, index=True)
    receipt_id = Column(String(36), unique=True, nullable=False, index=True)  # UUID
    
    # File Information
    original_filename = Column(String(255), nullable=False)
    file_path = Column(String(255), nullable=False)
    file_type = Column(String(10), nullable=False)  # pdf, jpg, png
    file_size_bytes = Column(Integer, nullable=True)
    
    # Processing Status
    status = Column(Enum(ProcessingStatus), default=ProcessingStatus.UPLOADED, nullable=False, index=True)
    
    # Extracted Content
    raw_text = Column(Text, nullable=True)  # From PDF text or OCR
    ocr_text = Column(Text, nullable=True)  # From OCR specifically
    text_source = Column(String(50), nullable=True)  # "pdf_text" or "ocr"
    
    # Quality Metrics
    ocr_confidence = Column(Float, nullable=True)
    text_quality_score = Column(Float, nullable=True)
    
    # Candidates from mining
    candidates = Column(JSON, nullable=True)  # {dates:[], totals:[], merchants:[], ...}
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    
    def __repr__(self):
        return f"<Receipt(id={self.id}, receipt_id={self.receipt_id}, status={self.status})>"


class Expense(Base):
    """Expense model for storing processed/normalized expense data"""
    __tablename__ = "expenses"
    
    id = Column(Integer, primary_key=True, index=True)
    receipt_id = Column(Integer, ForeignKey("receipts.id"), nullable=False, index=True)
    
    # Vendor/Merchant Information
    vendor_name = Column(String(255), nullable=False, index=True)
    vendor_category = Column(String(100), nullable=True)
    
    # Transaction Details (normalized)
    amount = Column(Float, nullable=True, index=True)
    subtotal = Column(Float, nullable=True)
    tax = Column(Float, nullable=True)
    tip = Column(Float, nullable=True)
    currency = Column(String(3), default="USD", nullable=False)
    transaction_date = Column(DateTime, nullable=True, index=True)
    
    # Expense Classification
    expense_category = Column(
        Enum(ExpenseCategory),
        default=ExpenseCategory.OTHER,
        nullable=False,
        index=True
    )
    payment_method = Column(
        Enum(PaymentMethod),
        default=PaymentMethod.OTHER,
        nullable=True
    )
    
    # Description and Items
    description = Column(Text, nullable=True)
    line_items = Column(JSON, nullable=True)  # Array of line items with descriptions/amounts
    
    # Processing Information
    extraction_method = Column(Enum(ExtractionMethod), nullable=True)
    extraction_confidence = Column(Float, default=0.0, nullable=False)
    is_validated = Column(Boolean, default=False, nullable=False)
    validation_notes = Column(Text, nullable=True)
    warnings = Column(JSON, nullable=True)  # Array of warning messages
    
    # Raw Data
    raw_json = Column(JSON, nullable=True)  # Raw extraction output before normalization
    extracted_text = Column(Text, nullable=True)  # Original extracted text
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    
    def __repr__(self):
        return f"<Expense(id={self.id}, vendor={self.vendor_name}, amount={self.amount}, date={self.transaction_date})>"


class ExtractionLog(Base):
    """Log for tracking extraction processing"""
    __tablename__ = "extraction_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    expense_id = Column(Integer, nullable=False, index=True)
    
    # Processing Steps
    preprocessing_status = Column(String(50), default="pending")
    ocr_status = Column(String(50), default="pending")
    extraction_status = Column(String(50), default="pending")
    validation_status = Column(String(50), default="pending")
    
    # Processing Details
    preprocessing_time_ms = Column(Float, nullable=True)
    ocr_time_ms = Column(Float, nullable=True)
    extraction_time_ms = Column(Float, nullable=True)
    total_processing_time_ms = Column(Float, nullable=True)
    
    # Errors and Warnings
    errors = Column(Text, nullable=True)
    warnings = Column(Text, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    
    def __repr__(self):
        return f"<ExtractionLog(id={self.id}, expense_id={self.expense_id})>"


class User(Base):
    """User model for future multi-user support"""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    
    is_active = Column(Boolean, default=True)
    is_admin = Column(Boolean, default=False)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    
    def __repr__(self):
        return f"<User(id={self.id}, username={self.username}, email={self.email})>"
