"""
Pydantic schemas for request/response validation
"""
from pydantic import BaseModel, Field, validator
from datetime import datetime
from typing import Optional, List
from enum import Enum


class ExpenseCategoryEnum(str, Enum):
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


class PaymentMethodEnum(str, Enum):
    """Payment methods"""
    CASH = "Cash"
    CREDIT_CARD = "Credit Card"
    DEBIT_CARD = "Debit Card"
    DIGITAL_WALLET = "Digital Wallet"
    BANK_TRANSFER = "Bank Transfer"
    OTHER = "Other"


class ExpenseBase(BaseModel):
    """Base schema for expense data"""
    vendor_name: str = Field(..., min_length=1, max_length=255)
    vendor_category: Optional[str] = Field(None, max_length=100)
    amount: Optional[float] = Field(None, gt=0)  # Now optional - can be edited manually
    currency: str = Field(default="USD", min_length=3, max_length=3)
    transaction_date: Optional[datetime] = None  # Now optional - can use current date
    expense_category: ExpenseCategoryEnum = ExpenseCategoryEnum.OTHER
    payment_method: Optional[PaymentMethodEnum] = None
    description: Optional[str] = None
    line_items: Optional[List] = None


class ExpenseCreate(ExpenseBase):
    """Schema for creating an expense"""
    image_path: Optional[str] = None
    extracted_text: Optional[str] = None
    extraction_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    is_validated: bool = False


class ExpenseUpdate(BaseModel):
    """Schema for updating an expense"""
    vendor_name: Optional[str] = None
    vendor_category: Optional[str] = None
    amount: Optional[float] = Field(None, gt=0)
    currency: Optional[str] = None
    transaction_date: Optional[datetime] = None
    expense_category: Optional[ExpenseCategoryEnum] = None
    payment_method: Optional[PaymentMethodEnum] = None
    description: Optional[str] = None
    line_items: Optional[List] = None
    is_validated: Optional[bool] = None
    validation_notes: Optional[str] = None


class ExpenseResponse(ExpenseBase):
    """Schema for expense response"""
    id: int
    image_path: Optional[str] = None
    extracted_text: Optional[str] = None
    extraction_confidence: float = 0.0
    is_validated: bool = False
    validation_notes: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True


class ExtractionResult(BaseModel):
    """Schema for extraction results"""
    vendor_name: str
    amount: float
    currency: str
    transaction_date: datetime
    expense_category: ExpenseCategoryEnum
    description: Optional[str]
    items: Optional[List[str]]
    payment_method: Optional[PaymentMethodEnum]
    confidence: float
    extracted_fields: dict


class AnalyticsResponse(BaseModel):
    """Schema for analytics response"""
    total_expenses: int
    total_amount: float
    average_amount: float
    currency: str
    date_range: dict
    by_category: dict
    by_vendor: dict


class MonthlySummary(BaseModel):
    """Schema for monthly expense summary"""
    month: str
    year: int
    total_amount: float
    currency: str
    expense_count: int
    by_category: dict
    by_vendor: dict


class VendorStats(BaseModel):
    """Schema for vendor statistics"""
    vendor_name: str
    total_amount: float
    currency: str
    expense_count: int
    last_transaction_date: datetime
    average_transaction: float
    most_recent: ExpenseResponse


class CategoryStats(BaseModel):
    """Schema for category statistics"""
    category: ExpenseCategoryEnum
    total_amount: float
    currency: str
    expense_count: int
    average_transaction: float
    percentage_of_total: float
