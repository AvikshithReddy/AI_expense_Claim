"""
Data validation and quality assurance module
Validates extracted data for completeness and accuracy
"""
from typing import Dict, Tuple, List
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class DataValidator:
    """
    Validates extracted expense data for quality and completeness
    
    Validation checks:
    - Required fields present
    - Data type correctness
    - Value range validation
    - Logical consistency
    """
    
    def __init__(self, min_amount: float = 0.01, max_amount: float = 100000.00):
        """
        Initialize validator with constraints
        
        Args:
            min_amount: Minimum valid amount
            max_amount: Maximum valid amount
        """
        self.min_amount = min_amount
        self.max_amount = max_amount
        self.validation_errors = []
        self.validation_warnings = []
    
    def validate_vendor_name(self, vendor_name: str) -> Tuple[bool, str]:
        """
        Validate vendor name
        
        Args:
            vendor_name: Vendor name
            
        Returns:
            Tuple of (is_valid, message)
        """
        if not vendor_name:
            return False, "Vendor name is required"
        
        if len(vendor_name) < 2:
            return False, "Vendor name is too short"
        
        if len(vendor_name) > 255:
            return False, "Vendor name is too long"
        
        return True, "Vendor name is valid"
    
    def validate_amount(self, amount: float, currency: str) -> Tuple[bool, str]:
        """
        Validate transaction amount
        
        Args:
            amount: Transaction amount
            currency: Currency code
            
        Returns:
            Tuple of (is_valid, message)
        """
        if amount is None:
            return True, "Amount not detected but can be edited manually"
        
        if not isinstance(amount, (int, float)):
            return False, f"Amount must be numeric, got {type(amount)}"
        
        if amount < self.min_amount and amount > 0:
            return True, f"Amount {amount} is small but acceptable"
        
        if amount > self.max_amount:
            return False, f"Amount {amount} exceeds maximum {self.max_amount}"
        
        if amount == 0:
            return False, "Amount cannot be zero"
        
        return True, "Amount is valid"
    
    def validate_date(self, date: datetime) -> Tuple[bool, str]:
        """
        Validate transaction date
        
        Args:
            date: Transaction date
            
        Returns:
            Tuple of (is_valid, message)
        """
        if date is None:
            return False, "Date is required"
        
        if not isinstance(date, datetime):
            return False, f"Date must be datetime, got {type(date)}"
        
        # Check if date is in the future (shouldn't be)
        if date > datetime.now():
            return False, f"Date {date} is in the future"
        
        # Check if date is too old (more than 7 years)
        from datetime import timedelta
        if date < datetime.now() - timedelta(days=365*7):
            return False, f"Date {date} is too old (more than 7 years)"
        
        return True, "Date is valid"
    
    def validate_currency(self, currency: str) -> Tuple[bool, str]:
        """
        Validate currency code
        
        Args:
            currency: Currency code (3-letter)
            
        Returns:
            Tuple of (is_valid, message)
        """
        valid_currencies = ['USD', 'EUR', 'GBP', 'JPY', 'INR', 'CNY', 'AUD', 'CAD']
        
        if not currency:
            return False, "Currency is required"
        
        if len(currency) != 3:
            return False, f"Currency code must be 3 letters, got '{currency}'"
        
        if currency not in valid_currencies:
            return False, f"Currency '{currency}' is not supported"
        
        return True, "Currency is valid"
    
    def validate_category(self, category: str) -> Tuple[bool, str]:
        """
        Validate expense category
        
        Args:
            category: Expense category
            
        Returns:
            Tuple of (is_valid, message)
        """
        valid_categories = [
            'Food & Dining',
            'Travel',
            'Accommodation',
            'Transportation',
            'Entertainment',
            'Shopping',
            'Utilities',
            'Medical',
            'Office Supplies',
            'Other'
        ]
        
        if not category:
            return False, "Category is required"
        
        if category not in valid_categories:
            return False, f"Category '{category}' is not valid"
        
        return True, "Category is valid"
    
    def validate_expense_data(self, expense_data: Dict) -> Tuple[bool, Dict]:
        """
        Validate complete expense data
        
        Args:
            expense_data: Extracted expense data
            
        Returns:
            Tuple of (is_valid, validation_report)
        """
        self.validation_errors = []
        self.validation_warnings = []
        
        validation_report = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'field_validations': {}
        }
        
        # Validate required fields (vendor_name is the only truly required field)
        # Amount, date, and currency can be filled manually if needed
        required_fields = ['vendor_name']
        
        for field in required_fields:
            if field not in expense_data or not expense_data[field]:
                self.validation_errors.append(f"Missing required field: {field}")
                validation_report['is_valid'] = False
        
        # Validate each field
        if 'vendor_name' in expense_data:
            valid, msg = self.validate_vendor_name(expense_data['vendor_name'])
            validation_report['field_validations']['vendor_name'] = {'valid': valid, 'message': msg}
            if not valid:
                self.validation_errors.append(msg)
                validation_report['is_valid'] = False
        
        if 'amount' in expense_data:
            valid, msg = self.validate_amount(
                expense_data['amount'],
                expense_data.get('currency', 'USD')
            )
            validation_report['field_validations']['amount'] = {'valid': valid, 'message': msg}
            if not valid:
                self.validation_errors.append(msg)
                validation_report['is_valid'] = False
        
        if 'transaction_date' in expense_data:
            valid, msg = self.validate_date(expense_data['transaction_date'])
            validation_report['field_validations']['transaction_date'] = {'valid': valid, 'message': msg}
            if not valid:
                self.validation_errors.append(msg)
                validation_report['is_valid'] = False
        
        if 'currency' in expense_data:
            valid, msg = self.validate_currency(expense_data['currency'])
            validation_report['field_validations']['currency'] = {'valid': valid, 'message': msg}
            if not valid:
                self.validation_errors.append(msg)
                validation_report['is_valid'] = False
        
        if 'category' in expense_data:
            valid, msg = self.validate_category(expense_data['category'])
            validation_report['field_validations']['category'] = {'valid': valid, 'message': msg}
            if not valid:
                self.validation_warnings.append(msg)
        
        validation_report['errors'] = self.validation_errors
        validation_report['warnings'] = self.validation_warnings
        
        log_level = "INFO" if validation_report['is_valid'] else "ERROR"
        logger.log(
            logging.ERROR if not validation_report['is_valid'] else logging.INFO,
            f"Validation {'passed' if validation_report['is_valid'] else 'failed'}: "
            f"{len(self.validation_errors)} errors, {len(self.validation_warnings)} warnings"
        )
        
        return validation_report['is_valid'], validation_report


class QualityAssurance:
    """
    Quality assurance and data consistency checks
    """
    
    @staticmethod
    def check_extraction_confidence(expense_data: Dict, min_confidence: float = 0.7) -> Tuple[bool, str]:
        """
        Check overall extraction confidence
        
        Args:
            expense_data: Extracted expense data
            min_confidence: Minimum acceptable confidence
            
        Returns:
            Tuple of (is_acceptable, message)
        """
        if 'extracted_fields' not in expense_data:
            return False, "No extraction confidence data"
        
        confidences = expense_data['extracted_fields'].values()
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        
        is_acceptable = avg_confidence >= min_confidence
        message = f"Average extraction confidence: {avg_confidence:.2f}"
        
        logger.info(f"QA: {message} (acceptable: {is_acceptable})")
        return is_acceptable, message
    
    @staticmethod
    def check_data_completeness(expense_data: Dict) -> Tuple[float, str]:
        """
        Check data completeness percentage
        
        Args:
            expense_data: Extracted expense data
            
        Returns:
            Tuple of (completeness_percentage, message)
        """
        required_fields = ['vendor_name', 'amount', 'currency', 'transaction_date', 'category']
        optional_fields = ['description', 'items', 'payment_method']
        
        filled_required = sum(1 for f in required_fields if f in expense_data and expense_data[f])
        filled_optional = sum(1 for f in optional_fields if f in expense_data and expense_data[f])
        
        completeness = ((filled_required / len(required_fields)) + 
                       (filled_optional / len(optional_fields)) * 0.5) / 1.5
        completeness = min(100, completeness * 100)
        
        message = f"Data completeness: {completeness:.1f}%"
        logger.info(f"QA: {message}")
        
        return completeness, message
