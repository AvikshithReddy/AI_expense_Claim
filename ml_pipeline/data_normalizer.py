"""
Data Normalization: Standardize extracted data for analytics
Handles dates, money, currency, merchant canonicalization
"""
import logging
import re
from datetime import datetime
from decimal import Decimal
from typing import Dict, Optional, Any
from rapidfuzz import fuzz
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


class DataNormalizer:
    """
    Normalize extracted data to standard formats
    """
    
    # Merchant cleanup
    MERCHANT_CHAINS = {
        'starbucks': ['STARBUCKS', 'SBUX', 'STARBUCK'],
        'mcdonald': ['MCDONALDS', 'MCDS', "MCDONALD'S"],
        'subway': ['SUBWAY SANDWICH', 'SUBWAY SUB', 'SUBWAY'],
        'walmart': ['WALMART', 'WAL-MART', 'WALMART SUPERCENTER'],
        'target': ['TARGET', 'TARGET STORE'],
        'whole foods': ['WHOLE FOODS', 'WHOLE FOODS MARKET'],
        'whole_foods_market': ['WHOLE FOODS MARKET']
    }
    
    def __init__(self):
        self.min_confidence_normalize = 0.5
    
    def normalize(self, extracted_data: Dict, db: Optional[Session] = None) -> Dict:
        """
        Normalize all extracted fields to standard formats
        
        Args:
            extracted_data: Raw extracted data from LLM/rules
            db: Database session for merchant lookup (optional)
            
        Returns:
            Normalized data ready for database storage
        """
        logger.info("Normalizing extracted data")
        
        normalized = {
            'vendor_name': self._normalize_merchant(
                extracted_data.get('vendor_name', ''),
                db
            ),
            'vendor_category': extracted_data.get('vendor_category'),
            'transaction_date': self._normalize_date(extracted_data.get('transaction_date')),
            'amount': self._normalize_money(extracted_data.get('amount')),
            'subtotal': self._normalize_money(extracted_data.get('subtotal')),
            'tax': self._normalize_money(extracted_data.get('tax')),
            'tip': self._normalize_money(extracted_data.get('tip')),
            'currency': self._normalize_currency(extracted_data.get('currency', 'USD')),
            'description': extracted_data.get('description'),
            'line_items': self._normalize_line_items(extracted_data.get('line_items')),
        }
        
        # Calculate derived fields
        if normalized['amount'] is None and normalized['subtotal'] is not None:
            normalized['amount'] = self._calculate_total(
                normalized['subtotal'],
                normalized['tax'],
                normalized['tip']
            )
        
        logger.info(f"✓ Normalized: {normalized['vendor_name']}, "
                   f"${normalized['amount']}, {normalized['transaction_date']}")
        
        return normalized
    
    def _normalize_merchant(self, merchant_name: str, db: Optional[Session] = None) -> str:
        """
        Normalize merchant name: cleanup, canonicalize, fuzzy match
        """
        if not merchant_name:
            return "Unknown"
        
        # Clean
        name = merchant_name.strip().upper()
        
        # Remove common suffixes
        name = re.sub(r'\s+(STORE|LOCATION|BRANCH|LLC|INC|CORP|LTD|CO)\.?\s*$', '', name)
        name = re.sub(r'#\d+', '', name)  # Remove store numbers
        name = re.sub(r'\d{3}-\d{3}-\d{4}', '', name)  # Remove phone
        
        # Fuzzy match against known chains
        for canonical, aliases in self.MERCHANT_CHAINS.items():
            for alias in aliases:
                if fuzz.ratio(name, alias.upper()) > 80:
                    return canonical.replace('_', ' ').title()
        
        # Titlecase and return
        return name.title().strip()
    
    def _normalize_date(self, date_value: Any) -> Optional[str]:
        """
        Normalize date to YYYY-MM-DD format
        
        Args:
            date_value: Can be datetime, string, or None
            
        Returns:
            ISO format string (YYYY-MM-DD) or None
        """
        if date_value is None:
            return None
        
        try:
            if isinstance(date_value, datetime):
                return date_value.strftime('%Y-%m-%d')
            
            if isinstance(date_value, str):
                # Try to parse
                from dateutil import parser
                parsed = parser.parse(date_value)
                return parsed.strftime('%Y-%m-%d')
            
            return None
        except Exception as e:
            logger.warning(f"Date normalization failed for {date_value}: {e}")
            return None
    
    def _normalize_money(self, amount: Any) -> Optional[Decimal]:
        """
        Normalize monetary amount to Decimal(10,2)
        
        Args:
            amount: Can be float, int, string, or None
            
        Returns:
            Decimal with 2 decimal places or None
        """
        if amount is None or amount == '':
            return None
        
        try:
            if isinstance(amount, (int, float)):
                value = Decimal(str(amount))
            elif isinstance(amount, str):
                # Remove currency symbols and whitespace
                cleaned = re.sub(r'[$€£¥₹\s,]', '', amount)
                cleaned = cleaned.replace(',', '.')
                value = Decimal(cleaned)
            else:
                return None
            
            # Quantize to 2 decimal places
            return value.quantize(Decimal('0.01'))
            
        except Exception as e:
            logger.warning(f"Money normalization failed for {amount}: {e}")
            return None
    
    def _normalize_currency(self, currency: str) -> str:
        """Normalize currency to ISO 4217 code"""
        if not currency:
            return 'USD'
        
        currency = currency.upper().strip()
        
        # Map symbols to codes
        symbol_map = {
            '$': 'USD',
            '€': 'EUR',
            '£': 'GBP',
            '¥': 'JPY',
            '₹': 'INR',
            'C$': 'CAD',
            'A$': 'AUD'
        }
        
        if currency in symbol_map:
            return symbol_map[currency]
        
        # Validate ISO code (3 letters)
        if len(currency) == 3 and currency.isalpha():
            return currency
        
        # Default
        logger.warning(f"Unknown currency: {currency}, defaulting to USD")
        return 'USD'
    
    def _normalize_line_items(self, line_items: Any) -> Optional[list]:
        """Normalize line items list"""
        if line_items is None:
            return None
        
        if isinstance(line_items, str):
            # Try to parse as JSON or delimited list
            import json
            try:
                return json.loads(line_items)
            except:
                return [item.strip() for item in line_items.split(',') if item.strip()]
        
        if isinstance(line_items, list):
            return line_items
        
        return None
    
    def _calculate_total(self, 
                        subtotal: Optional[Decimal],
                        tax: Optional[Decimal],
                        tip: Optional[Decimal]) -> Optional[Decimal]:
        """Calculate total from components"""
        if subtotal is None:
            return None
        
        total = subtotal
        if tax:
            total += tax
        if tip:
            total += tip
        
        return total


class DataValidator:
    """
    Validate normalized data with business rules
    """
    
    def __init__(self):
        self.tolerance = Decimal('0.50')  # $0.50 tolerance for math checks
    
    def validate(self, normalized_data: Dict) -> Dict:
        """
        Validate normalized data
        
        Returns:
            {
                'is_valid': bool,
                'errors': [str],
                'warnings': [str]
            }
        """
        logger.info("Validating normalized data")
        
        result = {
            'is_valid': True,
            'errors': [],
            'warnings': []
        }
        
        # Check vendor
        if not normalized_data.get('vendor_name') or normalized_data['vendor_name'] == 'Unknown':
            result['errors'].append('Vendor name is missing or unknown')
        
        # Check amount
        amount = normalized_data.get('amount')
        if amount is None:
            if not (normalized_data.get('subtotal') and normalized_data.get('tax')):
                result['errors'].append('Amount or subtotal+tax is required')
        else:
            if amount <= 0 or amount > Decimal('1000000'):
                result['errors'].append(f'Amount out of range: {amount}')
        
        # Check date
        date = normalized_data.get('transaction_date')
        if date is None:
            result['warnings'].append('Transaction date is missing')
        else:
            try:
                # Check if date is reasonable
                from datetime import datetime, timedelta
                parsed = datetime.strptime(date, '%Y-%m-%d')
                if parsed > datetime.now():
                    result['warnings'].append('Future transaction date')
                if parsed < datetime.now() - timedelta(days=365*5):
                    result['warnings'].append('Very old transaction date')
            except:
                result['errors'].append('Invalid date format')
        
        # Check math: subtotal + tax + tip ≈ total
        subtotal = normalized_data.get('subtotal')
        tax = normalized_data.get('tax')
        tip = normalized_data.get('tip')
        total = normalized_data.get('amount')
        
        if subtotal and total:
            calculated_total = subtotal
            if tax:
                calculated_total += tax
            if tip:
                calculated_total += tip
            
            diff = abs(total - calculated_total)
            if diff > self.tolerance:
                result['warnings'].append(
                    f'Math mismatch: subtotal({subtotal}) + tax({tax}) + tip({tip}) '
                    f'!= total({total}) (diff: {diff})'
                )
        
        # Currency
        currency = normalized_data.get('currency')
        if not currency or len(currency) != 3:
            result['errors'].append(f'Invalid currency: {currency}')
        
        # Set validity
        result['is_valid'] = len(result['errors']) == 0
        
        if result['is_valid']:
            logger.info("✓ Validation passed")
        else:
            logger.warning(f"✗ Validation failed: {result['errors']}")
        
        return result
