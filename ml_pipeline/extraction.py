"""
Field extraction and mapping using LLM
Extracts structured fields from unstructured text using LangChain and LLM
"""
import re
import json
from typing import Dict, Optional, Tuple
from datetime import datetime
import logging
from dateutil import parser as date_parser

logger = logging.getLogger(__name__)


class FieldExtractor:
    """
    Extracts structured fields from unstructured receipt text
    
    Fields to extract:
    - vendor_name: Name of the merchant/vendor
    - transaction_date: Date of transaction
    - amount: Total amount spent
    - currency: Currency code (USD, EUR, etc.)
    - category: Expense category
    - description: Brief description
    - items: Line items from receipt
    - payment_method: Method of payment
    """
    
    def __init__(self):
        """Initialize field extractor with patterns"""
        self.currency_patterns = {
            'USD': [r'\$', r'USD'],
            'EUR': [r'€', r'EUR'],
            'GBP': [r'£', r'GBP'],
            'INR': [r'₹', r'INR'],
            'JPY': [r'¥', r'JPY'],
            'CNY': [r'¥', r'CNY']
        }
        
        self.amount_patterns = [
            r'(?:total|amount|subtotal|price|balance due|total due|total amount)[\s:]*[\$]?\s*([\d,]+\.?\d{0,2})',
            r'[\$]\s*([\d,]+\.?\d{2})',  # Dollar with 2 decimals
            r'([\d]+\.[\d]{2})\s*(?:USD|usd)',  # Number with USD
            r'(?:Rs\.?|₹)\s*([\d,]+\.?\d*)',
            r'(?:€)\s*([\d,]+\.?\d*)',
            r'(?:£)\s*([\d,]+\.?\d*)',
            r'(?:^|\n)\s*([\d]{1,5}\.[\d]{2})\s*(?:USD)?\s*(?:$|\n)',  # Amount on own line
            r'([0-9]{1,5}\.[0-9]{2})',  # Generic decimal format (most receipts)
        ]
        
        self.date_patterns = [
            r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            r'(\d{4}[/-]\d{1,2}[/-]\d{1,2})',
            r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]?\s+(\d{1,2})[,\s]+(\d{4})',
        ]
    
    def extract_amount(self, text: str) -> Tuple[Optional[float], str]:
        """
        Extract transaction amount from text
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (amount, currency)
        """
        text_upper = text.upper()
        
        # Detect currency
        detected_currency = 'USD'  # Default
        for currency, patterns in self.currency_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_upper):
                    detected_currency = currency
                    break
        
        # Extract amount
        for pattern in self.amount_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                # Get the largest amount as likely to be total
                amounts = [float(m.replace(',', '')) for m in matches]
                amount = max(amounts)
                
                logger.info(f"Extracted amount: {amount} {detected_currency}")
                return amount, detected_currency
        
        logger.warning("Could not extract amount from text")
        return None, detected_currency
    
    def extract_date(self, text: str) -> Optional[datetime]:
        """
        Extract transaction date from text
        
        Args:
            text: Input text
            
        Returns:
            Datetime object or None
        """
        # Try common date patterns first
        for pattern in self.date_patterns:
            matches = re.findall(pattern, text)
            if matches:
                try:
                    date_str = matches[0]
                    if isinstance(date_str, tuple):
                        date_str = ' '.join(date_str)
                    
                    parsed_date = date_parser.parse(date_str, fuzzy=True)
                    logger.info(f"Extracted date: {parsed_date}")
                    return parsed_date
                except:
                    continue
        
        # Fallback: use today's date
        logger.warning("Could not extract date, using current date")
        return datetime.now()
    
    def extract_vendor_name(self, text: str) -> Optional[str]:
        """
        Extract vendor/merchant name from text
        
        Args:
            text: Input text
            
        Returns:
            Vendor name
        """
        lines = text.split('\n')
        
        # Vendor name is usually in the first few lines
        for i, line in enumerate(lines[:8]):
            line = line.strip()
            if line and len(line) > 2 and len(line) < 100:
                # Skip lines that are pure numbers, amounts, or dates
                if not re.search(r'^[\d\s\$£€₹.,-]*$', line):  # Skip numeric lines
                    if not re.search(r'(\d{1,2}[/-]\d{1,2})', line):  # Skip date-like lines
                        if len([c for c in line if c.isalpha()]) > 2:  # At least 3 letters
                            vendor = line.strip()
                            if vendor and vendor not in ['Store', 'Store Num']:
                                logger.info(f"Extracted vendor name: {vendor}")
                                return vendor
        
        logger.warning("Could not extract vendor name")
        return "Unknown Vendor"
    
    def extract_items(self, text: str) -> list:
        """
        Extract line items from receipt
        
        Args:
            text: Input text
            
        Returns:
            List of items
        """
        items = []
        lines = text.split('\n')
        
        # Look for items (usually contain amount)
        for line in lines:
            # Lines with items typically have text followed by amount
            if re.search(r'.*\d+\.?\d*', line) and len(line) > 5:
                item_text = re.sub(r'\s*[\$£€₹]?\s*[\d,]+\.?\d*\s*$', '', line)
                if item_text.strip():
                    items.append(item_text.strip())
        
        logger.info(f"Extracted {len(items)} items")
        return items
    
    def categorize_expense(self, vendor_name: str, text: str) -> str:
        """
        Categorize expense based on vendor and text content
        
        Args:
            vendor_name: Vendor name
            text: Receipt text
            
        Returns:
            Category
        """
        vendor_lower = vendor_name.lower()
        text_lower = text.lower()
        
        # Category keywords
        categories = {
            'Food & Dining': ['restaurant', 'cafe', 'food', 'pizza', 'burger', 'coffee', 'dining', 'bistro', 'bakery', 'deli'],
            'Travel': ['hotel', 'airline', 'flight', 'taxi', 'uber', 'booking', 'airbnb', 'travel', 'resort'],
            'Transportation': ['gas', 'fuel', 'parking', 'transit', 'bus', 'train', 'car', 'vehicle'],
            'Shopping': ['store', 'shop', 'mall', 'retail', 'market', 'supermarket', 'amazon', 'clothing'],
            'Entertainment': ['movie', 'cinema', 'theater', 'concert', 'game', 'entertainment', 'show'],
            'Medical': ['pharmacy', 'doctor', 'hospital', 'medical', 'clinic', 'health', 'medicine'],
            'Accommodation': ['hotel', 'resort', 'airbnb', 'motel', 'inn'],
            'Utilities': ['electric', 'water', 'gas', 'internet', 'phone', 'utility'],
        }
        
        # Check vendor name and text for keywords
        combined_text = vendor_lower + ' ' + text_lower
        
        for category, keywords in categories.items():
            for keyword in keywords:
                if keyword in combined_text:
                    logger.info(f"Categorized as: {category}")
                    return category
        
        logger.info("Categorized as: Other")
        return "Other"
    
    def extract_fields(self, text: str) -> Dict:
        """
        Complete field extraction pipeline
        
        Args:
            text: Raw OCR text from receipt
            
        Returns:
            Dictionary with extracted fields
        """
        logger.info("Starting field extraction pipeline")
        
        vendor_name = self.extract_vendor_name(text)
        amount, currency = self.extract_amount(text)
        transaction_date = self.extract_date(text)
        items = self.extract_items(text)
        category = self.categorize_expense(vendor_name, text)
        
        extracted_data = {
            'vendor_name': vendor_name or 'Unknown',
            'amount': amount,
            'currency': currency,
            'transaction_date': transaction_date,
            'items': items,
            'category': category,
            'description': '',
            'payment_method': 'Other',
            'extracted_fields': {
                'vendor_name_confidence': 0.8 if vendor_name else 0.0,
                'amount_confidence': 0.8 if amount else 0.0,
                'date_confidence': 0.8,
                'category_confidence': 0.7
            }
        }
        
        logger.info(f"Field extraction completed: {extracted_data['vendor_name']}, "
                   f"{extracted_data['amount']} {extracted_data['currency']}")
        
        return extracted_data


class DataNormalizer:
    """
    Normalize and standardize extracted data
    """
    
    @staticmethod
    def normalize_amount(amount: float, currency: str = 'USD') -> float:
        """
        Normalize amount (ensure proper decimal places)
        
        Args:
            amount: Amount value
            currency: Currency code
            
        Returns:
            Normalized amount
        """
        return round(float(amount), 2)
    
    @staticmethod
    def normalize_currency(currency: str) -> str:
        """
        Normalize currency code
        
        Args:
            currency: Currency code or symbol
            
        Returns:
            Normalized 3-letter currency code
        """
        currency_map = {
            '$': 'USD',
            '€': 'EUR',
            '£': 'GBP',
            '₹': 'INR',
            '¥': 'JPY',
            'CNY': 'CNY'
        }
        
        return currency_map.get(currency, currency.upper())
    
    @staticmethod
    def normalize_date(date: datetime) -> datetime:
        """
        Normalize date to standard format
        
        Args:
            date: Date object
            
        Returns:
            Normalized datetime
        """
        return date.replace(hour=0, minute=0, second=0, microsecond=0)
    
    @staticmethod
    def normalize_vendor_name(vendor_name: str) -> str:
        """
        Normalize vendor name
        
        Args:
            vendor_name: Vendor name
            
        Returns:
            Normalized vendor name
        """
        # Remove extra whitespace
        vendor_name = ' '.join(vendor_name.split())
        
        # Capitalize properly
        vendor_name = vendor_name.title()
        
        return vendor_name
