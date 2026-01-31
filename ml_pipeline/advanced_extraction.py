"""
Advanced field extraction with LLM support for perfect accuracy
"""
import re
import json
from typing import Dict, Optional, Tuple, List
from datetime import datetime
import logging
from dateutil import parser as date_parser
import os

logger = logging.getLogger(__name__)

# Try to import LLM support
try:
    from langchain_openai import ChatOpenAI
    from langchain.prompts import PromptTemplate
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False


class AdvancedFieldExtractor:
    """
    Advanced field extraction with both regex and LLM methods
    Uses LLM when available for perfect extraction
    """
    
    def __init__(self, use_llm: bool = True):
        """
        Initialize advanced extractor
        
        Args:
            use_llm: Whether to use LLM if available
        """
        self.use_llm = use_llm and LLM_AVAILABLE
        
        if self.use_llm:
            try:
                api_key = os.getenv('OPENAI_API_KEY')
                if api_key and api_key != 'sk-test-key':
                    self.llm = ChatOpenAI(
                        model="gpt-3.5-turbo",
                        temperature=0,
                        api_key=api_key
                    )
                    logger.info("LLM extraction enabled")
                else:
                    self.use_llm = False
                    logger.info("LLM key not configured, using regex extraction")
            except Exception as e:
                self.use_llm = False
                logger.warning(f"LLM initialization failed: {e}, falling back to regex")
    
    def extract_with_llm(self, text: str) -> Dict:
        """
        Extract all fields using LLM
        
        Args:
            text: Receipt text
            
        Returns:
            Dictionary with extracted fields
        """
        if not self.use_llm:
            return None
        
        try:
            prompt = f"""Extract structured data from this receipt text. Return ONLY valid JSON.

Receipt text:
{text}

Return JSON with exactly this structure (all fields required, use null if not found):
{{
    "vendor_name": "store/restaurant name",
    "amount": 0.00,
    "transaction_date": "YYYY-MM-DD",
    "items": ["item1", "item2"],
    "currency": "USD"
}}

Rules:
- amount: FINAL PAYMENT AMOUNT, not store numbers or item prices
- transaction_date: Receipt date in ISO format
- vendor_name: Top of receipt, store/restaurant name
- items: List of purchased items
- Return ONLY the JSON, no other text
"""
            
            response = self.llm.invoke(prompt)
            result = json.loads(response.content)
            
            logger.info(f"LLM extraction successful: {result['vendor_name']}, ${result['amount']}")
            return result
        
        except Exception as e:
            logger.warning(f"LLM extraction failed: {e}, falling back to regex")
            return None
    
    def extract_vendor_name_improved(self, text: str) -> str:
        """
        Improved vendor name extraction
        
        Args:
            text: Receipt text
            
        Returns:
            Vendor name
        """
        lines = text.split('\n')
        
        # Vendor name is usually in first 3 lines, not in store numbers
        for i, line in enumerate(lines[:5]):
            line = line.strip()
            
            # Skip empty, too short, or numeric lines
            if not line or len(line) < 3:
                continue
            
            # Count alpha characters
            alpha_count = sum(1 for c in line if c.isalpha())
            if alpha_count < 2:  # Reduced from 3 to 2
                continue
            
            # Skip lines that are clearly NOT vendor names
            skip_keywords = ['STORE', 'REGISTER', 'CASHIER', 'RECEIPT', 'ORDER', 'PHONE', 'ADDRESS', 'DIR ', 'MAIN:', 'RX:']
            if any(kw in line.upper() for kw in skip_keywords):
                continue
            
            # Skip store numbers (4-5 digit numbers)
            if re.match(r'^\d{3,5}$', line):
                continue
            
            # Skip lines with mostly numbers
            if len(line) > 0 and sum(1 for c in line if c.isdigit()) > len(line) * 0.5:
                continue
            
            vendor = line.strip()
            if vendor:
                logger.info(f"Extracted vendor name: {vendor}")
                return vendor
        
        logger.warning("Could not extract vendor name")
        return None
    
    def extract_date_improved(self, text: str) -> Optional[datetime]:
        """
        Improved date extraction - finds PAYMENT DATE not times
        
        Args:
            text: Receipt text
            
        Returns:
            Datetime object or None
        """
        # Look for date patterns specifically
        # Format: MM/DD/YY or DD/MM/YY or MM/DD/YYYY
        date_patterns = [
            r'(?:date|date:)[\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',  # Labeled dates
            r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',  # Generic dates MM/DD/YY
            r'(\d{4}[/-]\d{1,2}[/-]\d{1,2})',  # YYYY-MM-DD
        ]
        
        found_dates = []
        
        for pattern in date_patterns:
            matches = re.findall(pattern, text)
            if matches:
                found_dates.extend(matches)
        
        if not found_dates:
            logger.warning("Could not extract date from text")
            return None
        
        # Try each date found, prefer ones that look like transaction dates
        for date_str in reversed(found_dates):  # Reversed to get later dates first
            try:
                # Try parsing with different dayfirst settings
                from datetime import datetime as dt, timedelta
                now = dt.now()
                
                # First try with dayfirst=False (US format MM/DD/YY)
                try:
                    parsed = date_parser.parse(date_str, dayfirst=False, fuzzy=False)
                except:
                    # Fallback to dayfirst=True
                    parsed = date_parser.parse(date_str, dayfirst=True, fuzzy=False)
                
                # Check sanity: date should be recent (not in future, not too old)
                age_days = (now - parsed).days
                
                # Skip if future date
                if parsed > now:
                    continue
                
                # Skip if too old (more than 5 years)
                if age_days > 365 * 5:
                    continue
                
                # Valid date found
                logger.info(f"Extracted date: {parsed}")
                return parsed
            except Exception as e:
                logger.debug(f"Could not parse date {date_str}: {e}")
                continue
        
        logger.warning("Could not extract valid date from text")
        return None
    
    def extract_amount_improved(self, text: str) -> Tuple[Optional[float], str]:
        """
        Improved amount extraction - finds TOTAL PAYMENT not other numbers
        
        Args:
            text: Receipt text
            
        Returns:
            Tuple of (amount, currency)
        """
        text_upper = text.upper()
        detected_currency = 'USD'
        
        # Look for PAYMENT AMOUNT or BALANCE keywords - these are most likely the total
        payment_keywords = ['PAYMENT', 'BALANCE', 'TOTAL', 'DUE', 'AMOUNT DUE', 'YOU PAY', 'FINAL']
        
        for keyword in payment_keywords:
            # Look for patterns like "PAYMENT AMOUNT 8.69" or "TOTAL 8.69"
            pattern = rf'(?:^|\n)\s*(?:{keyword})[\s:]*\$?\s*([\d,]+\.?\d{{0,2}})'
            matches = re.findall(pattern, text_upper, re.MULTILINE)
            
            if matches:
                try:
                    # Get the first match after keyword
                    amount_str = matches[0]
                    amount = float(amount_str.replace(',', ''))
                    
                    # Sanity check: reasonable purchase amount
                    if 0.01 <= amount < 10000:
                        logger.info(f"Extracted amount: ${amount} {detected_currency} (from {keyword})")
                        return amount, detected_currency
                except Exception as e:
                    logger.debug(f"Error parsing amount {amount_str}: {e}")
                    continue
        
        # Fallback: look for dollar amounts that appear alone on lines
        lines = text.split('\n')
        for line in reversed(lines):  # Search from bottom (where totals usually are)
            # Look for $ followed by amount
            match = re.search(r'\$\s*([\d,]+\.?\d{2})', line)
            if match:
                try:
                    amount = float(match.group(1).replace(',', ''))
                    if 0.01 <= amount < 10000:
                        logger.info(f"Extracted amount: ${amount} {detected_currency}")
                        return amount, detected_currency
                except:
                    continue
        
        logger.warning("Could not extract amount from text")
        return None, detected_currency
    
    def extract_items_improved(self, text: str) -> List[str]:
        """
        Extract purchased items
        
        Args:
            text: Receipt text
            
        Returns:
            List of items
        """
        items = []
        lines = text.split('\n')
        
        in_items_section = False
        for line in lines:
            line = line.strip()
            
            # Skip empty lines
            if not line:
                continue
            
            # Look for item section markers
            if any(marker in line.upper() for marker in ['PRODUCE', 'ITEMS', 'SKU', 'DESCRIPTION']):
                in_items_section = True
                continue
            
            # Stop at totals section
            if any(marker in line.upper() for marker in ['TAX', 'SUBTOTAL', 'TOTAL', 'AMOUNT DUE', 'BALANCE']):
                in_items_section = False
                continue
            
            # Extract items if we're in the items section
            if in_items_section and line and len(line) > 3:
                # Items usually have prices or SKU codes
                if re.search(r'\d+\.\d{2}|SKU', line, re.IGNORECASE):
                    # Clean up the line
                    item = re.sub(r'\d+\.\d{2}\s*$', '', line).strip()
                    if item and len(item) > 2:
                        items.append(item)
        
        logger.info(f"Extracted {len(items)} items")
        return items
    
    def extract_all_fields(self, text: str) -> Dict:
        """
        Extract all fields with fallback chain
        
        Args:
            text: Receipt text
            
        Returns:
            Dictionary with extracted fields
        """
        result = {}
        
        # Try LLM first if available
        if self.use_llm:
            llm_result = self.extract_with_llm(text)
            if llm_result:
                return llm_result
        
        # Fallback to improved regex extraction
        result['vendor_name'] = self.extract_vendor_name_improved(text)
        amount, currency = self.extract_amount_improved(text)
        result['amount'] = amount
        result['currency'] = currency
        result['transaction_date'] = self.extract_date_improved(text)
        result['items'] = self.extract_items_improved(text)
        
        logger.info(f"Extracted: {result['vendor_name']}, ${result['amount']}, {result['transaction_date']}")
        return result
