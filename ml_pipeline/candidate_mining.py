"""
Candidate Mining: Extract candidate fields using rules (regex + keywords)
Fast, deterministic extraction of dates, totals, merchants, etc.
"""
import re
import logging
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from dateutil import parser as dateutil_parser
from rapidfuzz import fuzz

logger = logging.getLogger(__name__)


class CandidateMiner:
    """
    Mine candidate fields from raw text using rules
    
    Output structure:
    {
        'dates': [{'value': '2025-12-20', 'raw': 'Dec 20, 2025', 'confidence': 0.9}, ...],
        'totals': [{'value': 100.50, 'raw': 'TOTAL: $100.50', 'confidence': 0.95}, ...],
        'merchants': [{'value': 'Starbucks', 'raw': 'STARBUCKS COFFEE', 'confidence': 0.85}, ...],
        'subtotals': [...],
        'tax': [...],
        'tip': [...]
    }
    """
    
    # Keywords for field detection
    TOTAL_KEYWORDS = ['total', 'amount due', 'grand total', 'total amount', 'balance due']
    SUBTOTAL_KEYWORDS = ['subtotal', 'sub total', 'subtota']
    TAX_KEYWORDS = ['tax', 'sales tax', 'vat', 'gst', 'hst']
    TIP_KEYWORDS = ['tip', 'gratuity', 'service charge']
    
    # Currency symbols and codes
    CURRENCIES = {
        '$': 'USD',
        '€': 'EUR',
        '£': 'GBP',
        '¥': 'JPY',
        '₹': 'INR',
        'USD': 'USD',
        'EUR': 'EUR',
        'GBP': 'GBP'
    }
    
    def __init__(self):
        """Initialize candidate miner"""
        self.merchant_cleanup_patterns = [
            (r'^(.*?)\s+(?:LLC|INC|CORP|LTD|CO)\.?\s*$', r'\1'),
            (r'^(.*?)\s+#\d+\s*$', r'\1'),
            (r'\s+\d{3}-\d{3}-\d{4}\s*$', ''),  # Phone number
        ]
    
    def mine_candidates(self, raw_text: str, structured_data: Optional[Dict] = None) -> Dict:
        """
        Mine all candidate fields from raw text and structured data

        Args:
            raw_text: Extracted text from receipt
            structured_data: Optional structured data from Docling

        Returns:
            Dictionary with candidate lists
        """
        if not raw_text or not isinstance(raw_text, str):
            logger.warning("Invalid raw_text provided")
            return self._empty_candidates()

        logger.info(f"Mining candidates from {len(raw_text)} chars of text")

        # Start with text-based mining
        candidates = {
            'dates': self._mine_dates(raw_text),
            'totals': self._mine_amounts(raw_text, self.TOTAL_KEYWORDS),
            'subtotals': self._mine_amounts(raw_text, self.SUBTOTAL_KEYWORDS),
            'tax': self._mine_amounts(raw_text, self.TAX_KEYWORDS),
            'tip': self._mine_amounts(raw_text, self.TIP_KEYWORDS),
            'merchants': self._mine_merchants(raw_text),
            'currency': self._mine_currency(raw_text)
        }

        # Enhance with structured data from Docling
        if structured_data:
            candidates = self._enhance_with_structured_data(candidates, structured_data)

        return candidates
        
        logger.info(f"✓ Mined candidates: {len(candidates['dates'])} dates, "
                   f"{len(candidates['totals'])} totals, {len(candidates['merchants'])} merchants")
        
        return candidates
    
    def _mine_dates(self, text: str) -> List[Dict]:
        """Extract candidate dates"""
        candidates = []
        
        # Common date patterns
        patterns = [
            r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',  # MM/DD/YYYY or DD/MM/YYYY
            r'(\d{4}[/-]\d{1,2}[/-]\d{1,2})',  # YYYY/MM/DD
            r'([Jj]an|[Ff]eb|[Mm]ar|[Aa]pr|[Mm]ay|[Jj]un|[Jj]ul|[Aa]ug|[Ss]ep|[Oo]ct|[Nn]ov|[Dd]ec)\s+\d{1,2},?\s+\d{4}',  # "Dec 20, 2025"
        ]
        
        for pattern in patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                raw = match.group(1)
                try:
                    # Try to parse date
                    parsed = dateutil_parser.parse(raw, dayfirst=False)
                    
                    # Check if date is reasonable (within last 5 years)
                    if datetime.now() - timedelta(days=365*5) <= parsed <= datetime.now() + timedelta(days=1):
                        candidates.append({
                            'value': parsed.strftime('%Y-%m-%d'),
                            'raw': raw,
                            'confidence': 0.9
                        })
                except:
                    pass
        
        # Remove duplicates, keep highest confidence
        seen = set()
        unique = []
        for c in sorted(candidates, key=lambda x: x['confidence'], reverse=True):
            if c['value'] not in seen:
                seen.add(c['value'])
                unique.append(c)
        
        return unique[:5]  # Top 5 candidates
    
    def _mine_amounts(self, text: str, keywords: List[str]) -> List[Dict]:
        """Extract candidate amounts based on keywords"""
        candidates = []
        
        # Build regex patterns for each keyword
        for keyword in keywords:
            # Pattern: keyword followed by currency and amount
            patterns = [
                rf'{keyword}\s*[:\s]*(\$|€|£)?[\s]*(\d+[.,]\d{2})',
                rf'(\$|€|£)?[\s]*(\d+[.,]\d{2})\s*{keyword}',
            ]
            
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    try:
                        groups = match.groups()
                        currency_sym = groups[0] if len(groups) > 0 else '$'
                        amount_str = groups[-1]  # Last group is always the amount
                        
                        # Parse amount
                        amount = float(amount_str.replace(',', '.'))
                        
                        if 0 < amount < 100000:  # Reasonable amount
                            candidates.append({
                                'value': amount,
                                'raw': match.group(0),
                                'currency': self.CURRENCIES.get(currency_sym, 'USD'),
                                'confidence': 0.85
                            })
                    except:
                        pass
        
        # Remove duplicates
        seen = set()
        unique = []
        for c in candidates:
            key = round(c['value'], 2)
            if key not in seen:
                seen.add(key)
                unique.append(c)
        
        return sorted(unique, key=lambda x: x['confidence'], reverse=True)[:10]
    
    def _mine_merchants(self, text: str) -> List[Dict]:
        """Extract candidate merchants/vendors"""
        candidates = []
        
        # Look for lines that appear to be merchant names
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            
            # Filter criteria
            if not line or len(line) < 3 or len(line) > 100:
                continue
            
            # Skip lines that are clearly amounts or dates
            if re.match(r'^[\d\s\$.,/-]+$', line):
                continue
            
            # Skip lines with too many numbers
            if len(re.findall(r'\d', line)) > len(line) / 2:
                continue
            
            # Clean merchant name
            merchant = self._cleanup_merchant_name(line)
            
            if merchant and len(merchant) >= 3:
                # Calculate confidence based on characteristics
                confidence = self._calculate_merchant_confidence(merchant, line)
                
                candidates.append({
                    'value': merchant,
                    'raw': line,
                    'confidence': confidence
                })
        
        # Deduplicate and rank by fuzzy matching
        unique = []
        used_merchants = set()
        
        for c in sorted(candidates, key=lambda x: x['confidence'], reverse=True):
            # Check if similar merchant already exists
            is_duplicate = False
            for used in used_merchants:
                if fuzz.ratio(c['value'].lower(), used.lower()) > 85:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique.append(c)
                used_merchants.add(c['value'])
            
            if len(unique) >= 5:
                break
        
        return unique
    
    def _mine_currency(self, text: str) -> List[Dict]:
        """Extract candidate currencies"""
        candidates = []
        
        for symbol, code in self.CURRENCIES.items():
            if symbol in text:
                candidates.append({
                    'value': code,
                    'symbol': symbol,
                    'confidence': 0.9
                })
        
        # Remove duplicates
        seen = set()
        unique = []
        for c in candidates:
            if c['value'] not in seen:
                seen.add(c['value'])
                unique.append(c)
        
        return unique
    
    def _cleanup_merchant_name(self, name: str) -> str:
        """Clean merchant name"""
        name = name.strip()
        
        # Apply cleanup patterns
        for pattern, replacement in self.merchant_cleanup_patterns:
            name = re.sub(pattern, replacement, name)
        
        # Remove common suffixes
        name = re.sub(r'\s+(STORE|LOCATION|BRANCH)\s*$', '', name, flags=re.IGNORECASE)
        
        return name.strip()
    
    def _calculate_merchant_confidence(self, merchant: str, original_line: str) -> float:
        """Calculate confidence score for merchant candidate"""
        confidence = 0.5
        
        # High confidence if it's all letters (typical merchant name)
        if re.match(r'^[A-Za-z\s\-&\'.,]+$', merchant):
            confidence += 0.25
        
        # High confidence if merchant appears early in receipt
        if original_line.upper() == original_line and len(original_line) > 5:
            confidence += 0.15
        
        # Lower confidence if too short or too long
        if len(merchant) < 5:
            confidence -= 0.1
        if len(merchant) > 50:
            confidence -= 0.1
        
        return min(1.0, max(0.0, confidence))
    
    def _empty_candidates(self) -> Dict:
        """Return empty candidates structure"""
        return {
            'dates': [],
            'totals': [],
            'subtotals': [],
            'tax': [],
            'tip': [],
            'merchants': [],
            'currency': []
        }

    def _enhance_with_structured_data(self, candidates: Dict, structured_data: Dict) -> Dict:
        """Enhance candidates with structured data from Docling"""
        try:
            # Enhance amounts from structured data
            if 'potential_amounts' in structured_data:
                potential_amounts = structured_data['potential_amounts']
                logger.info(f"Docling found {len(potential_amounts)} potential amounts")

                for amount_str in potential_amounts[:10]:  # Limit to avoid spam
                    # Parse amount
                    amount_match = re.search(r'(\d+\.?\d{0,2})', amount_str)
                    if amount_match:
                        try:
                            amount = float(amount_match.group(1))
                            if amount > 0 and amount < 10000:  # Reasonable range
                                # Add as high-confidence candidate
                                candidate = {
                                    'value': amount,
                                    'raw': amount_str,
                                    'confidence': 0.95,  # High confidence from Docling
                                    'source': 'docling_structured'
                                }

                                # Add to totals if not already present
                                if not any(c['value'] == amount for c in candidates['totals']):
                                    candidates['totals'].append(candidate)
                        except ValueError:
                            continue

            # Enhance dates from structured data
            if 'potential_dates' in structured_data:
                potential_dates = structured_data['potential_dates']
                logger.info(f"Docling found {len(potential_dates)} potential dates")

                for date_str in potential_dates[:5]:  # Limit
                    try:
                        # Try to parse the date
                        parsed_date = dateutil_parser.parse(date_str, fuzzy=True)
                        formatted_date = parsed_date.strftime('%Y-%m-%d')

                        candidate = {
                            'value': formatted_date,
                            'raw': date_str,
                            'confidence': 0.90,  # High confidence from Docling
                            'source': 'docling_structured'
                        }

                        # Add if not already present
                        if not any(c['value'] == formatted_date for c in candidates['dates']):
                            candidates['dates'].append(candidate)
                    except:
                        continue

            # Sort candidates by confidence
            for key in candidates:
                if isinstance(candidates[key], list):
                    candidates[key].sort(key=lambda x: x.get('confidence', 0), reverse=True)

        except Exception as e:
            logger.warning(f"Failed to enhance with structured data: {e}")

        return candidates
