"""
Duplicate detection and handling for expense records
"""
import logging
from datetime import datetime, timedelta
from typing import Dict, Tuple, List, Optional
from sqlalchemy.orm import Session
import difflib

logger = logging.getLogger(__name__)


class DuplicateDetector:
    """
    Detects duplicate expense records to prevent duplicate entries
    """
    
    @staticmethod
    def calculate_similarity(str1: str, str2: str) -> float:
        """
        Calculate string similarity ratio (0-1)
        
        Args:
            str1: First string
            str2: Second string
            
        Returns:
            Similarity ratio
        """
        return difflib.SequenceMatcher(None, str1.lower(), str2.lower()).ratio()
    
    @staticmethod
    def check_duplicate_expense(
        db: Session,
        vendor_name: str,
        amount: float,
        transaction_date: datetime,
        threshold: float = 0.85
    ) -> Tuple[bool, Optional[Dict]]:
        """
        Check if expense is likely a duplicate with improved logic
        
        Args:
            db: Database session
            vendor_name: Vendor name
            amount: Transaction amount
            transaction_date: Transaction date
            threshold: Similarity threshold (0-1)
            
        Returns:
            Tuple of (is_duplicate, duplicate_record_info)
        """
        from database.models import Expense
        
        # Handle None vendor_name
        if not vendor_name or vendor_name == 'Unknown' or vendor_name == 'Unknown Vendor':
            logger.warning("Cannot check duplicate: vendor name is unknown")
            return False, None
        
        # Handle None transaction_date - use today
        if transaction_date is None:
            transaction_date = datetime.now()
        
        # Look for similar expenses within 14 days (increased window)
        date_start = transaction_date - timedelta(days=14)
        date_end = transaction_date + timedelta(days=1)
        
        similar_expenses = db.query(Expense).filter(
            Expense.transaction_date >= date_start,
            Expense.transaction_date <= date_end
        ).all()
        
        for expense in similar_expenses:
            # Check vendor name similarity
            vendor_similarity = DuplicateDetector.calculate_similarity(
                vendor_name, expense.vendor_name
            )
            
            # Check amount match - more lenient (within $1)
            amount_match = False
            if amount is None or expense.amount is None:
                amount_match = True  # Both unknown - proceed with other checks
            else:
                amount_match = abs(expense.amount - amount) < 1.00
            
            # Check date match (same day or adjacent day)
            date_match = (
                abs((expense.transaction_date - transaction_date).days) <= 1
            )
            
            # If vendor is very similar AND amount matches AND dates are close, it's a duplicate
            if vendor_similarity >= threshold and amount_match and date_match:
                logger.warning(
                    f"Duplicate detected: {vendor_name} (${amount}) "
                    f"matches {expense.vendor_name} (${expense.amount}) "
                    f"with similarity {vendor_similarity:.2f}"
                )
                return True, {
                    'duplicate_id': expense.id,
                    'duplicate_vendor': expense.vendor_name,
                    'duplicate_amount': expense.amount,
                    'duplicate_date': expense.transaction_date.isoformat() if expense.transaction_date else None,
                    'similarity': round(vendor_similarity, 2)
                }
        
        return False, None
    
    @staticmethod
    def get_similar_expenses(
        db: Session,
        vendor_name: str,
        amount: Optional[float],
        limit: int = 5
    ) -> List[Dict]:
        """
        Get similar expenses for review
        
        Args:
            db: Database session
            vendor_name: Vendor name
            amount: Transaction amount
            limit: Maximum results to return
            
        Returns:
            List of similar expense records
        """
        from database.models import Expense
        
        similar = []
        
        # Get all expenses from same vendor
        expenses = db.query(Expense).filter(
            Expense.vendor_name.ilike(f"%{vendor_name}%")
        ).order_by(Expense.transaction_date.desc()).limit(limit * 2).all()
        
        for expense in expenses:
            vendor_sim = DuplicateDetector.calculate_similarity(
                vendor_name, expense.vendor_name
            )
            
            # Include if similar vendor and similar/matching amount
            include = False
            if vendor_sim > 0.7:
                if amount is None or expense.amount is None:
                    include = True
                elif abs(expense.amount - amount) < 1.0:
                    include = True
            
            if include:
                similar.append({
                    'id': expense.id,
                    'vendor_name': expense.vendor_name,
                    'amount': expense.amount,
                    'date': expense.transaction_date.isoformat(),
                    'similarity': vendor_sim
                })
        
        return similar[:limit]


class ExpenseValidator:
    """
    Comprehensive expense validation
    """
    
    @staticmethod
    def validate_before_save(
        vendor_name: str,
        amount: Optional[float],
        transaction_date: Optional[datetime],
        db: Session
    ) -> Dict:
        """
        Comprehensive validation before saving
        
        Args:
            vendor_name: Vendor name
            amount: Amount
            transaction_date: Date
            db: Database session
            
        Returns:
            Validation report
        """
        report = {
            'is_valid': True,
            'warnings': [],
            'errors': [],
            'duplicate_check': None,
            'similar_expenses': []
        }
        
        # Validate vendor name
        if not vendor_name or vendor_name == 'Unknown Vendor':
            report['errors'].append('Vendor name is required')
            report['is_valid'] = False
        
        # Check for duplicates
        if transaction_date is None:
            transaction_date = datetime.now()
        
        is_dup, dup_info = DuplicateDetector.check_duplicate_expense(
            db, vendor_name, amount, transaction_date
        )
        
        if is_dup:
            report['duplicate_check'] = dup_info
            report['warnings'].append(
                f"Similar expense found: {dup_info['duplicate_vendor']} "
                f"(${dup_info['duplicate_amount']}) on {dup_info['duplicate_date']}"
            )
        
        # Get similar expenses for review
        similar = DuplicateDetector.get_similar_expenses(
            db, vendor_name, amount, limit=3
        )
        report['similar_expenses'] = similar
        
        # Amount warnings
        if amount and amount > 1000:
            report['warnings'].append(f"Large amount detected: ${amount}")
        
        if amount and amount < 0.01:
            report['warnings'].append(f"Very small amount: ${amount}")
        
        logger.info(f"Validation complete: {len(report['errors'])} errors, "
                   f"{len(report['warnings'])} warnings")
        
        return report
