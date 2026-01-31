"""
Validation & QA Gates: Quality assurance and business rule validation
Determines if extracted data passes quality thresholds or needs human review
"""
import logging
from typing import Dict, List, Tuple
from decimal import Decimal

logger = logging.getLogger(__name__)


class QualityAssuranceGate:
    """
    QA gate for processed expense data
    Determines if data is ready for storage or needs human review
    """
    
    # Confidence thresholds
    CONFIDENCE_THRESHOLD_AUTO_APPROVE = 0.85  # Auto-approve if > 85%
    CONFIDENCE_THRESHOLD_REVIEW = 0.70  # Flag for review if < 70%
    
    # Amount tolerance for reconciliation
    AMOUNT_TOLERANCE = Decimal('0.50')  # $0.50
    
    def __init__(self):
        pass
    
    def validate_and_decide_status(self, 
                                   expense_data: Dict,
                                   validation_result: Dict,
                                   extraction_confidence: float) -> Tuple[str, List[str]]:
        """
        Validate data against QA gates and decide processing status
        
        Args:
            expense_data: Normalized expense data
            validation_result: Output from DataValidator
            extraction_confidence: Confidence score from extraction
            
        Returns:
            (status, warnings)
            status: 'processed' | 'needs_review' | 'failed'
        """
        logger.info(f"QA Gate: Starting validation (confidence: {extraction_confidence:.2f})")
        
        warnings = []
        
        # Check 1: Critical validation errors
        if validation_result.get('errors'):
            logger.warning(f"QA Gate: Critical errors detected: {validation_result['errors']}")
            return 'failed', validation_result['errors']
        
        # Check 2: Confidence threshold
        if extraction_confidence < self.CONFIDENCE_THRESHOLD_REVIEW:
            warnings.append(f"Low extraction confidence: {extraction_confidence:.2f}")
            logger.warning(f"QA Gate: Low confidence - flagging for review")
            return 'needs_review', warnings
        
        # Check 3: Reconciliation checks
        reconciliation_issues = self._check_reconciliation(expense_data)
        if reconciliation_issues:
            warnings.extend(reconciliation_issues)
            if extraction_confidence < self.CONFIDENCE_THRESHOLD_AUTO_APPROVE:
                logger.warning(f"QA Gate: Reconciliation issues + low confidence - flagging for review")
                return 'needs_review', warnings
        
        # Check 4: Validation warnings
        warnings.extend(validation_result.get('warnings', []))
        
        # Check 5: Reasonableness checks
        reasonableness_issues = self._check_reasonableness(expense_data)
        if reasonableness_issues:
            warnings.extend(reasonableness_issues)
            if extraction_confidence < self.CONFIDENCE_THRESHOLD_AUTO_APPROVE:
                logger.warning(f"QA Gate: Reasonableness issues + low confidence - flagging for review")
                return 'needs_review', warnings
        
        # Decide status
        if extraction_confidence >= self.CONFIDENCE_THRESHOLD_AUTO_APPROVE and not reconciliation_issues:
            logger.info("✓ QA Gate: APPROVED (high confidence + no critical issues)")
            return 'processed', warnings
        elif extraction_confidence >= self.CONFIDENCE_THRESHOLD_REVIEW:
            logger.info("⚠️  QA Gate: FLAGGED FOR REVIEW (moderate confidence or warnings)")
            return 'needs_review', warnings
        else:
            logger.warning("✗ QA Gate: FAILED (low confidence)")
            return 'failed', warnings
    
    def _check_reconciliation(self, expense_data: Dict) -> List[str]:
        """
        Check financial reconciliation:
        subtotal + tax + tip ≈ total
        """
        issues = []
        
        subtotal = expense_data.get('subtotal')
        tax = expense_data.get('tax')
        tip = expense_data.get('tip')
        total = expense_data.get('amount')
        
        if total is None:
            return []  # Will be caught by validator
        
        if subtotal is not None:
            calculated = subtotal
            if tax:
                calculated += tax
            if tip:
                calculated += tip
            
            diff = abs(total - calculated)
            if diff > self.AMOUNT_TOLERANCE:
                issues.append(
                    f"Amount reconciliation failed: "
                    f"${subtotal} + ${tax or 0} + ${tip or 0} = ${calculated} "
                    f"but total is ${total} (diff: ${diff})"
                )
                logger.warning(f"Reconciliation issue: {issues[-1]}")
        
        # Check if tax seems reasonable (typically 5-15%)
        if subtotal and tax:
            tax_rate = tax / subtotal if subtotal > 0 else 0
            if tax_rate > 0.25:  # More than 25% seems high
                issues.append(
                    f"Unusually high tax rate: {tax_rate:.1%} "
                    f"(${tax} on ${subtotal})"
                )
                logger.warning(f"Tax rate warning: {issues[-1]}")
        
        return issues
    
    def _check_reasonableness(self, expense_data: Dict) -> List[str]:
        """
        Check if extracted values are reasonable
        """
        issues = []
        
        # Check amount range
        amount = expense_data.get('amount')
        if amount:
            if amount < 0:
                issues.append(f"Negative amount: ${amount}")
            elif amount > Decimal('100000'):
                issues.append(f"Unusually large amount: ${amount}")
            elif amount < Decimal('0.01'):
                issues.append(f"Amount too small: ${amount}")
        
        # Check vendor name
        vendor = expense_data.get('vendor_name', '')
        if not vendor or vendor == 'Unknown':
            issues.append("Vendor name is missing or unknown")
        elif len(vendor) < 2:
            issues.append(f"Vendor name too short: '{vendor}'")
        elif len(vendor) > 100:
            issues.append(f"Vendor name too long: '{vendor}'")
        
        # Check date
        date = expense_data.get('transaction_date')
        if date:
            from datetime import datetime, timedelta
            try:
                parsed = datetime.strptime(date, '%Y-%m-%d')
                if parsed > datetime.now():
                    issues.append(f"Future transaction date: {date}")
                if parsed < datetime.now() - timedelta(days=365*10):
                    issues.append(f"Very old transaction date: {date}")
            except:
                issues.append(f"Invalid date format: {date}")
        
        return issues


class ValidationSummary:
    """Generate validation summary for logging/diagnostics"""
    
    @staticmethod
    def generate_summary(
            extraction_method: str,
            extraction_confidence: float,
            quality_score: float,
            validation_result: Dict,
            qa_status: str,
            warnings: List[str]) -> Dict:
        """Generate comprehensive validation summary"""
        
        return {
            'extraction_method': extraction_method,
            'extraction_confidence': extraction_confidence,
            'quality_score': quality_score,
            'validation_errors': validation_result.get('errors', []),
            'validation_warnings': validation_result.get('warnings', []),
            'qa_status': qa_status,
            'qa_warnings': warnings,
            'is_valid': qa_status in ['processed', 'needs_review'],
            'needs_human_review': qa_status == 'needs_review',
            'is_failed': qa_status == 'failed'
        }
