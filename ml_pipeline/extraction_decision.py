"""
Extraction Decision: Choose between No-LLM, Text-LLM, or Vision-LLM
Based on text quality and ambiguity detection
"""
import logging
import re
from typing import Dict, Tuple, Optional
from ml_pipeline.candidate_mining import CandidateMiner

logger = logging.getLogger(__name__)


class ExtractionDecisionEngine:
    """
    Decides extraction method based on text quality and ambiguity
    
    Strategy:
    0. Compute text quality score
    1. If good and unambiguous → No LLM (rules-based)
    2. If good but ambiguous → Text-LLM resolver
    3. If poor → Vision-LLM extractor
    """
    
    def __init__(self):
        self.candidate_miner = CandidateMiner()
        
        # Quality score thresholds
        self.QUALITY_GOOD_THRESHOLD = 0.75
        self.AMBIGUITY_THRESHOLD = 3  # Multiple candidates for same field
    
    def decide_extraction_method(self, 
                                 raw_text: str,
                                 ocr_confidence: Optional[float] = None,
                                 text_source: str = 'unknown') -> Dict:
        """
        Compute quality score and decide extraction method
        
        Returns:
            {
                'method': 'no_llm' | 'text_llm' | 'vision_llm',
                'quality_score': float (0-1),
                'is_ambiguous': bool,
                'confidence': float (0-1),
                'warnings': [str],
                'reasoning': str
            }
        """
        logger.info(f"Extraction decision for {text_source}")
        
        # Step 3.0: Compute text quality score
        quality_score = self._compute_text_quality_score(raw_text, ocr_confidence, text_source)
        logger.info(f"Text quality score: {quality_score:.2f}")
        
        # Detect ambiguity
        is_ambiguous = self._detect_ambiguity(raw_text)
        
        # Decide method
        result = {
            'quality_score': quality_score,
            'is_ambiguous': is_ambiguous,
            'warnings': [],
            'reasoning': ''
        }
        
        if quality_score >= self.QUALITY_GOOD_THRESHOLD:
            if not is_ambiguous:
                # Step 3.1: Good and unambiguous → No LLM
                result['method'] = 'no_llm'
                result['confidence'] = 0.95
                result['reasoning'] = 'Text is good quality and unambiguous - using rules-based extraction'
                logger.info("✓ Decision: NO_LLM (rules-based)")
            else:
                # Step 3.2: Good but ambiguous → Text-LLM resolver
                result['method'] = 'text_llm'
                result['confidence'] = 0.85
                result['reasoning'] = 'Text is good but ambiguous - using text-based LLM for disambiguation'
                result['warnings'].append('Multiple candidates detected for same field')
                logger.info("✓ Decision: TEXT_LLM (resolver)")
        else:
            # Step 3.3: Poor quality → Vision-LLM extractor
            result['method'] = 'vision_llm'
            result['confidence'] = 0.70
            result['reasoning'] = 'Text quality is poor - using vision-based LLM extraction'
            result['warnings'].append(f'Low text quality score: {quality_score:.2f}')
            logger.info("✓ Decision: VISION_LLM (vision-based)")
        
        logger.info(f"Decision: {result['method']}, confidence: {result['confidence']:.2f}")
        return result
    
    def _compute_text_quality_score(self, 
                                   raw_text: str,
                                   ocr_confidence: Optional[float] = None,
                                   text_source: str = 'unknown') -> float:
        """
        Compute quality score using 4-5 simple signals
        Returns score 0-1
        """
        if not raw_text:
            return 0.0
        
        score = 0.0
        max_score = 0.0
        
        # Signal 1: Text length (10 points)
        text_length = len(raw_text.strip())
        if text_length < 20:
            signal1 = 0.0  # Too short
        elif text_length < 100:
            signal1 = 0.3
        elif text_length < 500:
            signal1 = 0.7
        else:
            signal1 = 1.0  # Good length
        score += signal1
        max_score += 1.0
        logger.debug(f"Signal 1 (length): {signal1:.2f}")
        
        # Signal 2: OCR confidence (if OCR used) (10 points)
        if text_source == 'ocr' and ocr_confidence is not None:
            signal2 = ocr_confidence
            score += signal2
            max_score += 1.0
            logger.debug(f"Signal 2 (OCR conf): {signal2:.2f}")
        
        # Signal 3: Presence of key tokens (10 points)
        key_tokens = ['total', 'amount', 'date', 'tax', 'price', '$', '€', '£']
        tokens_found = sum(1 for token in key_tokens if token.lower() in raw_text.lower())
        signal3 = min(1.0, tokens_found / 3.0)  # Need at least 3 tokens for good score
        score += signal3
        max_score += 1.0
        logger.debug(f"Signal 3 (key tokens): {signal3:.2f} ({tokens_found} tokens found)")
        
        # Signal 4: Junk character ratio (10 points)
        junk_chars = len(re.findall(r'[^a-zA-Z0-9\s.,-:()$€£¥₹%]', raw_text))
        junk_ratio = junk_chars / max(1, len(raw_text))
        signal4 = max(0.0, 1.0 - junk_ratio)
        score += signal4
        max_score += 1.0
        logger.debug(f"Signal 4 (junk ratio): {signal4:.2f} ({junk_ratio:.1%} junk)")
        
        # Signal 5: Line structure (10 points)
        lines = [l.strip() for l in raw_text.split('\n') if l.strip()]
        has_structure = len(lines) > 3 and any(len(l) > 20 for l in lines)
        signal5 = 0.8 if has_structure else 0.3
        score += signal5
        max_score += 1.0
        logger.debug(f"Signal 5 (structure): {signal5:.2f}")
        
        # Normalize
        quality_score = score / max_score if max_score > 0 else 0.0
        return min(1.0, max(0.0, quality_score))
    
    def _detect_ambiguity(self, raw_text: str) -> bool:
        """
        Detect if text is ambiguous (multiple candidates for same field)
        """
        candidates = self.candidate_miner.mine_candidates(raw_text)
        
        # Check for ambiguity
        ambiguity_signals = 0
        
        # Multiple different dates
        if len(candidates.get('dates', [])) >= 2:
            ambiguity_signals += 1
            logger.debug(f"Ambiguity signal: {len(candidates['dates'])} dates")
        
        # Multiple totals (could be subtotal, tax, total)
        total_candidates = (len(candidates.get('totals', [])) + 
                           len(candidates.get('subtotals', [])))
        if total_candidates >= 3:
            ambiguity_signals += 1
            logger.debug(f"Ambiguity signal: {total_candidates} total-like values")
        
        # Multiple merchants
        if len(candidates.get('merchants', [])) >= 3:
            ambiguity_signals += 1
            logger.debug(f"Ambiguity signal: {len(candidates['merchants'])} merchants")
        
        # Unresolved dates (text with dates but no clear pattern)
        if candidates.get('dates') and not any(c['confidence'] > 0.8 for c in candidates['dates']):
            ambiguity_signals += 1
            logger.debug("Ambiguity signal: Low confidence dates")
        
        # Multiple currencies
        if len(candidates.get('currency', [])) > 1:
            ambiguity_signals += 1
            logger.debug(f"Ambiguity signal: {len(candidates['currency'])} currencies")
        
        is_ambiguous = ambiguity_signals >= self.AMBIGUITY_THRESHOLD
        logger.debug(f"Ambiguity signals: {ambiguity_signals}/{self.AMBIGUITY_THRESHOLD}, is_ambiguous={is_ambiguous}")
        
        return is_ambiguous
