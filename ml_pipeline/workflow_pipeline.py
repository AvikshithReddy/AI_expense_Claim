"""
Complete Receipt Processing Pipeline (Industry-Grade)
Implements the full workflow: router → mining → decision → extraction → normalization → validation
"""
import logging
import time
import uuid
from typing import Dict, Optional, Tuple
from pathlib import Path
import json
from sqlalchemy.orm import Session

from ml_pipeline.smart_router import SmartRouter
from ml_pipeline.candidate_mining import CandidateMiner
from ml_pipeline.extraction_decision import ExtractionDecisionEngine
from ml_pipeline.data_normalizer import DataNormalizer, DataValidator
from ml_pipeline.qa_gate import QualityAssuranceGate, ValidationSummary
from ml_pipeline.llm_extractor import get_llm_extractor
from ml_pipeline.advanced_extraction import AdvancedFieldExtractor
from ml_pipeline.deduplication import DuplicateDetector

logger = logging.getLogger(__name__)


class WorkflowPipeline:
    """
    Complete workflow pipeline following industry-grade format-agnostic approach
    
    Steps:
    0. Upload + create job (DB)
    1. Smart router: get best representation
    2. Candidate mining: extract candidates (rules)
    3. Extraction decision: choose method
    4. Extract data (LLM or rules)
    5. Normalize
    6. Validate + QA
    7. Store in DB
    """
    
    def __init__(self):
        """Initialize all pipeline components"""
        self.smart_router = SmartRouter()
        self.candidate_miner = CandidateMiner()
        self.extraction_decision = ExtractionDecisionEngine()
        self.data_normalizer = DataNormalizer()
        self.data_validator = DataValidator()
        self.qa_gate = QualityAssuranceGate()
        
        # Extractors (in priority order)
        self.llm_extractor = get_llm_extractor()  # Primary
        self.rule_extractor = AdvancedFieldExtractor(use_llm=False)  # Fallback
        
        # Other
        self.duplicate_detector = DuplicateDetector()
        
        # Timing
        self.processing_times = {}
    
    def process_receipt(self, file_path: str, db: Optional[Session] = None, receipt_id: Optional[str] = None) -> Dict:
        """
        Complete workflow execution
        
        Args:
            file_path: Path to receipt file (PDF, JPG, PNG)
            db: Database session for storage
            receipt_id: Existing receipt_id to reuse (from upload); if None, a new one is generated
            
        Returns:
            Comprehensive result dictionary
        """
        logger.info("="*80)
        logger.info(f"🔵 WORKFLOW START: {Path(file_path).name}")
        logger.info("="*80)
        
        pipeline_start = time.time()
        result = self._initialize_result()
        
        try:
            # ===== STEP 0: Create Receipt Record =====
            receipt_id = receipt_id or str(uuid.uuid4())
            logger.info(f"📋 Receipt ID: {receipt_id}")
            result['receipt_id'] = receipt_id
            
            # ===== STEP 1: Smart Router =====
            logger.info("\n[STEP 1] Smart Router: Get best representation")
            router_result = self._step_smart_router(file_path)
            result['routing_info'] = router_result
            self.processing_times['smart_router'] = router_result.get('duration', 0)
            
            if 'error' in router_result:
                result['error'] = router_result['error']
                result['success'] = False
                return result
            
            # ===== STEP 2: Candidate Mining =====
            logger.info("\n[STEP 2] Candidate Mining: Extract field candidates (rules)")
            mining_start = time.time()
            raw_text = router_result['raw_text']
            structured_data = router_result.get('structured_data', {})
            candidates = self.candidate_miner.mine_candidates(raw_text, structured_data)
            self.processing_times['candidate_mining'] = time.time() - mining_start
            logger.info(f"⏱️ Candidate mining: {self.processing_times['candidate_mining']:.2f}s")
            result['candidates'] = candidates
            
            # ===== STEP 3: Extraction Decision =====
            logger.info("\n[STEP 3] Extraction Decision: Choose extraction method")
            decision_start = time.time()
            decision = self.extraction_decision.decide_extraction_method(
                raw_text=raw_text,
                ocr_confidence=router_result.get('ocr_confidence'),
                text_source=router_result.get('text_source')
            )
            self.processing_times['extraction_decision'] = time.time() - decision_start
            logger.info(f"✓ Decision: {decision['method'].upper()}")
            logger.info(f"  Reasoning: {decision['reasoning']}")
            result['extraction_decision'] = decision
            
            # ===== STEP 4: Extract Data =====
            logger.info("\n[STEP 4] Extract Data")
            extracted_data = self._step_extract_data(
                decision['method'],
                raw_text,
                file_path,
                router_result['images'] if router_result['images'] else None,
                candidates
            )
            self.processing_times['extraction'] = extracted_data.get('duration', 0)
            result['extracted_data'] = extracted_data.get('data')
            result['extraction_method'] = decision['method']
            result['extraction_confidence'] = extracted_data.get('confidence', 0.5)
            
            # ===== STEP 5: Data Normalization =====
            logger.info("\n[STEP 5] Data Normalization: Standardize for analytics")
            normalize_start = time.time()
            normalized_data = self.data_normalizer.normalize(
                extracted_data.get('data', {}),
                db
            )
            self.processing_times['normalization'] = time.time() - normalize_start
            logger.info(f"✓ Normalized: {normalized_data['vendor_name']}, "
                       f"${normalized_data['amount']}, "
                       f"{normalized_data['transaction_date']}")
            result['normalized_data'] = normalized_data
            
            # ===== STEP 6: Validate + QA Gates =====
            logger.info("\n[STEP 6] Validate + QA Gates")
            validate_start = time.time()
            
            # Run validators
            validation_result = self.data_validator.validate(normalized_data)
            logger.info(f"Validation: {'✓ PASSED' if validation_result['is_valid'] else '✗ FAILED'}")
            
            # Run QA gate
            qa_status, qa_warnings = self.qa_gate.validate_and_decide_status(
                normalized_data,
                validation_result,
                result['extraction_confidence']
            )
            
            self.processing_times['validation_qa'] = time.time() - validate_start
            
            result['validation'] = validation_result
            result['qa_status'] = qa_status
            result['qa_warnings'] = qa_warnings
            result['status'] = qa_status
            
            logger.info(f"✓ QA Status: {qa_status.upper()}")
            if qa_warnings:
                for warning in qa_warnings:
                    logger.warning(f"  ⚠️ {warning}")
            
            # ===== STEP 7: Prepare for Storage =====
            logger.info("\n[STEP 7] Prepare for Storage")
            result['data'] = {
                'receipt_id': receipt_id,
                'vendor_name': normalized_data['vendor_name'],
                'vendor_category': normalized_data['vendor_category'],
                'transaction_date': normalized_data['transaction_date'],
                'amount': str(normalized_data['amount']) if normalized_data['amount'] else None,
                'subtotal': str(normalized_data['subtotal']) if normalized_data['subtotal'] else None,
                'tax': str(normalized_data['tax']) if normalized_data['tax'] else None,
                'tip': str(normalized_data['tip']) if normalized_data['tip'] else None,
                'currency': normalized_data['currency'],
                'description': normalized_data['description'],
                'line_items': normalized_data['line_items'],
                'extraction_method': decision['method'],
                'extraction_confidence': result['extraction_confidence'],
                'is_validated': qa_status == 'processed',
                'validation_notes': ' | '.join(qa_warnings) if qa_warnings else None
            }
            
            result['success'] = qa_status in ['processed', 'needs_review']
            result['processing_times'] = self.processing_times
            
            # ===== COMPLETE =====
            total_time = time.time() - pipeline_start
            logger.info("\n" + "="*80)
            logger.info(f"✓ WORKFLOW COMPLETE: {qa_status.upper()}")
            logger.info(f"  Total time: {total_time:.2f}s")
            logger.info(f"  Confidence: {result['extraction_confidence']:.2f}")
            logger.info(f"  Amount: ${normalized_data['amount']}")
            logger.info("="*80 + "\n")
            
            return result
            
        except Exception as e:
            logger.error(f"✗ Pipeline error: {e}", exc_info=True)
            result['error'] = str(e)
            result['success'] = False
            result['processing_times'] = self.processing_times
            return result
    
    def _step_smart_router(self, file_path: str) -> Dict:
        """Step 1: Smart Router"""
        step_start = time.time()
        logger.info("📍 Routing based on file type and content...")
        
        router_result = self.smart_router.route(file_path)
        router_result['duration'] = time.time() - step_start
        
        logger.info(f"✓ File type: {router_result.get('file_type')}")
        logger.info(f"✓ Text source: {router_result.get('text_source')}")
        logger.info(f"✓ Text length: {len(router_result.get('raw_text', ''))} chars")
        logger.info(f"✓ Text quality: {router_result.get('text_quality_score'):.2f}")
        if router_result.get('ocr_confidence'):
            logger.info(f"✓ OCR confidence: {router_result.get('ocr_confidence'):.2f}")
        
        return router_result
    
    def _step_extract_data(self, method: str, raw_text: str, file_path: str,
                          images: Optional[list], candidates: Dict) -> Dict:
        """Step 4: Extract Data"""
        step_start = time.time()
        
        extracted_data = None
        confidence = 0.5
        llm_available = getattr(self.llm_extractor, "client", None) is not None
        safe_text = raw_text or ""
        
        if method == 'no_llm':
            # Rule-based extraction
            logger.info("🎯 Using RULES-BASED extraction")
            extracted_data = self.rule_extractor.extract_all_fields(safe_text)
            confidence = 0.90
            
            # Check if critical fields are missing and try LLM fallback
            if not extracted_data.get('amount') and extracted_data.get('vendor_name'):
                logger.warning("⚠️ Rules failed to extract amount, trying LLM fallback")
                try:
                    llm_data = self.llm_extractor.extract_all_fields(file_path, raw_text)
                    if llm_data and llm_data.get('amount'):
                        logger.info("✅ LLM fallback successful for amount extraction")
                        extracted_data.update(llm_data)
                        confidence = 0.85  # Adjusted confidence for mixed method
                    else:
                        logger.warning("❌ LLM fallback also failed to extract amount")
                except Exception as e:
                    logger.warning(f"LLM fallback failed: {e}")
            
        elif method == 'text_llm':
            # Text-LLM extraction
            logger.info("🎯 Using TEXT-LLM extraction (OpenAI GPT)")
            if llm_available:
                try:
                    extracted_data = self.llm_extractor.extract_from_text_gpt35(raw_text)
                    confidence = extracted_data.get('confidence', 0.85) if extracted_data else 0.0
                except Exception as e:
                    logger.warning(f"LLM extraction failed: {e}, falling back to rules")
            else:
                logger.warning("⚠️ OpenAI client not available; falling back to rules-based extraction")
            
            if not extracted_data:
                extracted_data = self.rule_extractor.extract_all_fields(safe_text)
                confidence = 0.70
        
        elif method == 'vision_llm':
            # Vision-LLM extraction
            logger.info("🎯 Using VISION-LLM extraction (GPT-4 Vision)")
            if llm_available:
                try:
                    extracted_data = self.llm_extractor.extract_from_image_gpt4_vision(file_path)
                    confidence = extracted_data.get('confidence', 0.80) if extracted_data else 0.0
                except Exception as e:
                    logger.warning(f"Vision LLM extraction failed: {e}, falling back to rules")
            else:
                logger.warning("⚠️ OpenAI client not available; falling back to rules-based extraction")
            
            if not extracted_data:
                extracted_data = self.rule_extractor.extract_all_fields(safe_text)
                confidence = 0.60 if llm_available else 0.55
        
        logger.info(f"✓ Extraction: {list(extracted_data.keys()) if extracted_data else 'None'}")
        logger.info(f"✓ Confidence: {confidence:.2f}")
        
        return {
            'data': extracted_data or {},
            'confidence': confidence,
            'duration': time.time() - step_start,
            'method': method
        }
    
    def _initialize_result(self) -> Dict:
        """Initialize result dictionary"""
        return {
            'success': False,
            'status': None,
            'receipt_id': None,
            'data': None,
            'error': None,
            'extraction_method': None,
            'extraction_confidence': 0.0,
            'routing_info': {},
            'candidates': {},
            'extraction_decision': {},
            'extracted_data': {},
            'normalized_data': {},
            'validation': {},
            'qa_status': None,
            'qa_warnings': [],
            'processing_times': {},
            'quality_metrics': {}
        }
