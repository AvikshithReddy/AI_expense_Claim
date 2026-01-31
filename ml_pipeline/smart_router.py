"""
Smart Router: Routes input to best possible representation
Uses Advanced Document Processor (Docling) as primary, with OCR fallback
"""
import logging
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional
import os
import pdfplumber
import fitz  # PyMuPDF
from PIL import Image

from ml_pipeline.ocr import TextExtractor
from ml_pipeline.advanced_document_processor import AdvancedDocumentProcessor

logger = logging.getLogger(__name__)


class SmartRouter:
    """
    Routes receipt input to the best extraction method

    Priority:
    1. Advanced Document Processor (Docling) - AI-powered
    2. Traditional OCR fallback
    3. Basic text extraction

    Decision Tree:
    1. Try Docling first (handles all formats)
    2. If Docling fails, fall back to traditional methods
    """

    def __init__(self):
        # Allow disabling Docling when resources are tight (e.g., to avoid EasyOCR model downloads/OOM)
        self.enable_docling = os.getenv("ENABLE_DOCLING", "true").lower() == "true"

        self.advanced_processor = AdvancedDocumentProcessor() if self.enable_docling else None
        self.text_extractor = TextExtractor()  # Fallback (respects OCR_ENGINE env)
        self.min_text_length = 50  # Minimum characters for "good" text
        
    def route(self, file_path: str) -> Dict:
        """
        Route input file and extract best representation

        Priority:
        1. Advanced Document Processor (Docling) - handles all formats
        2. Traditional OCR fallback

        Returns:
            {
                'file_type': 'pdf' | 'image',
                'text_source': 'docling_ai' | 'ocr' | 'pdf_text',
                'raw_text': str,
                'images': [np.ndarray],  # For vision models
                'text_quality_score': float (0-1),
                'ocr_confidence': float (0-1) if OCR used,
                'metadata': dict,
                'structured_data': dict,  # NEW: from Docling
                'tables': list  # NEW: from Docling
            }
        """
        file_path = Path(file_path)
        logger.info(f"🧠 Smart router processing: {file_path}")

        result = {
            'file_type': None,
            'text_source': None,
            'raw_text': None,
            'images': [],
            'text_quality_score': 0.0,
            'ocr_confidence': None,
            'metadata': {},
            'structured_data': {},
            'tables': []
        }

        try:
            # ===== PRIMARY: Try Advanced Document Processor (Docling) =====
            if self.enable_docling and self.advanced_processor:
                logger.info("🤖 Attempting Advanced Document Processor (Docling)...")
                docling_result = self.advanced_processor.process_document(str(file_path))

                if docling_result['success'] and docling_result['confidence'] > 0.3:
                    logger.info(f"✓ Docling successful: {docling_result['confidence']:.2f} confidence")
                    result['file_type'] = Path(file_path).suffix.lower().lstrip('.')
                    result['text_source'] = 'docling_ai'
                    result['raw_text'] = docling_result['raw_text']
                    result['text_quality_score'] = docling_result['confidence']
                    result['metadata'] = docling_result['metadata']
                    result['structured_data'] = docling_result['structured_data']
                    result['tables'] = docling_result['tables']

                    # Convert any PIL images to numpy arrays for vision models
                    if docling_result['images']:
                        result['images'] = [np.array(img) for img in docling_result['images']]

                    return result
            else:
                logger.info("⚙️  Docling disabled via ENABLE_DOCLING env; using OCR fallback.")

            # ===== FALLBACK: Traditional OCR methods =====
            logger.info("⚠️ Docling failed/low confidence, using traditional OCR fallback")
            file_ext = file_path.suffix.lower()

            if file_ext == '.pdf':
                return self._route_pdf_fallback(file_path, result)
            else:
                return self._route_image_fallback(file_path, result)

        except Exception as e:
            logger.error(f"Smart router error: {e}")
            result['error'] = str(e)
            return result
    
    def _route_pdf_fallback(self, file_path: Path, result: Dict) -> Dict:
        """Fallback PDF routing using traditional methods"""
        result['file_type'] = 'pdf'

        # Step A1: Try digital text first
        logger.info("📄 Attempting PDF text extraction (digital text)...")
        text_data = self._extract_pdf_text(file_path)

        if text_data and len(text_data.get('raw_text', '').strip()) >= self.min_text_length:
            logger.info(f"✓ PDF text extraction successful: {len(text_data['raw_text'])} chars")
            result['text_source'] = 'pdf_text'
            result['raw_text'] = text_data['raw_text']
            result['text_quality_score'] = 0.95  # High quality - digital text
            result['metadata'] = text_data.get('metadata', {})
            result['images'] = text_data.get('images', [])
            return result

        # Step A2: Scanned PDF - render to images
        logger.info("📄 PDF text empty/low quality, treating as scanned PDF")
        logger.info("📄 Rendering PDF to images...")
        images = self._pdf_to_images(file_path)
        
        if images:
            result['images'] = images
            logger.info(f"✓ Rendered {len(images)} pages to images")
            # Continue to image processing (OCR)
            return self._route_images(images, result)
        
        logger.error("Failed to render PDF to images")
        result['error'] = "Failed to extract text or render PDF to images"
        return result
    
    def _route_image_fallback(self, file_path: Path, result: Dict) -> Dict:
        """Fallback image routing using traditional OCR"""
        result['file_type'] = 'image'
        
        # Load and quality check
        image = cv2.imread(str(file_path))
        if image is None:
            logger.error(f"Failed to load image: {file_path}")
            result['error'] = "Failed to load image"
            return result
        
        result['images'] = [image]
        return self._route_images([image], result)
    
    def _route_images(self, images: list, result: Dict) -> Dict:
        """Process image array with quality check and OCR"""
        # Quality check
        quality_scores = []
        for idx, img in enumerate(images):
            score = self._assess_image_quality(img)
            quality_scores.append(score)
            logger.info(f"Image {idx} quality score: {score:.2f}")
        
        avg_quality = np.mean(quality_scores) if quality_scores else 0.0
        
        # Light preprocessing if needed
        if avg_quality < 0.7:
            logger.info("⚠️ Low image quality detected, applying preprocessing")
            images = [self._preprocess_image(img) for img in images]
        
        # Run OCR
        logger.info("🎯 Running OCR extraction...")
        ocr_result = self.text_extractor.extract_text(images[0] if len(images) == 1 else images)
        
        result['text_source'] = 'ocr'
        result['raw_text'] = ocr_result.get('raw_text', '')
        result['ocr_confidence'] = ocr_result.get('confidence', 0.0)
        result['text_quality_score'] = ocr_result.get('confidence', avg_quality)
        result['metadata'] = {
            'ocr_tool': ocr_result.get('tool', 'unknown'),
            'text_blocks': ocr_result.get('text_blocks', []),
            'image_quality_score': avg_quality
        }
        
        logger.info(f"✓ OCR extracted {len(result['raw_text'])} chars, confidence: {result['ocr_confidence']:.2f}")
        return result
    
    def _extract_pdf_text(self, file_path: Path) -> Optional[Dict]:
        """Extract digital text from PDF using pdfplumber"""
        try:
            with pdfplumber.open(file_path) as pdf:
                texts = []
                metadata = {
                    'num_pages': len(pdf.pages),
                    'has_digital_text': False
                }
                
                for page_num, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text:
                        texts.append(text)
                
                raw_text = '\n'.join(texts)
                
                if raw_text.strip():
                    metadata['has_digital_text'] = True
                    return {
                        'raw_text': raw_text,
                        'metadata': metadata,
                        'images': []
                    }
                
            return None
            
        except Exception as e:
            logger.warning(f"PDF text extraction failed: {e}")
            return None
    
    def _pdf_to_images(self, file_path: Path) -> list:
        """Render PDF pages to images using PyMuPDF (fitz)"""
        try:
            doc = fitz.open(str(file_path))
            images = []
            for page in doc:
                pix = page.get_pixmap(dpi=200)
                img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                if pix.n == 4:  # RGBA
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
                else:  # RGB
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                images.append(img_array)
            doc.close()
            return images
        except Exception as e:
            logger.error(f"PDF to image conversion failed: {e}")
            return []
    
    def _assess_image_quality(self, image: np.ndarray) -> float:
        """
        Assess image quality (blur, skew, contrast)
        Returns score 0-1
        """
        if image is None or image.size == 0:
            return 0.0
        
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Check blur (Laplacian variance)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            blur_score = min(1.0, laplacian_var / 100.0)  # Normalize
            
            # Check contrast (standard deviation)
            contrast_score = min(1.0, gray.std() / 100.0)
            
            # Combined score
            quality_score = (blur_score + contrast_score) / 2.0
            return min(1.0, max(0.0, quality_score))
            
        except Exception as e:
            logger.warning(f"Quality assessment failed: {e}")
            return 0.5
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Apply light preprocessing: denoise, enhance contrast"""
        try:
            # Denoise
            denoised = cv2.fastNlMeansDenoising(image, None, 10, 10, 21)
            
            # Enhance contrast using CLAHE
            lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
            l_channel, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l_channel = clahe.apply(l_channel)
            enhanced = cv2.merge([l_channel, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            
            return enhanced
        except Exception as e:
            logger.warning(f"Preprocessing failed: {e}, returning original")
            return image
