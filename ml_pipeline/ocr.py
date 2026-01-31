"""
OCR module for text extraction from images
Supports multiple OCR engines: EasyOCR, Tesseract
"""
import os
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
import pytesseract

# EasyOCR is heavy; import lazily inside initializer to avoid OOM on startup
easyocr = None

logger = logging.getLogger(__name__)


class TextExtractor:
    """
    Extracts text from images using OCR
    
    Features:
    - Multi-language support
    - Text region detection
    - Confidence scoring
    - Bounding box information
    """
    
    def __init__(self, languages: List[str] = None, gpu: bool = False, engine: Optional[str] = None):
        """
        Initialize OCR engine
        
        Args:
            languages: List of language codes (default: ['en'])
            gpu: Whether to use GPU acceleration
            engine: 'easyocr' or 'tesseract'. Defaults to env OCR_ENGINE or 'tesseract' to keep memory light.
        """
        self.languages = languages or ['en']
        self.gpu = gpu
        self.engine = (engine or os.getenv("OCR_ENGINE", "tesseract")).lower()
        self.reader = None  # Lazy-loaded for easyocr to avoid OOM at startup
    
    def _ensure_easyocr(self):
        """Lazily initialize EasyOCR reader (heavy download)."""
        global easyocr
        if self.reader:
            return
        if easyocr is None:
            try:
                import easyocr as _easyocr  # type: ignore
                easyocr = _easyocr
            except Exception as e:
                logger.error(f"Failed to import EasyOCR: {e}")
                raise
        try:
            logger.info(f"Initializing EasyOCR with languages: {self.languages}")
            self.reader = easyocr.Reader(self.languages, gpu=self.gpu)
            logger.info("EasyOCR reader initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize OCR reader: {e}")
            raise
    
    def detect_text_regions(self, image: np.ndarray) -> List[Dict]:
        """
        Detect text regions in image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of detected text regions with bounding boxes
        """
        try:
            if self.engine == "tesseract":
                # Use pytesseract data for boxes
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                data = pytesseract.image_to_data(rgb, output_type=pytesseract.Output.DICT)
                regions = []
                n = len(data['text'])
                for i in range(n):
                    text = data['text'][i]
                    conf = float(data['conf'][i]) if data['conf'][i] != '-1' else 0.0
                    if text.strip():
                        x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                        bbox = np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=np.int32)
                        regions.append({
                            'bbox': bbox.tolist(),
                            'text': text,
                            'confidence': conf,
                            'x': x, 'y': y, 'width': w, 'height': h
                        })
                logger.info(f"Detected {len(regions)} text regions (tesseract)")
                return regions

            # EasyOCR path
            try:
                self._ensure_easyocr()
                results = self.reader.readtext(image, detail=1)
            except Exception as e:
                logger.warning(f"EasyOCR unavailable ({e}); falling back to tesseract path")
                return self.detect_text_regions(image)
            
            regions = []
            for (bbox, text, confidence) in results:
                # Convert bbox format
                bbox_array = np.array(bbox, dtype=np.int32)
                
                region = {
                    'bbox': bbox_array.tolist(),
                    'text': text,
                    'confidence': confidence,
                    'x': int(np.min(bbox_array[:, 0])),
                    'y': int(np.min(bbox_array[:, 1])),
                    'width': int(np.max(bbox_array[:, 0]) - np.min(bbox_array[:, 0])),
                    'height': int(np.max(bbox_array[:, 1]) - np.min(bbox_array[:, 1]))
                }
                regions.append(region)
            
            logger.info(f"Detected {len(regions)} text regions")
            return regions
        
        except Exception as e:
            logger.error(f"Text region detection failed: {e}")
            return []
    
    def extract_text(self, image: np.ndarray, confidence_threshold: float = 0.5) -> Dict:
        """
        Extract all text from image
        
        Args:
            image: Input image (BGR format)
            confidence_threshold: Minimum confidence score to include text
            
        Returns:
            Dictionary with extracted text and metadata
        """
        try:
            if self.engine == "tesseract":
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                data = pytesseract.image_to_data(rgb, output_type=pytesseract.Output.DICT)
                extracted_text = []
                filtered_results = []
                n = len(data['text'])
                for i in range(n):
                    text = data['text'][i]
                    conf = float(data['conf'][i]) if data['conf'][i] != '-1' else 0.0
                    if text.strip() and conf >= confidence_threshold * 100:  # pytesseract conf is 0-100
                        extracted_text.append(text)
                        filtered_results.append({
                            'text': text,
                            'confidence': conf / 100.0,
                            'bbox': [
                                [data['left'][i], data['top'][i]],
                                [data['left'][i] + data['width'][i], data['top'][i]],
                                [data['left'][i] + data['width'][i], data['top'][i] + data['height'][i]],
                                [data['left'][i], data['top'][i] + data['height'][i]]
                            ]
                        })
                raw_text = ' '.join(extracted_text)
                total_regions = len([t for t in data['text'] if t.strip()])
                return {
                    'raw_text': raw_text,
                    'text_regions': filtered_results,
                    'total_regions': total_regions,
                    'confident_regions': len(filtered_results),
                    'average_confidence': np.mean([fr['confidence'] for fr in filtered_results]) if filtered_results else 0,
                    'max_confidence': max([fr['confidence'] for fr in filtered_results]) if filtered_results else 0,
                    'min_confidence': min([fr['confidence'] for fr in filtered_results]) if filtered_results else 0
                }

            # EasyOCR path
            try:
                self._ensure_easyocr()
                results = self.reader.readtext(image, detail=1)
            except Exception as e:
                logger.warning(f"EasyOCR unavailable ({e}); falling back to tesseract path")
                return self.extract_text(image, confidence_threshold)
            
            # Filter by confidence and extract text
            extracted_text = []
            filtered_results = []
            
            for (bbox, text, confidence) in results:
                if confidence >= confidence_threshold:
                    extracted_text.append(text)
                    filtered_results.append({
                        'text': text,
                        'confidence': confidence,
                        'bbox': bbox
                    })
            
            raw_text = ' '.join(extracted_text)
            
            extraction_result = {
                'raw_text': raw_text,
                'text_regions': filtered_results,
                'total_regions': len(results),
                'confident_regions': len(filtered_results),
                'average_confidence': np.mean([r[2] for r in results]) if results else 0,
                'max_confidence': max([r[2] for r in results]) if results else 0,
                'min_confidence': min([r[2] for r in results]) if results else 0
            }
            
            logger.info(f"Extracted text with {len(filtered_results)} confident regions "
                       f"(confidence threshold: {confidence_threshold})")
            return extraction_result
        
        except Exception as e:
            logger.error(f"Text extraction failed: {e}")
            return {
                'raw_text': '',
                'text_regions': [],
                'total_regions': 0,
                'confident_regions': 0,
                'average_confidence': 0,
                'error': str(e)
            }
    
    def visualize_detections(self, image: np.ndarray, regions: List[Dict]) -> np.ndarray:
        """
        Visualize detected text regions on image
        
        Args:
            image: Input image (BGR format)
            regions: List of text regions with bounding boxes
            
        Returns:
            Image with drawn bounding boxes
        """
        visualization = image.copy()
        
        for region in regions:
            bbox = np.array(region['bbox'], dtype=np.int32)
            text = region['text']
            confidence = region['confidence']
            
            # Draw bounding box
            cv2.polylines(visualization, [bbox], True, (0, 255, 0), 2)
            
            # Put text label
            text_label = f"{text[:20]} ({confidence:.2f})"
            cv2.putText(visualization, text_label, (bbox[0, 0], bbox[0, 1] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        logger.info("Created visualization with bounding boxes")
        return visualization
    
    def extract_text_by_region(self, image: np.ndarray, region_of_interest: Tuple[int, int, int, int]) -> str:
        """
        Extract text from a specific region of interest
        
        Args:
            image: Input image
            region_of_interest: (x, y, width, height)
            
        Returns:
            Extracted text from region
        """
        x, y, w, h = region_of_interest
        roi = image[y:y+h, x:x+w]
        
        if roi.size == 0:
            logger.warning(f"Empty ROI: {region_of_interest}")
            return ""
        
        try:
            results = self.reader.readtext(roi, detail=0)
            text = ' '.join(results)
            logger.info(f"Extracted text from region: {text[:50]}")
            return text
        except Exception as e:
            logger.error(f"Failed to extract text from region: {e}")
            return ""


class TextRecognitionProcessor:
    """
    Advanced text recognition and character classification
    """
    
    @staticmethod
    def clean_extracted_text(text: str) -> str:
        """
        Clean extracted text
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Remove special characters that are likely OCR errors
        text = text.replace('\x00', '')
        
        logger.info(f"Cleaned text: {text[:50]}")
        return text
    
    @staticmethod
    def normalize_text(text: str) -> str:
        """
        Normalize text for further processing
        
        Args:
            text: Input text
            
        Returns:
            Normalized text
        """
        # Convert to lowercase for uniformity
        text = text.lower()
        
        # Standard whitespace normalization
        text = ' '.join(text.split())
        
        return text
