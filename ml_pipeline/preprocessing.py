"""
Image preprocessing and enhancement module
Handles image acquisition, preprocessing, and enhancement
"""
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Preprocesses and enhances images for better OCR performance
    
    Steps:
    1. Image acquisition and loading
    2. Noise reduction
    3. Contrast enhancement
    4. Thresholding
    5. Deskewing and rotation correction
    """
    
    def __init__(self, target_width: int = 1024):
        """
        Initialize image preprocessor
        
        Args:
            target_width: Target width for resizing images
        """
        self.target_width = target_width
    
    def load_image(self, image_path: str) -> Optional[np.ndarray]:
        """Load image from file"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                # Try with PIL for other formats
                pil_image = Image.open(image_path)
                image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            logger.info(f"Loaded image from {image_path}, shape: {image.shape}")
            return image
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            return None
    
    def resize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image while maintaining aspect ratio
        
        Args:
            image: Input image
            
        Returns:
            Resized image
        """
        height, width = image.shape[:2]
        scale = self.target_width / width
        new_height = int(height * scale)
        resized = cv2.resize(image, (self.target_width, new_height))
        logger.info(f"Resized image to {self.target_width}x{new_height}")
        return resized
    
    def convert_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert image to grayscale"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            logger.info("Converted image to grayscale")
            return gray
        return image
    
    def denoise_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply denoising to reduce noise
        
        Args:
            image: Input grayscale image
            
        Returns:
            Denoised image
        """
        denoised = cv2.fastNlMeansDenoising(image, h=10, templateWindowSize=7, searchWindowSize=21)
        logger.info("Applied denoising filter")
        return denoised
    
    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
        
        Args:
            image: Input grayscale image
            
        Returns:
            Contrast-enhanced image
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)
        logger.info("Enhanced contrast using CLAHE")
        return enhanced
    
    def apply_thresholding(self, image: np.ndarray, method: str = "otsu") -> np.ndarray:
        """
        Apply thresholding for text region enhancement
        
        Args:
            image: Input grayscale image
            method: Thresholding method ('otsu', 'binary', 'adaptive')
            
        Returns:
            Thresholded image
        """
        if method == "otsu":
            _, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif method == "adaptive":
            thresh = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 11, 2)
        else:
            _, thresh = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
        
        logger.info(f"Applied {method} thresholding")
        return thresh
    
    def detect_and_correct_skew(self, image: np.ndarray) -> np.ndarray:
        """
        Detect and correct image skew (rotation)
        
        Args:
            image: Input image (binary or grayscale)
            
        Returns:
            Deskewed image
        """
        try:
            coords = np.column_stack(np.where(image > 0))
            if len(coords) < 4:
                return image
            
            angle = cv2.minAreaRect(cv2.convexHull(coords))[2]
            
            # Only correct small skews, not 90 degree rotations
            # A 90 degree rotation means the image is already correctly oriented
            if angle < -45:
                angle = 90 + angle
            
            # Only apply rotation if skew is small (between -15 and 15 degrees)
            if abs(angle) > 1 and abs(angle) < 15:
                (h, w) = image.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(image, M, (w, h), 
                                        borderMode=cv2.BORDER_REPLICATE)
                logger.info(f"Corrected skew angle: {angle:.2f} degrees")
                return rotated
            elif abs(angle) >= 15:
                logger.info(f"Skew angle {angle:.2f} is too large, skipping correction")
        except Exception as e:
            logger.warning(f"Skew correction failed: {e}")
        
        return image
    
    def remove_noise_morphology(self, image: np.ndarray) -> np.ndarray:
        """
        Remove noise using morphological operations
        
        Args:
            image: Binary image
            
        Returns:
            Cleaned image
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=1)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)
        logger.info("Applied morphological noise removal")
        return cleaned
    
    def preprocess(self, image_path: str, use_thresholding: bool = True) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """
        Complete preprocessing pipeline
        
        Args:
            image_path: Path to input image
            use_thresholding: Whether to apply thresholding
            
        Returns:
            Tuple of (original_resized, preprocessed) images
        """
        # Load image
        image = self.load_image(image_path)
        if image is None:
            return None, None
        
        # Resize
        image = self.resize_image(image)
        original = image.copy()
        
        # Convert to grayscale
        gray = self.convert_to_grayscale(image)
        
        # Denoise
        denoised = self.denoise_image(gray)
        
        # Enhance contrast
        enhanced = self.enhance_contrast(denoised)
        
        # Correct skew
        deskewed = self.detect_and_correct_skew(enhanced)
        
        # Apply thresholding
        if use_thresholding:
            processed = self.apply_thresholding(deskewed, method="adaptive")
            processed = self.remove_noise_morphology(processed)
        else:
            processed = deskewed
        
        logger.info("Preprocessing pipeline completed successfully")
        return original, processed
