"""
Enhanced LLM-based receipt extraction with GPT-4 Vision and multiple fallbacks
This is the PRIMARY extraction method for the AI Expense System
"""
import base64
import json
import logging
from typing import Dict, Optional, Tuple, List
from datetime import datetime
from pathlib import Path
import os
import sys

logger = logging.getLogger(__name__)

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

from config.settings import settings

# Import OpenAI with proper error handling
try:
    from openai import OpenAI, APIError, APIConnectionError, RateLimitError
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI library not installed. Install with: pip install openai")


class LLMReceiptExtractor:
    """
    PRIMARY extraction method using OpenAI's GPT-4 Vision and GPT-3.5-Turbo
    
    Flow:
    1. GPT-4 Vision API: Direct image understanding (best quality)
    2. GPT-3.5 Turbo: OCR text processing (fallback)
    3. Regex extraction: Last resort fallback
    
    This ensures receipt data extraction works even with poor image quality.
    """
    
    def __init__(self):
        """Initialize OpenAI client with API key"""
        self.client = None
        
        # Try to get API key from multiple sources
        self.api_key = None
        
        # Source 1: Environment variable
        self.api_key = os.getenv('OPENAI_API_KEY')
        
        # Source 2: Settings object
        if not self.api_key or self.api_key == 'sk-test-key':
            if hasattr(settings, 'LLM_API_KEY'):
                self.api_key = settings.LLM_API_KEY
        
        # Validate API key
        if not self.api_key or self.api_key == 'sk-test-key' or self.api_key.startswith('YOUR_'):
            logger.warning("⚠️  OpenAI API key not configured properly!")
            logger.warning("   Set environment variable: export OPENAI_API_KEY='sk-your-key'")
            logger.warning("   Or add to .env file: OPENAI_API_KEY=sk-your-key")
            self.api_key = None
        else:
            logger.info(f"✓ OpenAI API key loaded ({self.api_key[:20]}...)")
        
        # Initialize OpenAI client
        if self.api_key:
            try:
                if OPENAI_AVAILABLE:
                    self.client = OpenAI(api_key=self.api_key)
                    logger.info("✓ OpenAI client initialized successfully")
                else:
                    logger.error("❌ OpenAI library not available")
            except Exception as e:
                logger.error(f"❌ Failed to initialize OpenAI client: {e}")
                self.client = None
    
    def extract_from_image_gpt4_vision(self, image_path: str) -> Optional[Dict]:
        """
        USE GPT-4 VISION for direct image understanding
        This is the most powerful method - reads the image directly!
        
        Args:
            image_path: Path to receipt image
            
        Returns:
            Extracted data dictionary or None
        """
        if not self.client or not OPENAI_AVAILABLE:
            logger.warning("GPT-4 Vision: OpenAI client not initialized")
            return None
        
        try:
            # Read and encode image
            with open(image_path, 'rb') as img_file:
                image_data = base64.standard_b64encode(img_file.read()).decode('utf-8')
            
            # Determine image type
            file_ext = Path(image_path).suffix.lower()
            media_type_map = {
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg',
                '.png': 'image/png',
                '.gif': 'image/gif',
                '.webp': 'image/webp'
            }
            media_type = media_type_map.get(file_ext, 'image/jpeg')
            
            logger.info(f"🖼️  Using GPT-4 Vision to analyze receipt image ({media_type})")
            
            # Try multiple models for vision capability
            models_to_try = ["gpt-4-turbo", "gpt-4-vision-preview", "gpt-4o"]
            response = None
            last_error = None
            
            for model in models_to_try:
                try:
                    logger.info(f"   Trying model: {model}")
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:{media_type};base64,{image_data}"
                                        }
                                    },
                                    {
                                        "type": "text",
                                        "text": self._get_vision_extraction_prompt()
                                    }
                                ]
                            }
                        ],
                        temperature=0.2,
                        max_tokens=1000
                    )
                    logger.info(f"✓ Model {model} succeeded")
                    break
                except Exception as e:
                    last_error = str(e)
                    logger.debug(f"   Model {model} failed: {e}")
                    continue
            
            if response is None:
                logger.warning(f"All vision models failed. Last error: {last_error}")
                return None
            
            result_text = response.choices[0].message.content
            logger.info(f"✓ GPT-4 Vision response received ({len(result_text)} chars)")
            
            # Parse JSON response
            extracted = self._parse_llm_response(result_text)
            if extracted and extracted.get('vendor_name'):
                logger.info(f"✓ GPT-4 Vision extraction successful: {extracted.get('vendor_name')}")
                return extracted
            else:
                logger.warning("✓ Got response but no vendor_name extracted")
                return None
                
        except Exception as e:
            error_msg = str(e)
            if "model_not_found" in error_msg:
                logger.warning("ℹ️  GPT-4-vision-preview not available in your account")
                logger.info("   Please use: gpt-4-turbo or contact OpenAI for access")
            elif "rate_limit" in error_msg.lower():
                logger.warning("⚠️  OpenAI rate limit exceeded")
            else:
                logger.warning(f"GPT-4 Vision failed: {e}")
        
        return None
    
    def extract_from_text_gpt35(self, ocr_text: str) -> Optional[Dict]:
        """
        FALLBACK: Use GPT-3.5 Turbo for OCR text processing
        When OCR produces text, send it to LLM for structured extraction
        
        Args:
            ocr_text: Text extracted from OCR
            
        Returns:
            Extracted data dictionary or None
        """
        if not self.client or not OPENAI_AVAILABLE or not ocr_text:
            return None
        
        try:
            logger.info("📝 Using GPT-3.5 Turbo for text extraction")
            
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert at extracting structured data from receipt text. Extract expense information and return ONLY valid JSON."
                    },
                    {
                        "role": "user",
                        "content": self._get_text_extraction_prompt(ocr_text)
                    }
                ],
                temperature=0.1,
                max_tokens=500
            )
            
            result_text = response.choices[0].message.content
            logger.info(f"✓ GPT-3.5 response received ({len(result_text)} chars)")
            
            extracted = self._parse_llm_response(result_text)
            if extracted:
                logger.info(f"✓ GPT-3.5 extraction successful: {extracted.get('vendor_name')}")
                return extracted
                
        except APIError as e:
            logger.warning(f"OpenAI API error: {e}")
        except APIConnectionError as e:
            logger.warning(f"OpenAI connection error: {e}")
        except RateLimitError as e:
            logger.warning(f"OpenAI rate limit: {e}")
        except Exception as e:
            logger.warning(f"GPT-3.5 extraction failed: {e}")
        
        return None
    
    def _get_vision_extraction_prompt(self) -> str:
        """Prompt for GPT-4 Vision to analyze receipt images"""
        return """Analyze this receipt image and extract ALL financial and vendor information.

Return ONLY valid JSON in this exact format (no markdown, no extra text):
{
    "vendor_name": "Store/Restaurant name",
    "vendor_category": "Type of business",
    "amount": 0.00,
    "currency": "USD",
    "transaction_date": "YYYY-MM-DD",
    "transaction_time": "HH:MM:SS",
    "items": ["item1", "item2", "item3"],
    "payment_method": "Cash/Card type",
    "category": "Food & Dining/Travel/etc",
    "tax_amount": 0.00,
    "subtotal": 0.00,
    "notes": "Any additional details"
}

CRITICAL RULES:
- amount: FINAL TOTAL AMOUNT PAID (not store number or item price)
- transaction_date: Receipt date in ISO format (YYYY-MM-DD)
- vendor_name: Business name from top/header of receipt
- items: Actual items purchased (skip receipts that don't show items)
- Use null for any field you cannot determine
- RETURN ONLY THE JSON, nothing else"""
    
    def _get_text_extraction_prompt(self, ocr_text: str) -> str:
        """Prompt for GPT-3.5 to process OCR text"""
        return f"""Extract structured expense data from this receipt text:

---
{ocr_text}
---

Return ONLY valid JSON (no markdown code blocks, no explanations):
{{
    "vendor_name": "Store/Restaurant name",
    "vendor_category": "Type of business",
    "amount": 0.00,
    "currency": "USD",
    "transaction_date": "YYYY-MM-DD",
    "transaction_time": "HH:MM:SS",
    "items": ["item1", "item2"],
    "payment_method": "Cash/Card",
    "category": "Food & Dining/Travel/etc",
    "tax_amount": 0.00,
    "subtotal": 0.00,
    "notes": "Any additional details"
}}

CRITICAL:
- amount is the FINAL PAYMENT TOTAL, not store/register numbers
- Use null for unknown fields
- Return JSON only, no other text"""
    
    def _parse_llm_response(self, response_text: str) -> Optional[Dict]:
        """
        Parse LLM JSON response with error handling
        
        Args:
            response_text: LLM response text
            
        Returns:
            Parsed dictionary or None
        """
        try:
            # Remove markdown code blocks if present
            text = response_text.strip()
            if text.startswith('```json'):
                text = text[7:]
            if text.startswith('```'):
                text = text[3:]
            if text.endswith('```'):
                text = text[:-3]
            
            text = text.strip()
            
            # Parse JSON
            data = json.loads(text)
            
            # Normalize amount to float
            if 'amount' in data and data['amount']:
                try:
                    data['amount'] = float(data['amount'])
                except (ValueError, TypeError):
                    data['amount'] = None
            
            # Normalize date
            if 'transaction_date' in data and data['transaction_date']:
                try:
                    from dateutil import parser
                    parsed_date = parser.parse(data['transaction_date'])
                    data['transaction_date'] = parsed_date.strftime('%Y-%m-%d')
                except:
                    data['transaction_date'] = None
            
            logger.debug(f"✓ Parsed LLM response: {data.get('vendor_name')}")
            return data
            
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON response: {e}")
            logger.debug(f"Response was: {response_text[:200]}")
            return None
        except Exception as e:
            logger.warning(f"Error parsing response: {e}")
            return None
    
    def extract_all_fields(self, image_path: str, ocr_text: Optional[str] = None) -> Dict:
        """
        MAIN EXTRACTION METHOD with comprehensive fallbacks
        
        Strategy:
        1. Try GPT-4 Vision (best for images)
        2. Fallback to GPT-3.5 with OCR text
        3. Fallback to regex extraction
        4. Return best available result
        
        Args:
            image_path: Path to receipt image
            ocr_text: Optional OCR-extracted text
            
        Returns:
            Dictionary with extracted fields
        """
        logger.info("🚀 Starting LLM-based receipt extraction")
        
        best_result = None
        error_msg = None
        
        # Method 1: GPT-4 Vision (if image exists and file is valid)
        if image_path and os.path.exists(image_path):
            if self.client:
                try:
                    logger.info(f"📸 Attempting GPT-4 Vision on {os.path.basename(image_path)}")
                    vision_result = self.extract_from_image_gpt4_vision(image_path)
                    if vision_result and vision_result.get('vendor_name'):
                        logger.info("✓ GPT-4 Vision extraction successful")
                        return vision_result
                    else:
                        logger.warning("GPT-4 Vision returned incomplete data")
                        best_result = vision_result  # Keep as backup
                except Exception as e:
                    error_msg = f"GPT-4 Vision failed: {str(e)}"
                    logger.warning(f"⚠️ {error_msg}")
            else:
                logger.warning("⚠️ OpenAI client not initialized (API key missing?)")
        
        # Method 2: GPT-3.5 with OCR text (fallback)
        if ocr_text and len(ocr_text.strip()) > 20:
            if self.client:
                try:
                    logger.info("📝 Attempting GPT-3.5 Turbo text extraction")
                    text_result = self.extract_from_text_gpt35(ocr_text)
                    if text_result and text_result.get('vendor_name'):
                        logger.info("✓ GPT-3.5 text extraction successful")
                        return text_result
                    elif text_result and not best_result:
                        best_result = text_result  # Keep as backup
                except Exception as e:
                    logger.warning(f"⚠️ GPT-3.5 extraction failed: {e}")
        
        # Method 3: Regex/Advanced extraction as last resort
        if ocr_text and len(ocr_text.strip()) > 10:
            try:
                logger.info("🔍 Attempting regex-based extraction as fallback")
                from ml_pipeline.advanced_extraction import AdvancedFieldExtractor
                regex_extractor = AdvancedFieldExtractor(use_llm=False)
                regex_result = regex_extractor.extract_all_fields(ocr_text)
                if regex_result and regex_result.get('vendor_name'):
                    logger.info("✓ Regex extraction successful")
                    regex_result['extraction_method'] = 'regex_fallback'
                    return regex_result
                elif regex_result and not best_result:
                    best_result = regex_result
            except Exception as e:
                logger.warning(f"⚠️ Regex extraction failed: {e}")
        
        # Return best result found, or structured error with OCR text
        if best_result:
            logger.warning(f"⚠️ Using partial/incomplete extraction result")
            return best_result
        
        # Last resort: return partial data with OCR text for manual review
        logger.error(f"❌ All extraction methods failed: {error_msg or 'Unknown error'}")
        return {
            'vendor_name': None,
            'amount': None,
            'transaction_date': None,
            'items': [],
            'currency': 'USD',
            'vendor_category': 'Unknown',
            'category': 'Other',
            'payment_method': None,
            'description': ocr_text[:200] if ocr_text else None,
            'extracted_text': ocr_text,
            'extraction_error': error_msg or 'LLM extraction failed - check API key configuration. Using OCR fallback.',
            'extraction_method': 'failed'
        }


# Initialize global extractor
llm_extractor = None

def get_llm_extractor() -> LLMReceiptExtractor:
    """Get or create global LLM extractor"""
    global llm_extractor
    if llm_extractor is None:
        llm_extractor = LLMReceiptExtractor()
    return llm_extractor
