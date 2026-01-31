"""
Advanced Document Processor using Docling
Replaces traditional OCR with AI-powered document understanding
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend

logger = logging.getLogger(__name__)


class AdvancedDocumentProcessor:
    """
    Advanced document processing using Docling

    Features:
    - AI-powered layout analysis
    - Table and form extraction
    - Better OCR with modern models
    - Structured data extraction
    - Multi-format support (PDF, images, DOCX, etc.)
    """

    def __init__(self):
        """Initialize Docling processor"""
        # Simple Docling initialization for receipts/invoices
        self.converter = DocumentConverter()

    def process_document(self, file_path: str) -> Dict:
        """
        Process document using Docling

        Args:
            file_path: Path to document file

        Returns:
            {
                'raw_text': str,
                'structured_data': dict,
                'tables': list,
                'images': list,
                'metadata': dict,
                'confidence': float,
                'processing_method': str
            }
        """
        try:
            logger.info(f"🔍 Processing document with Docling: {Path(file_path).name}")

            # Convert document
            result = self.converter.convert(file_path)
            doc = result.document

            # Extract raw text
            raw_text = doc.export_to_markdown()

            # Extract structured data
            structured_data = self._extract_structured_data(doc)

            # Extract tables
            tables = self._extract_tables(doc)

            # Get images (if any)
            images = self._extract_images(doc)

            # Calculate confidence score
            confidence = self._calculate_confidence(raw_text, structured_data)

            return {
                'raw_text': raw_text,
                'structured_data': structured_data,
                'tables': tables,
                'images': images,
                'metadata': {
                    'page_count': len(doc.pages),
                    'file_type': Path(file_path).suffix.lower(),
                    'processing_method': 'docling_ai'
                },
                'confidence': confidence,
                'processing_method': 'docling_ai',
                'success': True
            }

        except Exception as e:
            logger.error(f"Docling processing failed: {e}")
            return {
                'raw_text': '',
                'structured_data': {},
                'tables': [],
                'images': [],
                'metadata': {},
                'confidence': 0.0,
                'processing_method': 'docling_failed',
                'success': False,
                'error': str(e)
            }

    def _extract_structured_data(self, doc) -> Dict:
        """Extract structured data from document"""
        structured = {}

        try:
            # Extract text by sections
            sections = []
            for item in doc.body.children:
                if hasattr(item, 'text'):
                    sections.append(item.text)

            structured['sections'] = sections

            # Look for common receipt patterns
            full_text = doc.export_to_markdown()

            # Extract potential amounts (currency patterns)
            import re
            amounts = re.findall(r'\$?\d+\.?\d{0,2}', full_text)
            structured['potential_amounts'] = amounts

            # Extract dates
            date_patterns = [
                r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}',
                r'\d{2,4}[/-]\d{1,2}[/-]\d{1,2}',
                r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{1,2},?\s+\d{2,4}\b'
            ]

            dates = []
            for pattern in date_patterns:
                dates.extend(re.findall(pattern, full_text, re.IGNORECASE))
            structured['potential_dates'] = list(set(dates))

        except Exception as e:
            logger.warning(f"Structured data extraction failed: {e}")

        return structured

    def _extract_tables(self, doc) -> List[Dict]:
        """Extract tables from document"""
        tables = []

        try:
            for table in doc.tables:
                table_data = {
                    'rows': [],
                    'headers': []
                }

                # Convert table to list of lists
                if hasattr(table, 'export_to_dataframe'):
                    df = table.export_to_dataframe()
                    table_data['rows'] = df.values.tolist()
                    table_data['headers'] = df.columns.tolist()

                tables.append(table_data)

        except Exception as e:
            logger.warning(f"Table extraction failed: {e}")

        return tables

    def _extract_images(self, doc) -> List:
        """Extract images from document"""
        images = []

        try:
            for page in doc.pages:
                if hasattr(page, 'images'):
                    for img in page.images:
                        images.append(img)

        except Exception as e:
            logger.warning(f"Image extraction failed: {e}")

        return images

    def _calculate_confidence(self, raw_text: str, structured_data: Dict) -> float:
        """Calculate processing confidence score"""
        confidence = 0.5  # Base confidence

        # Text length factor
        if len(raw_text) > 100:
            confidence += 0.2
        elif len(raw_text) > 50:
            confidence += 0.1

        # Structured data factor
        if structured_data.get('potential_amounts'):
            confidence += 0.1
        if structured_data.get('potential_dates'):
            confidence += 0.1
        if structured_data.get('sections'):
            confidence += 0.1

        # Table factor
        if structured_data.get('tables'):
            confidence += 0.1

        return min(confidence, 1.0)