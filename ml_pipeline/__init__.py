"""
ML Pipeline Package
Complete receipt processing workflow
"""

from ml_pipeline.smart_router import SmartRouter
from ml_pipeline.candidate_mining import CandidateMiner
from ml_pipeline.extraction_decision import ExtractionDecisionEngine
from ml_pipeline.data_normalizer import DataNormalizer, DataValidator
from ml_pipeline.qa_gate import QualityAssuranceGate, ValidationSummary
from ml_pipeline.worker_queue import JobQueue, ProcessingJob, WorkerProcessor
from ml_pipeline.workflow_pipeline import WorkflowPipeline
from ml_pipeline.analytics import AnalyticsEngine

__all__ = [
    'SmartRouter',
    'CandidateMiner',
    'ExtractionDecisionEngine',
    'DataNormalizer',
    'DataValidator',
    'QualityAssuranceGate',
    'ValidationSummary',
    'JobQueue',
    'ProcessingJob',
    'WorkerProcessor',
    'WorkflowPipeline',
    'AnalyticsEngine',
]

__version__ = '2.0.0'
__description__ = 'Industry-grade receipt processing pipeline'
