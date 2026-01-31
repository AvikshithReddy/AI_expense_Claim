"""
Worker Queue: Job queue for async receipt processing (Celery/Redis)
Handles queuing, status tracking, and callback management
"""
import logging
import uuid
import json
from datetime import datetime
from typing import Dict, Optional
from enum import Enum

logger = logging.getLogger(__name__)


class JobStatus(str, Enum):
    """Job processing status"""
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ProcessingJob:
    """
    Represents a receipt processing job
    Can be queued for async processing or executed synchronously
    """
    
    def __init__(self, file_path: str, receipt_id: Optional[str] = None):
        self.job_id = str(uuid.uuid4())
        self.receipt_id = receipt_id or str(uuid.uuid4())
        self.file_path = file_path
        
        self.status = JobStatus.QUEUED
        self.created_at = datetime.now()
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None
        
        self.result: Optional[Dict] = None
        self.error: Optional[str] = None
        self.progress: float = 0.0  # 0-1
        
    def to_dict(self) -> Dict:
        """Convert job to dictionary"""
        return {
            'job_id': self.job_id,
            'receipt_id': self.receipt_id,
            'file_path': self.file_path,
            'status': self.status.value,
            'created_at': self.created_at.isoformat(),
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
            'result': self.result,
            'error': self.error,
            'progress': self.progress
        }


class JobQueue:
    """
    Simple in-memory job queue (production: use Celery + Redis)
    """
    
    def __init__(self):
        self.jobs: Dict[str, ProcessingJob] = {}
        self.queue: list = []
    
    def enqueue(self, file_path: str, receipt_id: Optional[str] = None) -> ProcessingJob:
        """
        Enqueue a receipt for processing
        
        Returns:
            ProcessingJob
        """
        job = ProcessingJob(file_path, receipt_id)
        self.jobs[job.job_id] = job
        self.queue.append(job.job_id)
        
        logger.info(f"Enqueued job {job.job_id} for receipt {job.receipt_id}")
        return job
    
    def get_job(self, job_id: str) -> Optional[ProcessingJob]:
        """Get job by ID"""
        return self.jobs.get(job_id)
    
    def update_job_status(self, job_id: str, status: JobStatus, 
                         progress: float = None, result: Dict = None, 
                         error: str = None) -> Optional[ProcessingJob]:
        """Update job status"""
        job = self.jobs.get(job_id)
        if not job:
            return None
        
        job.status = status
        if progress is not None:
            job.progress = progress
        if result:
            job.result = result
        if error:
            job.error = error
        
        if status == JobStatus.PROCESSING and not job.started_at:
            job.started_at = datetime.now()
        elif status in [JobStatus.COMPLETED, JobStatus.FAILED]:
            job.completed_at = datetime.now()
        
        logger.info(f"Job {job_id} status updated to {status.value}")
        return job
    
    def get_next_job(self) -> Optional[ProcessingJob]:
        """Get next job from queue"""
        if self.queue:
            job_id = self.queue.pop(0)
            return self.jobs.get(job_id)
        return None
    
    def get_queue_stats(self) -> Dict:
        """Get queue statistics"""
        statuses = {}
        for job in self.jobs.values():
            status = job.status.value
            statuses[status] = statuses.get(status, 0) + 1
        
        return {
            'total_jobs': len(self.jobs),
            'queued_count': len(self.queue),
            'status_breakdown': statuses,
            'queue_size': len(self.queue)
        }


class WorkerProcessor:
    """
    Worker that processes jobs from the queue
    In production, this would be a Celery task
    """
    
    def __init__(self, queue: JobQueue, pipeline_processor=None):
        self.queue = queue
        self.pipeline_processor = pipeline_processor
    
    def process_job(self, job: ProcessingJob) -> Dict:
        """
        Process a single job
        
        Steps:
        1. Update status to PROCESSING
        2. Run processing pipeline
        3. Update status based on result
        4. Return result
        """
        try:
            logger.info(f"Processing job {job.job_id}")
            self.queue.update_job_status(job.job_id, JobStatus.PROCESSING, progress=0.0)
            
            # Process file
            if not self.pipeline_processor:
                raise Exception("Pipeline processor not configured")
            
            result = self.pipeline_processor.process_receipt(job.file_path)
            
            # Update progress
            self.queue.update_job_status(job.job_id, JobStatus.PROCESSING, progress=0.8)
            
            # Mark as completed
            self.queue.update_job_status(
                job.job_id,
                JobStatus.COMPLETED,
                progress=1.0,
                result=result
            )
            
            logger.info(f"✓ Job {job.job_id} completed successfully")
            return result
            
        except Exception as e:
            logger.error(f"✗ Job {job.job_id} failed: {e}")
            self.queue.update_job_status(
                job.job_id,
                JobStatus.FAILED,
                error=str(e)
            )
            return {
                'success': False,
                'error': str(e),
                'job_id': job.job_id
            }
    
    def process_queue(self) -> Dict:
        """
        Process all jobs in queue (blocking)
        Production: this would be run by Celery workers
        """
        stats = {
            'processed': 0,
            'failed': 0,
            'total': len(self.queue.queue)
        }
        
        while True:
            job = self.queue.get_next_job()
            if not job:
                break
            
            result = self.process_job(job)
            if result.get('success'):
                stats['processed'] += 1
            else:
                stats['failed'] += 1
        
        logger.info(f"Queue processing complete: {stats}")
        return stats


class AsyncJobManager:
    """
    Manager for async job processing with callbacks
    Production: integrate with Celery result backend
    """
    
    def __init__(self, queue: JobQueue):
        self.queue = queue
        self.callbacks = {}  # job_id -> callback function
    
    def register_callback(self, job_id: str, callback_fn):
        """Register callback for job completion"""
        self.callbacks[job_id] = callback_fn
        logger.info(f"Callback registered for job {job_id}")
    
    def trigger_callback(self, job_id: str, result: Dict):
        """Trigger callback when job completes"""
        callback = self.callbacks.pop(job_id, None)
        if callback:
            try:
                callback(result)
                logger.info(f"Callback executed for job {job_id}")
            except Exception as e:
                logger.error(f"Callback failed for job {job_id}: {e}")
    
    def get_job_status(self, job_id: str) -> Optional[Dict]:
        """Get job status for API"""
        job = self.queue.get_job(job_id)
        if not job:
            return None
        
        return job.to_dict()
