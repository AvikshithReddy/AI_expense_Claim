"""
API routes for expense management with workflow integration
Implements receipt upload, processing, analytics, and management endpoints
"""
from fastapi import APIRouter, Depends, UploadFile, File, Query, HTTPException
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
from typing import List, Optional
import logging
import os
import shutil
import sys
import numpy as np
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.database import get_db
from config.settings import settings
from database.schemas import (
    ExpenseCreate, ExpenseUpdate, ExpenseResponse,
    AnalyticsResponse, MonthlySummary, VendorStats, CategoryStats
)
from database.models import Expense, Receipt, ProcessingStatus
from ml_pipeline.workflow_pipeline import WorkflowPipeline
from ml_pipeline.analytics import AnalyticsEngine
from ml_pipeline.worker_queue import JobQueue, WorkerProcessor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["expenses"])

# Initialize components
workflow_pipeline = WorkflowPipeline()
job_queue = JobQueue()
analytics = AnalyticsEngine()

# Ensure upload directory exists
UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# ============================================================================
# STEP 0: UPLOAD & CREATE JOB
# ============================================================================

@router.post("/upload", response_model=dict)
async def upload_receipt(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload receipt and create processing job
    
    Implements Step 0 of workflow:
    1. Validate file
    2. Save raw file
    3. Create Receipt record (status=uploaded)
    4. Queue job
    
    Returns:
        {
            'success': bool,
            'receipt_id': str,
            'job_id': str,
            'file_path': str,
            'status': str
        }
    """
    try:
        # Validate file type
        allowed_extensions = ['.jpg', '.jpeg', '.png', '.pdf']
        file_ext = os.path.splitext(file.filename)[1].lower()
        
        if file_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"File type not allowed. Allowed: {', '.join(allowed_extensions)}"
            )
        
        # Validate file size
        MAX_BYTES = settings.MAX_FILE_SIZE_MB * 1024 * 1024
        file.file.seek(0, os.SEEK_END)
        size = file.file.tell()
        file.file.seek(0)
        if size > MAX_BYTES:
            raise HTTPException(
                status_code=400,
                detail=f"File too large ({size/1024/1024:.1f} MB). Max {settings.MAX_FILE_SIZE_MB} MB"
            )
        
        # Save uploaded file
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, 'wb') as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        logger.info(f"✓ File saved: {file_path}")
        
        # Create Receipt record
        from database.models import Receipt
        receipt = Receipt(
            receipt_id=str(__import__('uuid').uuid4()),
            original_filename=file.filename,
            file_path=str(file_path),
            file_type=file_ext.lstrip('.'),
            file_size_bytes=os.path.getsize(file_path),
            status=ProcessingStatus.UPLOADED
        )
        db.add(receipt)
        db.commit()
        db.refresh(receipt)
        
        logger.info(f"✓ Receipt created: {receipt.receipt_id}")
        
        # Queue job
        job = job_queue.enqueue(str(file_path), receipt.receipt_id)
        logger.info(f"✓ Job queued: {job.job_id}")
        
        return {
            'success': True,
            'receipt_id': receipt.receipt_id,
            'job_id': job.job_id,
            'file_path': str(file_path),
            'status': ProcessingStatus.UPLOADED.value,
            'message': 'Receipt uploaded and queued for processing'
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@router.post("/process/{job_id}")
async def process_job(
    job_id: str,
    db: Session = Depends(get_db)
):
    """
    Process a queued job (executes full workflow)
    
    Executes Steps 1-7 of workflow
    
    Returns:
        Processed expense data with database ID
    """
    try:
        job = job_queue.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        
        logger.info(f"Processing job: {job_id}")
        
        def _to_float(val):
            try:
                return float(val)
            except (TypeError, ValueError):
                return None

        def _sanitize(obj):
            """Recursively convert numpy/scalar types to JSON-safe builtins."""
            if isinstance(obj, np.generic):
                return obj.item()
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {k: _sanitize(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_sanitize(v) for v in obj]
            if isinstance(obj, tuple):
                return tuple(_sanitize(v) for v in obj)
            return obj
        
        # Execute workflow
        result = workflow_pipeline.process_receipt(job.file_path, db, receipt_id=job.receipt_id)
        # Drop heavy/non-serializable blobs (images)
        if result.get('routing_info') and result['routing_info'].get('images'):
            result['routing_info']['images'] = []
        result = _sanitize(result)
        
        if not result['success']:
            job_queue.update_job_status(job_id, job_queue.jobs[job_id].status, error=result.get('error'))
            encoded = jsonable_encoder(result, custom_encoder={np.generic: lambda v: v.item()})
            return JSONResponse(status_code=500, content=encoded)
        
        # Store in database
        if result['data'] and db:
            try:
                # Create Receipt entry with extracted content
                receipt = db.query(Receipt).filter(
                    Receipt.receipt_id == result['data']['receipt_id']
                ).first()
                
                if receipt:
                    receipt.status = ProcessingStatus[result['qa_status'].upper()]
                    receipt.raw_text = result.get('routing_info', {}).get('raw_text')
                    receipt.candidates = result.get('candidates')
                    receipt.text_quality_score = _to_float(result.get('routing_info', {}).get('text_quality_score'))
                    receipt.ocr_confidence = _to_float(result.get('routing_info', {}).get('ocr_confidence'))
                
                # Create Expense entry
                expense = Expense(
                    receipt_id=receipt.id if receipt else None,
                    vendor_name=result['data'].get('vendor_name', 'Unknown'),
                    vendor_category=result['data'].get('vendor_category'),
                    transaction_date=datetime.fromisoformat(result['data']['transaction_date']) if result['data'].get('transaction_date') else None,
                    amount=float(result['data']['amount']) if result['data'].get('amount') else None,
                    subtotal=float(result['data']['subtotal']) if result['data'].get('subtotal') else None,
                    tax=float(result['data']['tax']) if result['data'].get('tax') else None,
                    tip=float(result['data']['tip']) if result['data'].get('tip') else None,
                    currency=result['data'].get('currency', 'USD'),
                    description=result['data'].get('description'),
                    line_items=result['data'].get('line_items'),
                    extraction_method=result['extraction_method'],
                    extraction_confidence=result['extraction_confidence'],
                    is_validated=result['qa_status'] == 'processed',
                    validation_notes=' | '.join(result.get('qa_warnings', [])) if result.get('qa_warnings') else None,
                    raw_json=result.get('extracted_data')
                )
                db.add(expense)
                db.commit()
                db.refresh(expense)
                
                result['database_id'] = expense.id
                logger.info(f"✓ Expense stored: ID {expense.id}")
                
            except Exception as e:
                logger.error(f"Database storage error: {e}")
                result['database_error'] = str(e)
        
        # Update job
        job_queue.update_job_status(
            job_id,
            job_queue.jobs[job_id].status,
            progress=1.0,
            result=_sanitize(result)
        )
        
        encoded = jsonable_encoder(_sanitize(result), custom_encoder={np.generic: lambda v: v.item()})
        return JSONResponse(content=encoded)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Process error: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


# ============================================================================
# JOB MANAGEMENT
# ============================================================================

@router.get("/jobs/{job_id}")
def get_job_status(job_id: str):
    """Get job status and results"""
    job = job_queue.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    
    return job.to_dict()


@router.get("/jobs")
def get_queue_stats():
    """Get queue statistics"""
    return job_queue.get_queue_stats()


# ============================================================================
# EXPENSE MANAGEMENT
# ============================================================================

@router.get("/expenses", response_model=List[ExpenseResponse])
def get_expenses(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    category: Optional[str] = None,
    vendor: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Get all expenses with optional filtering
    """
    try:
        query = db.query(Expense)
        
        if start_date:
            start_dt = datetime.fromisoformat(start_date)
            query = query.filter(Expense.transaction_date >= start_dt)
        
        if end_date:
            end_dt = datetime.fromisoformat(end_date)
            query = query.filter(Expense.transaction_date <= end_dt)
        
        if category:
            query = query.filter(Expense.expense_category == category)
        
        if vendor:
            query = query.filter(Expense.vendor_name.ilike(f"%{vendor}%"))
        
        expenses = query.offset(skip).limit(limit).all()
        return expenses
    
    except Exception as e:
        logger.error(f"Get expenses error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/expenses/{expense_id}", response_model=ExpenseResponse)
def get_expense(expense_id: int, db: Session = Depends(get_db)):
    """Get single expense by ID"""
    expense = db.query(Expense).filter(Expense.id == expense_id).first()
    if not expense:
        raise HTTPException(status_code=404, detail="Expense not found")
    return expense


@router.put("/expenses/{expense_id}", response_model=ExpenseResponse)
def update_expense(
    expense_id: int,
    update_data: ExpenseUpdate,
    db: Session = Depends(get_db)
):
    """Update expense (manual corrections)"""
    expense = db.query(Expense).filter(Expense.id == expense_id).first()
    if not expense:
        raise HTTPException(status_code=404, detail="Expense not found")
    
    update_dict = update_data.dict(exclude_unset=True)
    for key, value in update_dict.items():
        setattr(expense, key, value)
    
    db.commit()
    db.refresh(expense)
    return expense


@router.delete("/expenses/{expense_id}")
def delete_expense(expense_id: int, db: Session = Depends(get_db)):
    """Delete expense"""
    expense = db.query(Expense).filter(Expense.id == expense_id).first()
    if not expense:
        raise HTTPException(status_code=404, detail="Expense not found")
    
    db.delete(expense)
    db.commit()
    
    return {"message": "Expense deleted"}


# ============================================================================
# ANALYTICS ENDPOINTS
# ============================================================================

@router.get("/analytics/total")
def get_total_spending(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Get total spending summary"""
    start_dt = datetime.fromisoformat(start_date) if start_date else None
    end_dt = datetime.fromisoformat(end_date) if end_date else None
    return analytics.total_spend(db, start_dt, end_dt)


@router.get("/analytics/by-merchant")
def get_spending_by_merchant(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    limit: int = 20,
    db: Session = Depends(get_db)
):
    """Get spending breakdown by merchant"""
    start_dt = datetime.fromisoformat(start_date) if start_date else None
    end_dt = datetime.fromisoformat(end_date) if end_date else None
    return analytics.spend_by_merchant(db, start_dt, end_dt, limit)


@router.get("/analytics/by-category")
def get_spending_by_category(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Get spending breakdown by category"""
    start_dt = datetime.fromisoformat(start_date) if start_date else None
    end_dt = datetime.fromisoformat(end_date) if end_date else None
    return analytics.spend_by_category(db, start_dt, end_dt)


@router.get("/analytics/monthly")
def get_monthly_summary(
    months: int = 12,
    db: Session = Depends(get_db)
):
    """Get monthly spending summary"""
    return analytics.monthly_summary(db, months)


@router.get("/analytics/daily")
def get_daily_summary(
    days: int = 30,
    db: Session = Depends(get_db)
):
    """Get daily spending summary"""
    return analytics.daily_summary(db, days)


@router.get("/analytics/top-merchants")
def get_top_merchants(
    limit: int = 10,
    db: Session = Depends(get_db)
):
    """Get top merchants by transaction count"""
    return analytics.top_merchants(db, limit)


@router.get("/analytics/trend")
def get_spending_trend(
    days: int = 30,
    db: Session = Depends(get_db)
):
    """Get spending trend"""
    return analytics.spending_trend(db, days)


@router.get("/analytics/summary")
def get_comprehensive_summary(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Get comprehensive analytics summary"""
    start_dt = datetime.fromisoformat(start_date) if start_date else datetime.now() - timedelta(days=30)
    end_dt = datetime.fromisoformat(end_date) if end_date else datetime.now()
    return analytics.date_range_summary(db, start_dt, end_dt)


# ============================================================================
# HEALTH & STATUS
# ============================================================================

@router.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '2.0.0-workflow',
        'components': {
            'workflow_pipeline': 'ready',
            'job_queue': 'ready',
            'analytics_engine': 'ready'
        }
    }


@router.get("/status")
def system_status(db: Session = Depends(get_db)):
    """Get system status and statistics"""
    try:
        total_expenses = db.query(Expense).count()
        processed_count = db.query(Expense).filter(Expense.is_validated == True).count()
        pending_count = db.query(Expense).filter(Expense.is_validated == False).count()
        
        return {
            'status': 'operational',
            'timestamp': datetime.now().isoformat(),
            'statistics': {
                'total_expenses': total_expenses,
                'processed': processed_count,
                'pending_review': pending_count,
                'queue_size': job_queue.get_queue_stats()['queue_size']
            }
        }
    except Exception as e:
        logger.error(f"Status check error: {e}")
        return {'status': 'error', 'detail': str(e)}
