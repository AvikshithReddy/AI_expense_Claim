"""
Analytics Layer: Retrieval and analytics endpoints
Provides aggregated spend analysis, trends, and reports
"""
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from decimal import Decimal
from sqlalchemy import func, and_
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


class AnalyticsEngine:
    """
    Analytics queries and reports for expense data
    Provides spend analysis, trends, breakdowns
    """
    
    def __init__(self):
        pass
    
    @staticmethod
    def spend_by_merchant(db: Session, 
                         start_date: Optional[datetime] = None,
                         end_date: Optional[datetime] = None,
                         limit: int = 20) -> List[Dict]:
        """
        Get spending by merchant
        
        Returns:
            [{'merchant': str, 'total': Decimal, 'count': int, 'avg': Decimal}]
        """
        from database.models import Expense
        
        query = db.query(
            Expense.vendor_name,
            func.sum(Expense.amount).label('total'),
            func.count(Expense.id).label('count'),
            func.avg(Expense.amount).label('avg')
        )
        
        filters = [Expense.amount > 0]
        
        if start_date:
            filters.append(Expense.transaction_date >= start_date)
        if end_date:
            filters.append(Expense.transaction_date <= end_date)
        
        query = query.where(and_(*filters))
        
        results = (query
                  .group_by(Expense.vendor_name)
                  .order_by(func.sum(Expense.amount).desc())
                  .limit(limit)
                  .all())
        
        return [
            {
                'merchant': r[0],
                'total': float(r[1]) if r[1] else 0,
                'count': r[2],
                'avg': float(r[3]) if r[3] else 0
            }
            for r in results
        ]
    
    @staticmethod
    def spend_by_category(db: Session,
                         start_date: Optional[datetime] = None,
                         end_date: Optional[datetime] = None) -> List[Dict]:
        """
        Get spending by expense category
        
        Returns:
            [{'category': str, 'total': Decimal, 'count': int, 'pct': float}]
        """
        from database.models import Expense
        
        query = db.query(
            Expense.expense_category,
            func.sum(Expense.amount).label('total'),
            func.count(Expense.id).label('count')
        )
        
        filters = [Expense.amount > 0]
        
        if start_date:
            filters.append(Expense.transaction_date >= start_date)
        if end_date:
            filters.append(Expense.transaction_date <= end_date)
        
        query = query.where(and_(*filters))
        
        results = (query
                  .group_by(Expense.expense_category)
                  .order_by(func.sum(Expense.amount).desc())
                  .all())
        
        # Calculate percentages
        grand_total = sum(float(r[1] or 0) for r in results)
        
        return [
            {
                'category': r[0],
                'total': float(r[1]) if r[1] else 0,
                'count': r[2],
                'pct': (float(r[1] or 0) / grand_total * 100) if grand_total > 0 else 0
            }
            for r in results
        ]
    
    @staticmethod
    def monthly_summary(db: Session, 
                       months: int = 12) -> List[Dict]:
        """
        Get monthly spending summary
        
        Returns:
            [{'month': str (YYYY-MM), 'total': Decimal, 'count': int, 'avg': Decimal}]
        """
        from database.models import Expense
        # SQLite doesn't support date_trunc; use strftime there, keep date_trunc for Postgres
        dialect = db.bind.dialect.name if db.bind and db.bind.dialect else "unknown"
        if dialect == "sqlite":
            month_expr = func.strftime("%Y-%m-01", Expense.transaction_date)
        else:
            month_expr = func.date_trunc('month', Expense.transaction_date)

        results = (db.query(
            month_expr.label('month'),
            func.sum(Expense.amount).label('total'),
            func.count(Expense.id).label('count'),
            func.avg(Expense.amount).label('avg')
        )
        .filter(and_(
            Expense.amount > 0,
            Expense.transaction_date >= datetime.now() - timedelta(days=30*months)
        ))
        .group_by(month_expr)
        .order_by(month_expr.desc())
        .all())
        
        return [
            {
                'month': (r[0].strftime('%Y-%m') if hasattr(r[0], "strftime") else str(r[0])[:7]) if r[0] else None,
                'total': float(r[1]) if r[1] else 0,
                'count': r[2],
                'avg': float(r[3]) if r[3] else 0
            }
            for r in results
        ]
    
    @staticmethod
    def daily_summary(db: Session,
                     days: int = 30) -> List[Dict]:
        """Get daily spending summary"""
        from database.models import Expense
        
        results = (db.query(
            func.date(Expense.transaction_date).label('date'),
            func.sum(Expense.amount).label('total'),
            func.count(Expense.id).label('count')
        )
        .filter(and_(
            Expense.amount > 0,
            Expense.transaction_date >= datetime.now() - timedelta(days=days)
        ))
        .group_by(func.date(Expense.transaction_date))
        .order_by(func.date(Expense.transaction_date).desc())
        .all())
        
        return [
            {
                'date': str(r[0]) if r[0] else None,
                'total': float(r[1]) if r[1] else 0,
                'count': r[2]
            }
            for r in results
        ]
    
    @staticmethod
    def total_spend(db: Session,
                   start_date: Optional[datetime] = None,
                   end_date: Optional[datetime] = None) -> Dict:
        """Get total spending summary"""
        from database.models import Expense
        
        query = db.query(
            func.sum(Expense.amount).label('total'),
            func.count(Expense.id).label('count'),
            func.avg(Expense.amount).label('avg'),
            func.min(Expense.amount).label('min'),
            func.max(Expense.amount).label('max')
        )
        
        filters = [Expense.amount > 0]
        
        if start_date:
            filters.append(Expense.transaction_date >= start_date)
        if end_date:
            filters.append(Expense.transaction_date <= end_date)
        
        query = query.where(and_(*filters))
        result = query.first()
        
        return {
            'total': float(result[0]) if result[0] else 0,
            'count': result[1] or 0,
            'avg': float(result[2]) if result[2] else 0,
            'min': float(result[3]) if result[3] else 0,
            'max': float(result[4]) if result[4] else 0
        }
    
    @staticmethod
    def top_merchants(db: Session, limit: int = 10) -> List[Dict]:
        """Get top merchants by transaction count"""
        from database.models import Expense
        
        results = (db.query(
            Expense.vendor_name,
            func.count(Expense.id).label('count'),
            func.sum(Expense.amount).label('total')
        )
        .filter(Expense.amount > 0)
        .group_by(Expense.vendor_name)
        .order_by(func.count(Expense.id).desc())
        .limit(limit)
        .all())
        
        return [
            {
                'merchant': r[0],
                'count': r[1],
                'total': float(r[2]) if r[2] else 0
            }
            for r in results
        ]
    
    @staticmethod
    def date_range_summary(db: Session,
                          start_date: datetime,
                          end_date: datetime) -> Dict:
        """Get comprehensive summary for date range"""
        from database.models import Expense
        
        filters = [
            Expense.amount > 0,
            Expense.transaction_date >= start_date,
            Expense.transaction_date <= end_date
        ]
        
        # Total summary
        summary_result = (db.query(
            func.sum(Expense.amount).label('total'),
            func.count(Expense.id).label('count'),
            func.avg(Expense.amount).label('avg')
        )
        .filter(and_(*filters))
        .first())
        
        # By category
        by_category = (db.query(
            Expense.expense_category,
            func.sum(Expense.amount).label('total'),
            func.count(Expense.id).label('count')
        )
        .filter(and_(*filters))
        .group_by(Expense.expense_category)
        .all())
        
        return {
            'date_range': {
                'start': start_date.isoformat(),
                'end': end_date.isoformat()
            },
            'summary': {
                'total': float(summary_result[0]) if summary_result[0] else 0,
                'count': summary_result[1] or 0,
                'avg': float(summary_result[2]) if summary_result[2] else 0
            },
            'by_category': [
                {
                    'category': c[0],
                    'total': float(c[1]) if c[1] else 0,
                    'count': c[2]
                }
                for c in by_category
            ]
        }
    
    @staticmethod
    def spending_trend(db: Session, days: int = 30) -> Dict:
        """Get spending trend (daily growth)"""
        from database.models import Expense
        
        daily_data = AnalyticsEngine.daily_summary(db, days)
        
        if len(daily_data) < 2:
            return {'trend': 'insufficient_data', 'days': days}
        
        # Calculate trend
        first_total = daily_data[-1]['total'] if daily_data else 0
        last_total = daily_data[0]['total'] if daily_data else 0
        
        trend_pct = ((last_total - first_total) / first_total * 100) if first_total > 0 else 0
        
        return {
            'period_days': days,
            'first_total': first_total,
            'last_total': last_total,
            'trend_pct': trend_pct,
            'direction': 'up' if trend_pct > 0 else 'down' if trend_pct < 0 else 'flat',
            'daily_data': daily_data
        }
