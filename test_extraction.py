#!/usr/bin/env python3
"""
Test script to process a receipt and demonstrate AI extraction
"""
import logging
from backend.database import get_db
from database.models import Receipt
from ml_pipeline.workflow_pipeline import WorkflowPipeline

logging.basicConfig(level=logging.INFO)

def test_extraction():
    db = next(get_db())
    receipt = db.query(Receipt).filter(Receipt.id == 4).first()  # Process receipt ID 4

    if not receipt:
        print("Receipt not found")
        return

    print(f"Processing receipt: {receipt.original_filename}")
    print(f"File path: {receipt.file_path}")

    pipeline = WorkflowPipeline()
    result = pipeline.process_receipt(receipt.file_path, db)

    print(f"\nSuccess: {result.get('success')}")

    if result.get('expense_data'):
        expense = result['expense_data']
        print("✅ Expense extracted successfully!")
        print(f"Vendor: {expense.get('vendor_name')}")
        print(f"Amount: ${expense.get('amount')}")
        print(f"Date: {expense.get('transaction_date')}")
        print(f"Category: {expense.get('expense_category')}")
        print(f"Items: {expense.get('line_items')}")
    else:
        print("❌ No expense data extracted")
        print(f"Error: {result.get('error')}")

if __name__ == "__main__":
    test_extraction()