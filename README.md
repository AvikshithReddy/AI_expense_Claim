# AI Expense Claim Processing System

[![Status](https://img.shields.io/badge/Status-Production%20Ready-green)](https://github.com/yourusername/ai-expense-claim)
[![Python](https://img.shields.io/badge/Python-3.8+-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

An intelligent, production-ready expense claim processing system that uses AI and computer vision to automatically extract and process receipt data from images. Built with FastAPI, machine learning pipelines, and modern web technologies.

## 🌟 Advanced Features

### 🤖 AI-Powered Document Processing
- **Docling Integration**: Uses IBM's Docling for advanced document understanding
- **Multi-format Support**: Handles PDFs, images, scanned documents seamlessly
- **Structured Data Extraction**: Automatically extracts tables, forms, and structured content
- **Layout Analysis**: Understands document structure and relationships

### 🎯 Smart Processing Pipeline
- **Intelligent Routing**: Automatically selects best processing method for each document
- **Quality Assessment**: Evaluates document quality and chooses appropriate extraction strategy
- **Fallback Systems**: Multiple extraction methods ensure reliability
- **Confidence Scoring**: Provides confidence scores for all extracted data

### 📊 Enhanced Analytics
- **Advanced Categorization**: ML-powered expense categorization
- **Pattern Recognition**: Identifies spending patterns and anomalies
- **Predictive Insights**: Forecasting and budget recommendations
- **Multi-dimensional Analysis**: Analyze by merchant, category, time, and location

### 🗄️ Database & API
- RESTful API with 9 endpoints
- PostgreSQL/SQLite support
- Full CRUD operations
- Analytics endpoints

### 🎨 Modern Frontend
- Streamlit-based interactive UI
- Real-time processing status
- Analytics dashboards
- File upload interface

## 🛠️ Technology Stack

### Backend
- **FastAPI** - Modern, fast web framework
- **Uvicorn** - ASGI server
- **SQLAlchemy** - ORM for database operations
- **Pydantic** - Data validation

### Computer Vision & AI (Advanced)
- **Docling** - AI-powered document processing and understanding
- **OpenCV** - Advanced image processing and computer vision
- **Transformers** - State-of-the-art NLP and vision models
- **PyTorch** - Deep learning framework for custom models
- **EasyOCR** - Multi-language OCR (fallback)
- **PaddleOCR** - Advanced OCR engine (fallback)

### AI & Machine Learning
- **OpenAI GPT-4o** - Latest multimodal LLM for text and vision understanding
- **LangChain** - Framework for LLM applications
- **Scikit-learn** - Traditional ML algorithms
- **RapidFuzz** - Advanced fuzzy string matching

### Data Processing
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **RapidFuzz** - Fuzzy string matching

### Frontend
- **Streamlit** - Interactive web UI
- **Plotly** - Data visualizations

### Development Tools
- **Jupyter** - Interactive notebooks
- **Black** - Code formatting
- **Flake8** - Linting
- **Pytest** - Testing

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager
- Virtual environment (recommended)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ai-expense-claim.git
   cd ai-expense-claim
   ```

2. **Create virtual environment**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize database**
   ```bash
   python init_sqlite_db.py  # For SQLite (development)
   # OR
   python init_db.py         # For PostgreSQL (production)
   ```

5. **Start the server**
   ```bash
   uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```

The application will be available at `http://127.0.0.1:8000`

### Alternative Quick Start
Run the automated setup script:
```bash
chmod +x quickstart.sh
./quickstart.sh
```

## 📖 Usage

### Web Interface
1. Open `http://127.0.0.1:8000` in your browser
2. Navigate to the Streamlit frontend
3. Upload receipt images
4. View processed expenses and analytics

### API Usage

#### Upload a Receipt
```bash
curl -X POST "http://127.0.0.1:8000/api/expenses/upload" \
     -F "file=@receipt.jpg"
```

#### Get All Expenses
```bash
curl http://127.0.0.1:8000/api/expenses | jq
```

#### View Analytics
```bash
curl http://127.0.0.1:8000/api/analytics/summary | jq
```

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/expenses/upload` | Upload and process receipt |
| GET | `/api/expenses` | List all expenses |
| GET | `/api/expenses/{id}` | Get specific expense |
| PUT | `/api/expenses/{id}` | Update expense |
| DELETE | `/api/expenses/{id}` | Delete expense |
| GET | `/api/analytics/summary` | Overall analytics |
| GET | `/api/analytics/monthly/{year}/{month}` | Monthly analytics |
| GET | `/api/analytics/vendor/{name}` | Vendor analytics |
| GET | `/api/analytics/categories` | Category breakdown |

## 📁 Project Structure

```
ai-expense-claim/
├── backend/                 # FastAPI backend
│   ├── main.py             # Main application
│   ├── routes.py           # API endpoints
│   ├── services.py         # Business logic
│   └── database.py         # Database config
├── ml_pipeline/            # ML processing pipeline
│   ├── preprocessing.py    # Image preprocessing
│   ├── ocr.py             # OCR extraction
│   ├── extraction.py      # Data extraction
│   ├── validation.py      # Data validation
│   └── workflow_pipeline.py# Pipeline orchestration (primary)
├── frontend/               # Streamlit UI
│   └── app.py             # Main UI application
├── database/               # Database models
│   ├── models.py          # SQLAlchemy models
│   └── schemas.py         # Pydantic schemas
├── config/                 # Configuration
│   └── settings.py        # App settings
├── notebooks/              # Jupyter notebooks
├── uploads/                # Uploaded files
├── requirements.txt        # Python dependencies
├── quickstart.sh          # Quick start script
└── README.md              # This file
```

## 🧪 Testing

Run the test suite:
```bash
python test_api.py
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built with modern AI and computer vision technologies
- Inspired by the need for automated expense processing
- Thanks to the open-source community for amazing tools

## 📞 Support

For questions or issues, please open an issue on GitHub or contact the maintainers.

---

**Status**: ✅ Production Ready | **Created**: December 2025 | **Version**: 1.0.0</content>
<parameter name="filePath">/Users/avikshithreddy/Downloads/AI_expense_Claim/README.md
