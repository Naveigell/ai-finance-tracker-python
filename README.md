# AI Finance Tracker

A machine learning-based financial transaction classifier for Indonesian language text. This project uses Support Vector Machine (SVM) with TF-IDF vectorization to automatically categorize financial transactions into income and expense categories.

## Purpose

This project is specifically designed for **mobile application development**. The trained models are exported in both Python pickle format and JSON format, making them easy to integrate into mobile apps (Android/iOS) for on-device financial transaction classification without requiring server-side processing.

## Features

- **Text Classification**: Classify Indonesian financial transaction text into multiple categories
- **Token Parsing**: Smart text preprocessing with date and amount masking
- **Multiple Model Seeds**: Train models with different random seeds for robustness
- **Google Drive Integration**: Automatically upload trained models to Google Drive
- **Dataset Generation**: Combine and clean raw transaction data from multiple sources
- **Model Export**: Save models in both pickle format (Python) and JSON format (mobile-friendly)

## Categories

### Income (Pemasukan)
- Bisnis (Business)
- Bonus (Bonus)
- Gaji (Salary)
- Investasi (Investment)
- Lainnya (Others)
- Penjualan (Sales)

### Expenses (Pengeluaran)
- Belanja (Shopping)
- Hiburan (Entertainment)
- Investasi (Investment)
- Kesehatan (Health)
- Komunikasi (Communication)
- Lainnya (Others)
- Makanan (Food)
- Pendidikan (Education)
- Tagihan (Bills)
- Tempat Tinggal (Housing)
- Transportasi (Transportation)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd AiFinanceTracker
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp .env.example .env
```

Edit `.env` and configure:
- `DATASET_PATH`: Path to dataset directory (default: `dataset`)
- `GOOGLE_DRIVE_API_KEY`: Your Google Drive API key
- `GOOGLE_DROVE_OAUTH_PATH`: Path to OAuth credentials file

## Usage

### Prepare Dataset

Combine raw JSONL files from `dataset/raw/` into a single cleaned dataset:

```bash
python generator.py
```

This will:
- Load all JSONL files from `dataset/raw/`
- Remove duplicate entries
- Save cleaned dataset to `dataset/dataset.jsonl`

### Train Model

Train the SVM classifier:

```bash
python main.py
```

This will:
- Load the dataset from `dataset/dataset.jsonl`
- Train models with multiple seeds
- Generate evaluation reports (accuracy, classification report)
- Save models to `models/svm/`
- Upload models to Google Drive

### Customizing Training

Modify training parameters by editing `utils/args.py` to configure:
- Random seeds for training
- Other hyperparameters

## Project Structure

```
AiFinanceTracker/
├── core/
│   ├── model.py              # Base model class
│   └── parsers/
│       ├── __init__.py
│       ├── date.py
│       ├── text.py
│       └── token.py          # Token parser with date/amount masking
├── credentials/              # OAuth credentials (gitignored)
├── dataset/
│   ├── raw/                  # Raw transaction data files
│   └── dataset.jsonl         # Combined cleaned dataset
├── modules/
│   └── google_drive.py       # Google Drive integration
├── trainer/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── neural_network.py
│   │   └── svm.py            # SVM model implementation
│   └── trainer.py            # Training orchestration
├── utils/
│   ├── args.py               # Argument parsing
│   ├── file.py               # File utilities
│   └── warning.py            # Warning utilities
├── generator.py              # Dataset generation script
├── main.py                   # Main entry point
├── requirements.txt          # Python dependencies
└── .env.example             # Environment variables template
```

## Token Parser

The `TokenParser` class handles Indonesian text preprocessing:

- **Date Masking**: Replaces dates (various formats) with `<DATE>` token
  - Supports: DD/MM/YYYY, DD-MM-YYYY, month names (Indonesian), relative dates (hari ini, kemarin, etc.)
- **Amount Masking**: Replaces monetary values with `<AMOUNT>` token
  - Supports: Rp format, various Indonesian abbreviations (rb, k, jt, m, miliar)
- **Text Normalization**: Removes extra whitespace and normalizes text

## Model Architecture

The SVM model uses:
- **TF-IDF Vectorization**: Converts text to numerical features
  - N-gram range: (1, 2)
  - Max features: 5000
- **Linear SVM**: Linear Support Vector Classification
  - C parameter: 1.0
  - Stratified train-test split (80-20)

## Output Files

After training, the following files are generated:

- `models/svm/LinearSVC_model.pkl`: Pickle model for Python inference
- `models/svm/LinearSVC_model.json`: JSON model with metadata for mobile deployment

The JSON file includes:
- Model parameters (coefficients, intercept, classes)
- TF-IDF vocabulary and IDF values
- Preprocessing configuration
- Training statistics (seed, sample counts)

## Google Drive Setup

1. Create a Google Cloud project
2. Enable Google Drive API
3. Create OAuth 2.0 credentials
4. Download the credentials JSON file
5. Place it in the `credentials/` directory
6. Update `.env` with the path to the credentials file

The first run will open a browser for OAuth authentication. The token is saved to `credentials/token.json` for subsequent runs.

## License

This project is licensed under the Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0).

- **Free to use**: For personal, educational, and non-commercial purposes
- **Attribution required**: You must give appropriate credit to the original author
- **Non-commercial**: You may not use the material for commercial purposes
- **No additional restrictions**: You may not apply legal terms or technological measures that legally restrict others from doing anything the license permits

For more information, visit: https://creativecommons.org/licenses/by-nc/4.0/

## Contact

- **Author**: Yosua Yerikho
- **Email**: yosua.yerikho123@gmail.com
- **Country**: Indonesia
