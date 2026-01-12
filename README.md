# Hecke-Lerch Correspondence VII - Code

## Files

**`paper_vii_sage.py`** - SageMath script that generates the 33,824-field dataset. Run with `sage paper_vii_sage.py`. Takes ~6.5 hours.

**`paper_vii_figures1_5.py`** - Python script that creates the 5 figures from Section 7 of the paper.

**`verify.py`** - Quick verification script that checks dataset integrity and prints summary statistics.

## Dataset

`paper_vii_MASTER_DATASET.csv` - 33,824 quadratic fields verification results.

**DOI:** 10.6084/m9.figshare.31049932

## Run

```bash
# Check the dataset
python verify.py

# Make the figures
python paper_vii_figures1_5.py

# Regenerate everything (slow)
sage paper_vii_sage.py
```

## Requirements

- SageMath 9.0+
- Python 3.8+ with pandas, numpy, matplotlib
