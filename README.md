# Smart Product Pricing Challenge

Predict product prices from catalog text (and optionally images). This repo contains a few alternative pipelines so you can pick the one that fits your environment and time budget.

## What is inside

- Full pipeline (text + image embeddings): `smart_product_pricing_solution.py`
- Optimized text-only pipeline with richer features: `smart_product_pricing_optimized.py`
- Optimized text-only pipeline without XGBoost: `smart_product_pricing_optimized_no_xgb.py`
- NLTK-free, dependency-light version: `smart_product_pricing_fixed.py`
- Quick baseline to verify CSV output: `quick_test.py`
- Debug helper for data path issues: `debug_and_create_csv.py`
- Notebooks: `smart_product_pricing_notebook.ipynb`, `smart_product_pricing_solution.ipynb`

## Quick start

1) Install dependencies

```bash
pip install -r requirements.txt
```

2) Run a pipeline

```bash
python smart_product_pricing_solution.py
```

This produces `test_out.csv` in the project root.

## Important note about paths

Several scripts currently use absolute paths like `/Users/yuvraj/Desktop/AmazonML/...`. If your repo lives elsewhere, update those paths or change them to relative paths like `student_resource/dataset/train.csv`.

## Project structure

```
AmazonML/
├── student_resource/
│   ├── dataset/
│   │   ├── train.csv
│   │   ├── test.csv
│   │   ├── sample_test.csv
│   │   └── sample_test_out.csv
│   ├── src/
│   │   ├── utils.py
│   │   └── example.ipynb
│   └── README.md
├── smart_product_pricing_solution.py
├── smart_product_pricing_notebook.ipynb
├── smart_product_pricing_optimized.py
├── smart_product_pricing_optimized_no_xgb.py
├── smart_product_pricing_fixed.py
├── quick_test.py
├── debug_and_create_csv.py
├── methodology_summary.md
├── requirements.txt
└── test_out.csv
```

## How the main pipeline works

1) Clean catalog text and build text features
2) Generate text embeddings
3) (Optional) Download images and build image embeddings
4) Train a regressor and validate with SMAPE
5) Predict prices for the test set and write `test_out.csv`

## Results

See `methodology_summary.md` for a concise report of metrics and modeling choices. The optimized scripts aim to improve SMAPE via stronger text features and model tuning.

## Tips

- Start with `quick_test.py` to confirm data paths and output format.
- Use `smart_product_pricing_fixed.py` if you want to avoid NLTK downloads.
- Switch to `smart_product_pricing_optimized_no_xgb.py` if you cannot use XGBoost.

## License and competition compliance

The pipelines use open source libraries and pre-trained models that are compatible with typical competition rules. No external price lookups are used.
