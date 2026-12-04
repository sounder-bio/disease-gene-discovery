# AI-Based Disease Gene Discovery Using RNA-Seq Data

Ranks candidate disease-associated genes from RNA-seq raw counts using differential expression and machine learning.

## Run the demo

```bash
pip install -r requirements.txt
python make_demo_data.py
python pipeline.py --counts data/counts.csv --labels data/labels.csv
```

The demo data is synthetic. Its results only show that the code works.

## Use your own data

- `counts.csv`: first column `gene`, one column per sample, raw counts
- `labels.csv`: columns `sample,label` (1 = disease, 0 = control)

## Method

1. log2(CPM + 1) normalisation
2. Stratified cross-validation, with gene filtering and selection inside each training fold
3. Logistic regression and random forest, scored by ROC AUC
4. Welch t-test with Benjamini-Hochberg correction
5. Genes ranked by selection frequency across folds, then adjusted p-value

## Outputs

- `results/model_scores.csv`
- `results/candidate_genes.csv`

## Limitations

- Candidates show association, not causation.
- No batch-effect or covariate correction. For publication-grade differential expression, use DESeq2 or PyDESeq2.
- Validate findings on an independent cohort.
