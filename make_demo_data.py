"""Create SYNTHETIC counts for testing the pipeline. Not real biological data."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n_genes, n_samples = 2000, 60
genes = [f"GENE{i:04d}" for i in range(n_genes)]
samples = [f"S{i:02d}" for i in range(n_samples)]
label = np.repeat([0, 1], n_samples // 2)

mean = np.tile(rng.lognormal(4, 1, n_genes)[:, None], (1, n_samples))
mean[:20, label == 1] *= 3  # first 20 genes are planted signals
counts = rng.negative_binomial(5, 5 / (5 + mean))

Path("data").mkdir(exist_ok=True)
pd.DataFrame(counts, index=pd.Index(genes, name="gene"), columns=samples).to_csv("data/counts.csv")
pd.DataFrame({"sample": samples, "label": label}).to_csv("data/labels.csv", index=False)
print("Wrote data/counts.csv and data/labels.csv")
