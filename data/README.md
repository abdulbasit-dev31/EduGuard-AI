# Dataset

Realinho, V., Vieira Martins, M., Machado, J. and Baptista, L. (2021). Predict Students' Dropout and Academic Success [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89

The upstream CSV is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The raw copy in `data/raw/data.csv` is unmodified. The pipeline trims header whitespace,
uses nine nominal codes for one-hot encoding, scales the remaining predictor columns,
and retains the source row order for reproducible indexing.

The notebook accepts the original CSV or its gzip-compressed version and checks the uncompressed UCI CSV against SHA-256 `3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae`. The standalone data step gets the file directly from UCI.
