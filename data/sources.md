# Data sources

The raw QMOF database archive (`qmof_database.zip`, ~374 MB) is not
redistributed in this repository. Download it directly from Figshare:

- DOI: 10.6084/m9.figshare.13147324 (version 18 used here)
- Direct file: https://ndownloader.figshare.com/files/59573735
- License: CC BY 4.0

Cite both of the following, per the repository's own instructions:

- A. S. Rosen et al., *Matter* 4, 1578-1597 (2021). DOI: 10.1016/j.matt.2021.02.015
- A. S. Rosen et al., *npj Comput. Mater.* 8, 112 (2022). DOI: 10.1038/s41524-022-00796-6

After downloading, extract `qmof_database.zip` into `data/qmof_database/`
before running `scripts/01_extract_and_classify.py`. The derived tables it
produces (`qmof_full_pbe.csv`, `qmof_multifidelity.csv`) and their
feature-augmented versions (built by `scripts/02_build_features.py`) are
already included in this repository, so every later script can be run
without re-downloading the raw archive.
