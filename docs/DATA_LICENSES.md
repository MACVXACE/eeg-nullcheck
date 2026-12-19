# Data licences

NullCheck redistributes **no** raw or derivative data. Reports contain only summary statistics.

| ID | Dataset | Version / access | Licence | Notes |
|---|---|---|---|---|
| D-A | Miltiadous et al. 2023, OpenNeuro ds004504 | snapshot `1.0.9`, `doi:10.18112/openneuro.ds004504.v1.0.9`, openneuro-py | CC0 | Raw only; `derivatives/` excluded from download |
| D-B | BNCI2014_001 (BCI Competition IV 2a) | moabb 1.7.2 | CC-BY-ND-4.0 (per MOABB metadata) | No derivatives redistributed |
| D-C | Lee et al. 2019 (OpenBMI), Lee2019_MI | moabb 1.7.2: the GigaDB `.mat` files are downloaded from Wasabi S3 via `Lee2019_URL` (`s3.ap-northeast-1.wasabisys.com/gigadb-datasets/.../100542/`). `nemar_id = "nm000338"` is metadata only; s01 fetched directly from GigaDB Wasabi S3; s02–s10 sourced via local nm000338 mirror and verified SHA-256 byte-identical to GigaDB DOI 10.5524/100542 (RUNLOG 2026-12-19) | CC0-1.0 per DataCite record for DOI 10.5524/100542 | MOABB/NEMAR metadata lists GPL-3.0; the DataCite record is treated as authoritative for the data |

Recorded Day 1 (Dec 17 2026) from `docs/day1_*.txt`. D-C access corrected Dec 17 2026 (NC-34, Gate-1 review G1-05).
