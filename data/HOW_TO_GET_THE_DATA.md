# How to get the data

The datasets of the PeerJ paper belong to third parties and are not part of this repository. Download the files and extract each one into the folder given here:

| Download | Size | Extract into | Needed for |
|---|---|---|---|
| [ORCA datasets](http://www.uco.es/grupos/ayrna/ucobigfiles/datasets-orreview.zip) | 162 MB | `data/ORCA/` | Experiment 1 |
| [ORCA baseline results](https://ayrna-nc.ext.uco.es/index.php/s/iSqPA7GtStZQJo9) | 0.2 MB | `data/ORCA/DetailedResultsREVIEW/` | Experiment 1c |
| [TOC-UCO datasets](https://www.uco.es/grupos/ayrna/datasets/TOC-UCO.zip) | 8 MB | `data/TOC-UCO/` | Experiments 2 and 3 |
| [TOC-UCO baseline predictions](https://ayrna-nc.ext.uco.es/index.php/s/4gTHXi9FJtZaTWS) | 1.9 GB | `data/TOC-UCO/tocuco_results/` | Experiment 2b |

If the first link only opens a homepage, use the [copy of the same file in the Internet Archive](https://web.archive.org/web/20220308114939id_/http://www.uco.es/grupos/ayrna/ucobigfiles/datasets-orreview.zip).

## Expected folders

```text
data/
├── ORCA/
│   ├── datasets-orreview/
│   │   └── ordinal-regression/     17 folders, one per dataset
│   └── DetailedResultsREVIEW/
│       └── Real/csv/               16 files, one per method
└── TOC-UCO/
    ├── TOC-UCO/
    │   ├── metadata.csv
    │   ├── train_masks.pkl
    │   └── data/                   46 CSV files
    └── tocuco_results/
        └── results_tocuco/         8 folders, one per method
```

## Sources

- ORCA: [repository](https://github.com/ayrna/orca) and [paper](https://doi.org/10.1109/TKDE.2015.2457911)
- TOC-UCO: [repository](https://github.com/ayrna/tocuco) and [paper](https://doi.org/10.1016/j.neucom.2026.133528)
