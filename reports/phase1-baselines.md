# Phase 1 CPU baseline results

Run `phase1-20261203T070806Z-d1497062` used 12 Sen1Floods11 v1.1 chips, three per event, selected by source CSV order before scoring. Training cutoffs were −20.538 dB for VH and −0.15228 for NDWI.

| Fold | Events | Evaluated pixels | Water pixels | Coverage | VH IoU | NDWI IoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Train | Ghana, India | 1,291,225 | 68,007 | 100.00% | 0.248 | 0.527 |
| Validation | Nigeria | 740,844 | 227,896 | 100.00% | 0.607 | 0.953 |
| Test | Bolivia | 585,958 | 192,766 | 99.78% | 0.835 | 0.887 |

IoU measures binary surface water on a small subset. The manual labels used optical information, which can influence the modality comparison. [Dataset paper](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.pdf)

| Event | Land | Permanent water | Floodwater proxy | Ignored |
| --- | ---: | ---: | ---: | ---: |
| Bolivia | 393,512 | 3,994 | 189,562 | 199,364 |
| Ghana | 516,268 | 375 | 5,197 | 264,592 |
| India | 706,884 | 0 | 62,435 | 17,113 |
| Nigeria | 512,945 | 2,916 | 224,980 | 45,591 |

See the [run manifest](phase1-run.json), [CPU runbook](../docs/runbooks/phase1-cpu.md) and [exploration notebook](../notebooks/phase1-chip-exploration.ipynb).
