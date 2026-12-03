# FloodSight business requirements

**Status** Draft derived from Project 3, weeks 6–8, in the parent workspace document *AI/ML Project Roadmap Week-by-Week Checklist.docx*, dated November 25, 2026.

## Problem and users

Researchers and portfolio reviewers need to see how accurately satellite models map inundation and how that performance changes on unfamiliar flood events. The project also demonstrates CNN fundamentals from scratch and gives reviewers a small, inspectable demo.

## Requirements and acceptance evidence

| ID | Requirement | Evidence |
| --- | --- | --- |
| F1 | Version a Sen1Floods11 subset and produce aligned floodwater, permanent-water and land targets with an ignore mask. | Phase 1 label audit, manifest, class counts and raster alignment tests |
| F2 | Implement and verify NumPy CNN exercises, and compare radar VH and optical water-index threshold baselines. | Phase 1 PyTorch parity tests and baseline IoU report |
| F3 | Train PyTorch U-Nets for radar, optical and fused inputs. Compare loss functions and a pretrained encoder. | Phase 2 run manifests, checkpoints and per-class IoU, Dice, precision and recall |
| F4 | Measure performance on unseen events, compare with random-chip results and explain failures. | Phase 3 per-event metrics, IoU gap, ablations, failure gallery and write-up |
| F5 | Show a chip, prediction and flooded area in a hosted research demo. | Phase 3 area checks, gallery and Hugging Face Spaces link |
| N1 | Make work reproducible and portable across assistants. | Versioned split and runs, Docker workflow, offline tests, structured logs and dated handoff |
| N2 | Keep the initial dataset and experiment budget small enough for local CPU execution. | Phase 1 inventory and Phase 2 CPU run manifest |

## Scope

Research and demonstration cover curated event chips. Live imagery ingestion, flood forecasting and emergency alerting are outside scope. Accuracy targets will be set from baseline evidence. Completion requires showing and explaining the measured seen/unseen flood IoU gap and radar's advantage under cloud cover.

## Sources

- [Sen1Floods11 dataset documentation](https://github.com/cloudtostreet/Sen1Floods11/blob/master/docs/README.md)
- [Sen1Floods11 paper](https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html)
