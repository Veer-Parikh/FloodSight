# Documentation

- [Requirements](requirements/brd.md) defines the project and acceptance criteria.
- [Architecture](architecture/overview.md) and [data contracts](architecture/data-contracts.md) describe boundaries and invariants.
- [Decisions](decisions/README.md) records accepted and open choices.
- [Plans](plans/README.md) indexes the individual phase checklists.
- [Audits](audits/README.md) holds dated findings and verification evidence.
- [Development guide](guides/development.md) defines testing, logging and run conventions.
- [First-run runbook](runbooks/first-run.md) explains the host and Docker smoke checks.
- [Roadmap closeout](runbooks/roadmap-closeout.md) reproduces the matched baselines and runs the full offline suite.
- [External-event evaluation](runbooks/external-holdout.md) describes how to score frozen masks on independent labels.
- [Project memory](../memory/README.md) records the current state and change history.

- [Local raster inventory](runbooks/local-raster-inventory.md) covers manifest generation and raster validation.

- [Phase 2 CPU experiments](runbooks/phase2-cpu.md) reproduces training, checkpoint selection and learning curves.

- [Phase 3 frozen CPU holdout](runbooks/phase3-holdout.md) reproduces the reserved-event evaluation.

- [Full Phase 3 study](runbooks/phase3-study.md) reproduces the folds, gallery and local viewer.

- [Fresh-chip model comparison](runbooks/confirmation-cpu.md) reproduces the class-balanced follow-up.

- [CPU optimization experiments](runbooks/optimization-cpu.md) reproduces decision tuning, rare-tile training and review masks.
- [Interview walkthrough](guides/floodsight-interview.md) explains the evaluation and the area sensitivity feature.

- [Phase 4 temporal radar pilot](runbooks/phase4-temporal.md) describes external data provenance and the first repeated-scene baseline.

- [Flood precision recovery](runbooks/precision-recovery.md) reproduces calibration, spatial modeling and the separate confirmation set.
