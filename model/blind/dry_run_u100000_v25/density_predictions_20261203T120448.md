# DRY RUN: density rule calls for u100000_v25, 20261203T120448, before any measurement

**DRY RUN: tests the tool, not the rule. Not a blind result.**

Data u100000.csv (100000 points, sha256 prefix 847eacd4769b). Rule: RT beats hubs if p99 / median of the Kth neighbour distance is below T = 3. "RT" is the faster of RTNN and TrueKNN, device scope as F247; "hubs" is CLOVER hubs.

T = 3 was chosen on 2026-12-03, before any blind dataset, from the six sets of F517 at K 50 (uniform 1M, dragon, Manuscript 1.1 to 1.5, where RT wins; Porto 1M, Gowalla, Glove 3D 5 to 58). The six were looked at after their results were known: T is not fitted blind and is not evidence on those sets.

| K | median | p99 | ratio | call |
|---|---|---|---|---|
| 5 | 0.0226076 | 0.031585 | 1.3971 | RT beats hubs |
| 50 | 0.0496713 | 0.0643733 | 1.29599 | RT beats hubs |
| 128 | 0.068092 | 0.0895495 | 1.31512 | RT beats hubs |
