# DRY RUN: density rule calls for porto1m_v212, 20261205T134011, before any measurement

**DRY RUN: tests the tool, not the rule. Not a blind result.**

Data porto1m.csv (1000000 points, sha256 prefix c164ee6d3425). Rule: RT beats hubs if p99 / median of the Kth neighbour distance is below T = 3. "RT" is the faster of RTNN and TrueKNN, device scope as F247; "hubs" is CLOVER hubs.

T = 3 was chosen on 2026-12-03, before any blind dataset, from the six sets of F517 at K 50 (uniform 1M, dragon, Manuscript 1.1 to 1.5, where RT wins; Porto 1M, Gowalla, Glove 3D 5 to 58). The six were looked at after their results were known: T is not fitted blind and is not evidence on those sets.

| K | median | p99 | ratio | call |
|---|---|---|---|---|
| 50 | 0.000101829 | 0.00565193 | 55.5041 | hubs beats RT |
