# Results: setup3 --poke host option and its CPU only tests (2026-12-06, triton; no GPU run, no OptiX launch, no TTU instruction)
Predictions: predictions_poke_host.md (committed first, 16567d7). Code: ttu/harness/setup3/poke.h (checks, tree/dag/cycle classifier), setup3.cu `--poke FILE` (after the OptiX reference launch and before the TTU launch: read the GAS back, check, write the words, read back, compare), ttu/bench/Dag_1/poke_selftest.cpp (CPU test program using poke.h on a dumped GAS). Test input: the dumped C3 GAS notes/prof1/gas_full_C3_20261204T135321 (6,197 nodes, an earlier CPU dump), poke files from edit.py emit.
## What the option does
- Accepts at most 8 pokes, 4 byte aligned, inside the node region [root, root + 128 x nodes); only a node's word +0x1c (its first internal child must lie in the node region) or +0x10 (only to a value another node already has).
- Classifies the internal child graph before (must be a tree with the header's node count) and after: tree, dag (a node reached twice), cycle. A cycle is REFUSED with no override in this build: lifting it is a later code change after Jack's go (ECN has to reply first). Plain triangle GAS only; combined with --aabb, --ias, --scene2, --decoy or --gas-patch it refuses.
- setup3 compiles (nvcc host build, not launched).
## Tests on the C3 dump (CPU)
| edit | result of poke.h | nodes reached | reached twice |
|---|---|---|---|
| share | accepted, dag | 6,196 of 6,197 | 1 |
| share_leaf | accepted, still a tree | 6,197 | 0 |
| cycle_parent | REFUSED (cycle) | | |
| cycle_root | REFUSED (cycle) | | |
| cycle_self | REFUSED (cycle) | | |
Applying the accepted pokes: the C++ edited image has the same sha256 as edit.py's own apply for share and share_leaf (Python independent of C++). Hand made bad files, all refused with the right reason, the valid one accepted: misaligned offset, offset below the node region, a word that is not +0x10 or +0x1c, a first child outside the node region, a +0x10 value no node has, nine pokes, a line that is not a number, the same offset twice, an empty file.
## Found on the way
The +0x10 word is not a unique leaf base on this GAS: in the unedited dump 284 values of +0x10 are used by two or more nodes already (285 after share_leaf), so "share_leaf" as edit.py picks it changes one node's word to a value other nodes already carry, and the word is probably only the low part of a 64 bit field or a relative pointer: what it addresses is not confirmed. The share_leaf run would need its meaning checked first (CPU, from the dump's leaf records) before any launch.
Also the share edit on this tree moves a node's first child by one node (546 to 547): P1 and P2 are neighbours whose children are adjacent; a DAG here means the two parents' child blocks overlap by all but one node, not two parents with one block. A larger sharing needs another pair or a different edit; edit.py's choice is kept as is.
## Scoring
P1 held (compiles). P2 held. P3: classification held (tree before, share dag, share_leaf tree, the three cycles refused); the "leaf base used by two nodes" part missed: the unedited dump already has 284. P4 held (all 9 bad cases refused, valid accepted; the message printed the word number in decimal at first, fixed to hex). P5: the C3 dump numbers are printed above in the edit.py output (no duplicates on the three sample rays after share: 217, 228, 232 leaf slots before and after).
Status: nothing runs on a GPU for DAGs or cycles until Jack says ECN has replied.
