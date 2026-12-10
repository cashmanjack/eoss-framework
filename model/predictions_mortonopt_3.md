# MortonOpt_1 task 3 predictions: origin plus direction keys (written 2026-12-09 after task 2, before any 6D run)

Same workload, indexed, sort width = the key's width, compared with the 16 bit origin Morton key (mo:16). Keys: octant above or below a 3b bit origin Morton code; 2k bit octahedral direction with a 3b bit origin code (origin major, direction major, interleaved) at 16, 20, 23 and 24 bits.

- R1 (60): no 6D key traces more than 5 percent faster than mo:16 (these rays end after a short distance, so the origin carries most of the coherence).
- R2 (75): at equal bits, direction major traces slower than origin major.
- R3 (55): the best end to end key is a 6D key of at most 16 bits or mo:16, within 3 percent of each other.
- R4 (80): no key is 10 percent faster end to end than mo:16.
