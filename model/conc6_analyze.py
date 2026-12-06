"""Conc_6 analysis (RTX 6000 Ada, light kernel): reuses conc3_analyze with this runner's rows. conc6_analyze.py DIR GROUP.
Rows of Conc_6 keep every launch in 'ms' (launch 0 is the warm up): this wrapper drops it so that launch i of the clock windows lines up, as in Conc_3."""
import copy, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conc3_analyze as A
_rows = A.rows_of
def rows6(d, group):
    out = []
    for r in _rows(d, group):
        r = copy.deepcopy(r); r['ms'] = r['ms'][1:]; out.append(r)
    return out
A.rows_of = rows6
if __name__ == '__main__': A.show(sys.argv[1], sys.argv[2])
