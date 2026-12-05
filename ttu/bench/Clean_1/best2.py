"""Follow up to best.py, designed after seeing it: on the three cells where F623's partitioned choice has wrong lists, the unpartitioned GAS sorted setting (p0 s2), beside
p0 s0, with every query's list scored.    /usr/bin/python3 -I best2.py"""
import importlib.util, os
sp = importlib.util.spec_from_file_location('best', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'best.py')); B = importlib.util.module_from_spec(sp); sp.loader.exec_module(B)
B.CHOICE = {('porto1m', 128): 'p0s2', ('arkR_gowalla', 50): 'p0s2', ('arkR_gowalla', 128): 'p0s2'}
B.run()
