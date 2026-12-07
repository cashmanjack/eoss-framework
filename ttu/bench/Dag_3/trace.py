"""trace.py KIND RUNJSON GASDUMP LANE...: per session of a lane: candidate (owner node path, slot), the pending words decoded (node path + cursor, leaf items), flag, count. CPU only, private output."""
import json, struct, sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cmp_share_lib as CS
CS.main(sys.argv)
