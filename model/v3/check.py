"""The frozen v3 code on the 24 committed counts: writes the in sample predictions."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
from model_v3_rtnn import predict
out = [dict(ds=c['ds'], K=c['K'], **predict(c['rows'], c['K'], c['n_mean'], c['l_mean'], c['q_mean'], c['nl_max'])) for c in json.load(open(H + '/counts_24.json'))]
for o in out:
    for k in ('ms', 'thr_ms', 'chain_ms', 'buf_ms'): o[k] = float('%.5g' % o[k])
json.dump(out, open(H + '/v3_predictions_24.json', 'x'), indent=1)
