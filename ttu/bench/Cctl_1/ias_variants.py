"""IAS word variants (Task 1 part A, 2026-12-28; predictions model/predictions_ias_slots.md). Builds the six variants W_40_0..2 and W_50_0..2 of the IAS stage 1 build AND of its stage 0 twin
(the same one NOP replaced by the same MOV32I, so the stage gate's twin rule holds) from /dev/shm/t9i/ias_s0 and ias_s1, and registers their sha256 in notes/cctl_variant_sha.json (key 'edits').
    ias_variants.py build      CPU only; then check_seq.py on each file"""
import hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..')); S3 = os.path.join(ROOT, 'ttu', 'harness', 'setup3')
sys.path.insert(0, ROOT); sys.path.insert(0, S3)
import check_seq as cs
from eoss.binary.patcher import BinaryPatcher
from eoss.binary import elf
D = '/dev/shm/t9i'; PJ = os.path.join(ROOT, 'notes', 'cctl_variant_sha.json')
NAMES = ['W_%s_%d' % (a, k) for a in ('40', '50') for k in range(3)]
def body_of(path):
    meta = json.load(open(path + '.layout.json')); p = BinaryPatcher(path); sec = [s for s in p.sections if s[2] == meta['section']][0]
    ins = list(elf.iter_instructions(p.data, sec)); return ins, [x for _, x in ins]
def build():
    j = json.load(open(PJ)); j.setdefault('edits', {}); b1 = D + '/ias_s1'; b0 = D + '/ias_s0'
    ins1, body1 = body_of(b1); ins0, body0 = body_of(b0); sha1 = hashlib.sha256(open(b1, 'rb').read()).hexdigest()
    for n in NAMES:
        e = cs.variant_edits(n, body1); assert len(e) == 1, n
        for stage, base, ins, twin in ((1, b1, ins1, None), (0, b0, ins0, body1)):
            bd = open(base, 'rb').read(); out = bytearray(bd)
            ee = e if stage == 1 else cs.variant_edits(n, body0, twin); assert ee == e
            for i, nb in ee.items(): out[ins[i][0]:ins[i][0] + 16] = nb
            fn = '%s/ias_%s_s%d' % (D, n, stage)
            with open(fn, 'wb') as f: f.write(out)
            os.chmod(fn, 0o755); shutil.copy(base + '.layout.json', fn + '.layout.json')
            if os.path.exists(fn + '.checked'): os.remove(fn + '.checked')
            sha = hashlib.sha256(bytes(out)).hexdigest(); ent = {'name': n, 'base_file': base, 'base_sha': hashlib.sha256(bd).hexdigest()}
            if stage == 0: ent.update(twin_file=b1, twin_sha=sha1)
            j['edits'][sha] = ent
            print('%-9s stage %d instructions edited %s sha %s' % (n, stage, sorted(ee), sha[:8]))
    json.dump(j, open(PJ, 'w'), indent=1)
if __name__ == '__main__' and sys.argv[1:] == ['build']: build()
def build_ch1():
    """Task 1 part B (Jack 2026-12-30): the short IAS group CH1 = the IAS group without the three stores predicated off on our ray path. Stage 1 file only; its stage 0 twin is the unchanged base ias_s0 (the group slots are NOPs in both)."""
    j = json.load(open(PJ)); j.setdefault('edits', {}); b1 = D + '/ias_s1'; ins1, body1 = body_of(b1); bd = open(b1, 'rb').read(); out = bytearray(bd)
    e = cs.variant_edits('CH1', body1); assert e, 'CH1'
    for i, nb in e.items(): out[ins1[i][0]:ins1[i][0] + 16] = nb
    fn = D + '/ias_CH1_s1'
    with open(fn, 'wb') as f: f.write(out)
    os.chmod(fn, 0o755); shutil.copy(b1 + '.layout.json', fn + '.layout.json')
    if os.path.exists(fn + '.checked'): os.remove(fn + '.checked')
    sha = hashlib.sha256(bytes(out)).hexdigest(); j['edits'][sha] = {'name': 'CH1', 'base_file': b1, 'base_sha': hashlib.sha256(bd).hexdigest()}
    json.dump(j, open(PJ, 'w'), indent=1); print('CH1 instructions edited', sorted(e), 'sha', sha[:8])
if len(sys.argv) > 1 and sys.argv[1] == 'ch1': build_ch1()
