"""Generate SM75 (Turing, RTX 2060) TTU encodings with the EoSS encoder.

EoSS has no SM75 ISA spec; the SM89 spec stands in (the live SM75 OptiX TTU groups decode
with 0 failed checks under it, F902). One sequence is written to ttu_sm75.json:

- canonical_traversal: the same placeholder sequence (R0, P0) as ttu_sm89.json, rebuilt by
  the encoder, with its bytes (our encoder's output, as in the SM89 file).
- The OptiX SM75 instance (IAS) traversal group is NVIDIA code and is NOT written here (Jack, 2026-12-15).
  When the private dump is present, the script only checks its shape (17 instructions, one TTUOPEN,
  TTUMACROFUSE count equal to the number of TTU instructions after it, TTULD.CLOSE bit on the last
  instruction only) and writes pass or fail and the count. Real material stays private, as for SM89.

Run from the repo root:  python ttu/encodings/gen_ttu_sm75.py [DUMP]
DUMP defaults to notes/sm75/setup4/ias_20261214T210758_m10000.bin (group at file offset 0xa750).
Nothing here touches the GPU.
"""
import json, os, struct, sys
from pathlib import Path

try:
    from eoss.enc.generator import Encoder
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from eoss.enc.generator import Encoder

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DUMP = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "notes/sm75/setup4/ias_20261214T210758_m10000.bin"
GROUP_AT = 0xa750
enc = Encoder(sm="89")
OP_OPEN, OP_FUSE = 0x3d0, 0x9d4   # TTUOPEN, TTUMACROFUSE (low 12 bits, as ttu/harness/setup3/ias_group_check.py)


def build(cls, fields, opex):
    ins = enc.build(cls, fields, opex=opex)
    assert ins.valid, (cls, fields, ins.failed_conditions)
    return ins


# canonical placeholder sequence, as gen_ttu_sm89.py (fuse 8, R0/P0), for opcode lookups by tools
canon = [("TTUOPEN", "ttuopen_", {}, 22), ("TTUMACROFUSE(8)", "ttumacrofuse_", {"Sb": 8}, 4)]
canon += [(f"TTUST [0x{o:03x}]", "ttust_", {"ImmU16": o, "Rb": "R0", "Rc": "R0"}, 17) for o in (0, 0x40, 0x50, 0x80)]
canon += [("TTUGO", "ttugo_", {}, 17)]
canon += [("TTULD", "ttuld__no_close", {"Pu": "P0", "Rd": "R0", "Rd2": "R0", "ImmU16": 0}, 17)] * 2
canon += [("TTULD.CLOSE", "ttuld__close", {"Pu": "P0", "Rd": "R0", "Rd2": "R0", "ImmU16": 0}, 17)]
canon_out = []
for name, cls, f, opex in canon:
    lo, hi = struct.unpack("<QQ", build(cls, f, opex).bytes)
    canon_out.append({"name": name, "class": cls, "fields": f, "opex": opex, "lo": f"0x{lo:016x}", "hi": f"0x{hi:016x}"})


check = {"dump_present": DUMP.exists()}
if DUMP.exists():
    d = DUMP.read_bytes()
    live = [int.from_bytes(d[GROUP_AT + 16 * k:GROUP_AT + 16 * k + 16], "little") for k in range(17)]
    low12 = lambda w: w & 0xfff
    ops = [low12(w) for w in live]
    shape = (ops[0] == OP_OPEN and ops[1] == OP_FUSE and ((live[1] >> 40) & 0x1f) == len(live) - 2
             and [(w >> 74) & 1 for w in live[2:]].count(1) == 1 and (live[-1] >> 74) & 1
             and not any((w >> 72) & 1 for w in live[1:]) and (live[0] >> 72) & 1 == 1)
    check.update(instructions=len(live), shape_ok=bool(shape))
    if not shape:
        sys.exit("SHAPE CHECK FAILED for the private SM75 IAS group")

out = {
    "schema": "eoss.encodings/v1",
    "sm": "75",
    "generated_by": "ttu/encodings/gen_ttu_sm75.py",
    "comment": ("SM75 encodings built with the EoSS SM89 spec (no SM75 spec exists; the live SM75 groups decode with 0 failed checks "
                "under it). Opcodes, field positions and control bits match SM89. The OptiX IAS group is NVIDIA code and is not stored here; only a shape check result (ias_group_check) is."),
    "close_bit": {"spec": 74, "field": "ntz (class ttuld__close; the SM89 decoder labels every TTULD ttuld__close)",
                  "status": "bit 74 on the last TTULD only, read from the live SM75 OptiX code (2026-12-14)"},
    "sequences": {
        "canonical_traversal": {"description": "TTUOPEN -> TTUMACROFUSE(8) -> TTUST x4 -> TTUGO -> TTULD x2 -> TTULD.CLOSE. R0/P0 placeholders.",
                                "instructions": canon_out}
    },
    "ias_group_check": check,
}
(HERE / "ttu_sm75.json").write_text(json.dumps(out, indent=2) + "\n")
print(f"wrote {HERE / 'ttu_sm75.json'}; ias group check: {check}")
