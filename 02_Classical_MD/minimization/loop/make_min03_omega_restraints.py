from pathlib import Path

PDB = Path("minimization/loop/min02_final.pdb")
OUT = Path("minimization/loop/min03_omega_trans.RST")

pairs = [
    (105, 106),
    (106, 107),
    (107, 108),
    (108, 109),
    (109, 110),
    (110, 111),
    (111, 112),
    (112, 113),
]

atoms = {}

for line in PDB.read_text().splitlines():
    if not line.startswith(("ATOM  ", "HETATM")):
        continue

    serial = int(line[6:11])
    name = line[12:16].strip()
    resid = int(line[22:26])
    resname = line[17:20].strip()

    atoms[(resid, name)] = (serial, resname)


def get(resid, name):
    try:
        return atoms[(resid, name)]
    except KeyError:
        raise RuntimeError(f"Missing atom {resid}:{name}")


lines = []

print("=" * 72)
print("TRANS-OMEGA RESTRAINTS")
print("=" * 72)

for i, j in pairs:

    a1, rn1 = get(i, "CA")
    a2, _   = get(i, "C")
    a3, rn2 = get(j, "N")
    a4, _   = get(j, "CA")

    print(
        f"{rn1}{i}-{rn2}{j}: "
        f"CA-C-N-CA atoms {a1},{a2},{a3},{a4}"
    )

    lines.append(
        f"""# omega {rn1}{i}-{rn2}{j}
&rst
  iat={a1},{a2},{a3},{a4},
  r1=150.0,
  r2=170.0,
  r3=190.0,
  r4=210.0,
  rk2=50.0,
  rk3=50.0,
/
"""
    )

lines.append("&rst iat=0, /\n")

OUT.write_text("\n".join(lines))

print()
print("Written:", OUT)
print("Number of omega restraints:", len(pairs))
