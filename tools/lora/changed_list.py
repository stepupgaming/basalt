"""Write dense_changed.txt next to a merged dense.bin: every dense-section tensor whose bytes differ from the pack's
(name offset bytes), for Basalt's BASALT_VARIANT_DIR switch."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import model_file as mfmod
ap = argparse.ArgumentParser(); ap.add_argument('--pack', required=True); ap.add_argument('--dir', required=True)
a = ap.parse_args()
mf = mfmod.ModelFile(a.pack)
stock = mf.read('dense'); mine = open(os.path.join(a.dir, 'dense.bin'), 'rb').read()
assert len(stock) == len(mine), (len(stock), len(mine))
out = []
for line in mf.read('dense.index').decode().splitlines():
    if line.startswith('#') or not line.strip(): continue
    p = line.split(); off, n = int(p[3]), int(p[4])
    if stock[off:off + n] != mine[off:off + n]: out.append(f'{p[0]} {off} {n}')
open(os.path.join(a.dir, 'dense_changed.txt'), 'w').write('# name offset bytes\n' + '\n'.join(out) + '\n')
print(len(out), 'changed tensors;', 'total bytes', sum(int(x.split()[2]) for x in out))
