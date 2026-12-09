"""
Meet hoeveel foto's in berg/worpen juist gelezen worden, per steentype.

  python test_alles.py                 huidige lezer (standaard voorbewerking)
  python test_alles.py geen            zonder extra voorbewerking
  python test_alles.py median gamma    met andere voorbewerking (zie cijfer_lezer.PRE)
"""
import glob
import os
import sys
import time

import cv2 as cv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # de map berglezer
sys.path.insert(0, ROOT)
import cijfer_lezer as Z  # noqa: E402

# juiste antwoorden van de fotoreeksen van 25-11-2026, in volgorde van opname
def _each(values, n=3):
    return [v for v in values for _ in range(n)]

SETS = [  # naam, steen, van, tot (tijd hhmmss), juiste waarden
    ('d6 oud', 'd6', 0, 150400, list('11223344444555666')),
    ('d6', 'd6', 151100, 151400, _each('123456')),
    ('d8', 'd8', 151400, 152100, _each('12345678')),
    ('d8 nieuw', 'd8', 152100, 152700, list('777666')),
    ('d10', 'd10', 152700, 153700, list('000111222333344445556666777888999')),
    ('d10 nieuw', 'd10', 153700, 154800, list('9998')),
    ('d%', 'd%', 154800, 155400, [v for v, n in zip(['10', '20', '30', '40', '50', '60', '70', '80', '90', '00'],
                                                    (3, 3, 3, 4, 3, 3, 4, 3, 3, 3)) for _ in range(n)]),
    ('d% nieuw', 'd%', 155400, 160700, [v for v, n in zip(['00', '10', '20', '30', '40', '50', '60', '70', '80', '90'],
                                                          (3, 3, 4, 3, 3, 3, 3, 3, 3, 3)) for _ in range(n)]),
]


def run(pre=None):
    if pre is not None:
        Z.PRE = set(pre) - {'geen'}
    files = sorted(glob.glob(os.path.join(ROOT, 'berg', 'worpen', 'worp_20261125_*.png')))
    stamp = lambda f: int(os.path.basename(f)[14:20])
    total, good, wrong = 0, 0, []
    readers = {}
    t0 = time.time()
    for name, die, a, b, truth in SETS:
        fs = [f for f in files if a <= stamp(f) < b]
        assert len(fs) == len(truth), (name, len(fs), len(truth))
        r = readers.setdefault(die, Z.NumberReader(os.path.join(ROOT, 'berg', 'cijfers'), die=die))
        ok = 0
        for f, t in zip(fs, truth):
            reads = r.read(cv.imread(f))
            got = ','.join(str(x['value']) for x in reads) or '-'
            if got == t:
                ok += 1
            else:
                wrong.append(f'{os.path.basename(f)} {name}: {t} -> {got}')
        print(f'  {name:10s} {ok:2d}/{len(fs)}')
        total, good = total + len(fs), good + ok
    print(f'  {"TOTAAL":10s} {good}/{total}   ({time.time() - t0:.0f} s)')
    for w in wrong:
        print('    fout:', w)
    return good


if __name__ == '__main__':
    run(sys.argv[1:] or None)
    print('voorbewerking:', ' + '.join(sorted(Z.PRE)) or 'geen')
