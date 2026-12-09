"""
Dice reader voor de bergset: leest het witte cijfer op de steen, hoe hij ook gedraaid ligt.

  python berg_lezer.py live --camera 1 --steen d8      met de camera (d4 d6 d8 d10 d12 d20 d%, d100 = d% + d10, of alle)
  python berg_lezer.py lees foto.png --steen d8        een of meer foto's

Toetsen (klik eerst in het beeldvenster):
  c  andere camera           d  volgend steentype
  f  foto bewaren            r  opnieuw meten
  0 t.e.m. 9                 verbeteren: dit IS dat cijfer (leg 1 steen in beeld); wordt onthouden
  z  laatste verbetering wissen
  q  stoppen
"""
import argparse
import glob
import os
import sys
import time
from collections import Counter

import cv2 as cv
import numpy as np

import cijfer_lezer as Z
import dnd_dice_alles as D

ROOT = os.path.dirname(os.path.abspath(__file__))
WAIT = 1.0               # s stilliggen voor een meting
MAX_CAMERAS = 6
KINDS = D.DIE_TYPES + ['d100']    # d100 = d% en d10 samen
WIN = 'Berglezer'


def draw(out, reads, die):
    for r in reads:
        x, y, w, h = r['box']
        color = (0, 200, 0) if r['value'] else (0, 140, 255)
        cv.rectangle(out, (x, y), (x + w, y + h), color, 3)
        D._text(out, r['value'] or '?', (x + w + 8, y + h), 1.8, color, 3)
        D._text(out, f"{die or ''}  {100 * r['score']:.0f}%", (x + w + 8, y + h + 26), 0.6, color, 1)


def steen(a):
    return 'd6' if a.alleen_d6 else None if a.steen == 'alle' else a.steen


def result_text(reads, die):
    """Totaal volgens de DnD-regels: losse d10 met 0 = 10, d% + d10 = d100 (00 + 0 = 100)."""
    def kind(v):
        if die == 'd100':
            return 'd%' if len(v) == 2 else 'd10'
        return die or ''
    return D.compute_total([(None if r['value'] is None else kind(r['value']), r['value']) for r in reads])


class App:
    def __init__(self, a):
        self.a, self.camera, self.absent = a, a.camera, set()
        cv.utils.logging.setLogLevel(cv.utils.logging.LOG_LEVEL_SILENT)
        self.reader = Z.NumberReader(os.path.join(a.map, 'cijfers'), die=steen(a))
        self.msg, self.last = 'Leg een steen neer', None
        self.reset()

    def reset(self):
        self.ref, self.t0, self.samples, self.result = None, 0, [], None

    def open(self):
        for backend in (cv.CAP_DSHOW, cv.CAP_MSMF):       # enkel de Windows-backends
            cap = cv.VideoCapture(self.camera, backend)
            if cap.isOpened():
                cap.set(cv.CAP_PROP_FRAME_WIDTH, self.a.width)
                cap.set(cv.CAP_PROP_FRAME_HEIGHT, self.a.height)
                if any(cap.read()[0] for _ in range(5)):
                    return cap, True
            cap.release()
        return cap, False

    def next_camera(self, cap):
        cap.release()
        for _ in range(MAX_CAMERAS):
            self.camera = (self.camera + 1) % MAX_CAMERAS
            if self.camera in self.absent:
                continue
            cap, ok = self.open()
            if ok:
                self.msg = f'Camera {self.camera}'
                self.reset()
                return cap
            self.absent.add(self.camera)
        raise SystemExit('Geen camera gevonden. Staat de camera aan en is hij aangesloten?')

    def process(self, frame, now):
        """Leest het beeld; na WAIT s stilliggen telt de meerderheid van de metingen."""
        reads = self.reader.read(frame)
        centers = [r['center'] for r in reads]
        idx = D.match_to_ref(centers, self.ref)
        if not reads or idx is None:
            self.reset()
            self.ref, self.t0 = (centers, now) if reads else (None, 0)
            idx = list(range(len(reads)))
        ordered = [reads[i] for i in idx]
        if ordered and self.result is None:
            self.samples.append([r['value'] for r in ordered])
            if now - self.t0 >= WAIT and len(self.samples) >= 3:
                self.result = []
                for k in range(len(ordered)):
                    v, n = Counter(s[k] for s in self.samples).most_common(1)[0]
                    self.result.append(v if n > len(self.samples) / 2 else None)
                total, bad, detail = result_text([{'value': v} for v in self.result], self.reader.die)
                print(f'Worp: {detail or "-"}  totaal = {total}' + (f'  ({bad} onleesbaar)' if bad else ''), flush=True)
        for r, v in zip(ordered, self.result or [r['value'] for r in ordered]):
            r['value'] = v
        return ordered

    def correct(self, value, reads):
        if len(reads) != 1:
            self.msg = f'Leg precies 1 steen in beeld (nu {len(reads)})'
            return
        if value not in Z.allowed(self.reader.die):
            self.msg = f'Een {value} staat niet op een {self.reader.die}'
            return
        # bij deze set heeft de 6 op de d6 geen streepje, op de andere stenen wel
        name = value + ('streep' if value in '69' and self.reader.die != 'd6' else '')
        self.last = self.reader.add(name, reads[0]['mask'])
        self.msg = f'Onthouden: dit is een {value}'
        self.reset()

    def undo(self):
        if not self.last or not os.path.exists(self.last):
            self.msg = 'Niets om te wissen'
            return
        os.remove(self.last)
        self.reader.own.pop()
        self.reader._cache, self.last, self.msg = {}, None, 'Laatste verbetering gewist'
        self.reset()

    def run(self):
        cap, ok = self.open()
        if not ok:
            cap = self.next_camera(cap)
        cv.namedWindow(WIN, cv.WINDOW_NORMAL)
        fails = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                fails += 1
                if fails > 30:
                    raise SystemExit('Geen beeld van de camera. Staat de camera aan en is hij aangesloten?')
                cv.waitKey(30)
                continue
            fails = 0
            reads = self.process(frame, time.time())
            out = frame.copy()
            draw(out, reads, self.reader.die)
            if reads:
                r = max(reads, key=lambda r: r['size'])
                cv.imshow('Cijfer', cv.resize(D.normalize_symbol(r['mask']), (240, 240)))
            if self.result:
                total, bad, detail = result_text([{'value': v} for v in self.result], self.reader.die)
                D._result(out, total, bad, detail)
            D._text(out, f"{self.reader.die or 'alle getallen'} | camera {self.camera} | {self.msg}",
                    (10, 32), 0.7, (255, 255, 255))
            cv.imshow(WIN, out)
            key = cv.waitKey(15) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                cap = self.next_camera(cap)
            elif key == ord('d'):
                kinds = KINDS + [None]
                self.reader.die = kinds[(kinds.index(self.reader.die) + 1) % len(kinds)]
                self.reset()
            elif key == ord('r'):
                self.reset()
            elif key == ord('z'):
                self.undo()
            elif key in map(ord, '0123456789'):
                self.correct(chr(key), reads)
            elif key == ord('f'):
                folder = os.path.join(self.a.map, 'worpen')
                os.makedirs(folder, exist_ok=True)
                cv.imwrite(os.path.join(folder, f'worp_{time.strftime("%Y%m%d_%H%M%S")}.png'), frame)
                self.msg = 'Foto bewaard in worpen'
        cap.release()
        cv.destroyAllWindows()


def main_lees(a):
    reader = Z.NumberReader(os.path.join(a.map, 'cijfers'), die=steen(a))
    for path in a.foto:
        frame = cv.imread(path)
        if frame is None:
            print(f'{path}: niet gevonden')
            continue
        reads = reader.read(frame)
        total, bad, detail = result_text(reads, reader.die)
        print(f'{os.path.basename(path)}: {detail or "-"}  totaal = {total}' + (f'  ({bad} onleesbaar)' if bad else ''))
        if a.out:
            draw(frame, reads, reader.die)
            cv.imwrite(a.out, frame)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('live', 'lees'):
        p = sub.add_parser(name)
        p.add_argument('--map', default=os.path.join(ROOT, 'berg'), help='map met cijfers en foto\'s')
        p.add_argument('--steen', default='alle', choices=KINDS + ['alle'], help='welke steen er ligt')
        p.add_argument('--alleen-d6', action='store_true', help='zelfde als --steen d6')
        if name == 'live':
            p.add_argument('--camera', type=int, default=1)
            p.add_argument('--width', type=int, default=1280)
            p.add_argument('--height', type=int, default=720)
        else:
            p.add_argument('foto', nargs='+')
            p.add_argument('--out')
    a = ap.parse_args(argv)
    App(a).run() if a.cmd == 'live' else main_lees(a)


if __name__ == '__main__':
    sys.exit(main())
