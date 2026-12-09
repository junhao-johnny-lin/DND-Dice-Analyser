"""
Witte cijfers op dobbelstenen vinden en lezen (gebruikt door berg_lezer.py).

1. Zoek helderwitte vlekken met de grootte van een cijfer, bij meerdere drempels.
2. Houd enkel vlekken die veel lichter zijn dan hun directe omgeving (papier en nerf vallen weg).
3. Vergelijk ze in alle draaihoeken met voorbeelden van de eigen dobbelstenen (map 'cijfers').
"""
import os
import time

import cv2 as cv
import numpy as np

import dnd_dice_alles as D

NUMBERS = [str(i) for i in range(21)] + ['00'] + [f'{i}0' for i in range(3, 10)]

LEVELS = (1.35, 1.25, 1.15, 1.05, 0.95, 0.85)   # drempels t.o.v. de helderheid van het papier
SIZE = (0.04, 0.30)                             # langste zijde van een cijfer t.o.v. de beeldhoogte
MIN_CONTRAST = 40                               # cijfer t.o.v. de ring eromheen
MIN_SCORE, MIN_MARGIN = 0.60, 0.02
NEAR = 2.0                                      # een getal per steen: binnen 2x de cijfergrootte telt het beste


def _parts(w, T):
    """Losse witte vlekken boven drempel T die veel lichter zijn dan hun omgeving."""
    H, W = w.shape
    n, lab, st, _ = cv.connectedComponentsWithStats((w > T).astype(np.uint8))
    big = np.maximum(st[:, 2], st[:, 3])
    ok = ((big < SIZE[1] * H) & (big > 0.012 * H) & (st[:, 4] > 25) & (st[:, 4] < 0.01 * H * W)
          & (st[:, 0] > 1) & (st[:, 1] > 1) & (st[:, 0] + st[:, 2] < W - 1) & (st[:, 1] + st[:, 3] < H - 1))
    ok[0] = False
    out = []
    for i in np.flatnonzero(ok):
        x, y, bw, bh = (int(v) for v in st[i, :4])
        x0, y0, x1, y1 = max(0, x - 8), max(0, y - 8), min(W, x + bw + 8), min(H, y + bh + 8)
        m = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = (cv.dilate(m, np.ones((15, 15), np.uint8)) > 0) & (cv.dilate(m, np.ones((5, 5), np.uint8)) == 0)
        crop = w[y0:y1, x0:x1]
        core = float(np.median(crop[m > 0]))
        if ring.any() and core - float(np.median(crop[ring])) >= MIN_CONTRAST:
            out.append((x0, y0, m * 255, max(bw, bh), core))
    return out


UNSHARP = (1.0, 2.0)                            # unsharp masking: sterkte k, sigma van de vervaging
PRE = {'unsharp'}     # extra voorbewerking om te testen: 'grijs', 'median', 'gamma', 'unsharp', 'equalize'


def preprocess(frame):
    """Kleurbeeld -> grijsbeeld waarin de witte cijfers het helderst zijn."""
    g = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if 'grijs' in PRE else frame.min(axis=2)
    if 'equalize' in PRE:                                 # histogramequalisatie (3.5)
        g = cv.equalizeHist(g)
    if 'gamma' in PRE:                                    # gammacorrectie via een LUT (2.5, 4.3)
        g = cv.LUT(g, (255 * (np.arange(256) / 255) ** 2.0).astype(np.uint8))
    w = cv.GaussianBlur(g, (3, 3), 0)                     # Gaussiaanse smoothing (4.5)
    if 'median' in PRE:                                   # mediaanfilter tegen glansvlekjes (4.5)
        w = cv.medianBlur(w, 3)
    if 'unsharp' in PRE:                                  # unsharp masking (4.6)
        w = cv.addWeighted(w, 1 + UNSHARP[0], cv.GaussianBlur(w, (0, 0), UNSHARP[1]), -UNSHARP[0], 0)
    return w


def candidates(frame):
    """Mogelijke getallen: (middelpunt, grootte, masker, hoek linksboven)."""
    w = preprocess(frame)
    H = w.shape[0]
    lit = w[w > 40]
    if lit.size < 100:
        return []
    paper, out = float(np.median(lit)), []
    for T in sorted({int(min(250, paper * k)) for k in LEVELS}, reverse=True):
        parts = _parts(w, T)
        main = [p for p in parts if p[3] >= SIZE[0] * H]
        # met alle vlekjes erbij (streepje, gebroken cijfer), en zonder kleine glansvlekjes
        for gap, small in ((0.22, 0.0), (0.14, 0.4)):
            used = set()
            for i, p in enumerate(main):
                if i in used:
                    continue
                group, grown = [p], True
                used.add(i)
                while grown:                                  # tweede cijfer, streepje of punt erbij
                    grown = False
                    size = p[3]
                    for j, q in enumerate(parts):
                        if any(q is g for g in group) or abs(q[4] - p[4]) > 45 or q[3] > 1.6 * size or q[3] < small * size:
                            continue
                        if min(_gap(q, g) for g in group) <= gap * size:
                            group.append(q)
                            used.update(k for k, r in enumerate(main) if r is q)
                            grown = True
                x0, y0 = min(g[0] for g in group), min(g[1] for g in group)
                x1, y1 = max(g[0] + g[2].shape[1] for g in group), max(g[1] + g[2].shape[0] for g in group)
                m = np.zeros((y1 - y0, x1 - x0), np.uint8)
                for gx, gy, gm, _, _ in group:
                    a = m[gy - y0:gy - y0 + gm.shape[0], gx - x0:gx - x0 + gm.shape[1]]
                    a[:] = np.maximum(a, gm)
                ys, xs = np.nonzero(m)
                (cx, cy), r = cv.minEnclosingCircle(np.float32(np.stack([xs, ys], 1)))
                out.append(((cx + x0, cy + y0), 2 * r, m, (x0, y0), max(g[4] for g in group)))
    return out


def _gap(a, b):
    ax, ay, bx, by = a[0] + 8, a[1] + 8, b[0] + 8, b[1] + 8
    aw, ah, bw, bh = a[2].shape[1] - 16, a[2].shape[0] - 16, b[2].shape[1] - 16, b[2].shape[0] - 16
    dx, dy = max(bx - ax - aw, ax - bx - bw, 0), max(by - ay - ah, ay - by - bh, 0)
    return float(np.hypot(dx, dy))


def match(norm, values, T):
    """Zoals D.match_template, maar met vooraf berekende voorbeelden T (veel sneller)."""
    def scores(angles):
        return D._zn(np.stack([D.blur_f(D.rotate(norm, a)) for a in angles])) @ T.T
    coarse = list(range(0, 360, 15))
    S = scores(coarse)
    fine = sorted({coarse[i] + d for i in np.argsort(S.max(1))[-3:] for d in (-10, -5, 5, 10)})
    per = np.maximum(S.max(0), scores(fine).max(0))
    best = {}
    for v, sc in zip(values, per):
        best[v] = max(best.get(v, -1.0), float(sc))
    r = sorted(best.items(), key=lambda kv: -kv[1])
    return r[0][0], r[0][1], r[0][1] - (r[1][1] if len(r) > 1 else 0.0)


def allowed(die):
    """Waarden die op deze steen kunnen staan (None = alle getallen)."""
    if die == 'd100':                                     # d% en d10 samen
        return set(D.VALID['d%']) | set(D.VALID['d10'])
    return set(NUMBERS) if die is None else set(D.VALID[die])


def _dist(a, b):
    return np.hypot(a['center'][0] - b['center'][0], a['center'][1] - b['center'][1])


class NumberReader:
    """die = 'd4' ... 'd20', 'd%' of None (alle getallen)."""

    def __init__(self, folder=None, die=None):
        self.die, self.folder, self._cache = die, folder, {}
        self.own, self.raw = [], {}                       # (waarde, streep/geen, beeld)
        if folder and os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):          # bv. 7_123.png of 6streep_123.png
                img = cv.imread(os.path.join(folder, f), cv.IMREAD_GRAYSCALE) if f.endswith('.png') else None
                if img is not None and img.shape == (D.TPL_SIZE, D.TPL_SIZE):
                    self._own(f.split('_')[0], img)

    def _own(self, name, img):
        value = name.replace('streep', '')
        mark = 'streep' if 'streep' in name else 'geen' if value in ('6', '9') else None
        self.own.append((value, mark, D.blur_f(img)))
        if len(value) == 1 and mark != 'streep':
            self.raw.setdefault(value, img)               # eerste voorbeeld, rechtop gefotografeerd
        self._cache = {}

    def add(self, name, mask):
        """Eigen voorbeeld bewaren; name = waarde, met 'streep' erachter voor een onderstreepte 6 of 9."""
        os.makedirs(self.folder, exist_ok=True)
        n = D.normalize_symbol(mask)
        path = os.path.join(self.folder, f'{name}_{time.time_ns() // 1000000}.png')
        cv.imwrite(path, n)
        self._own(name, n)
        return path

    def _composed(self):
        """Getallen van twee cijfers, samengesteld uit de eigen losse cijfers."""
        raw = dict(self.raw)
        if '6' in raw and '9' not in raw:
            raw['9'] = cv.rotate(raw['6'], cv.ROTATE_180)
        out = []
        known = {v for v, _, _ in self.own}               # echte voorbeelden gaan voor
        for num in (n for n in NUMBERS if len(n) == 2 and n not in known and all(c in raw for c in n)):
            for gap in (6, 14):
                glyphs = []
                for c in num:
                    x, y, w, h = cv.boundingRect(raw[c])
                    glyphs.append(cv.resize(raw[c][y:y + h, x:x + w], (max(1, round(w * 100 / h)), 100)))
                space = np.zeros((100, gap), np.uint8)
                img = cv.copyMakeBorder(np.hstack([glyphs[0], space, glyphs[1]]), 9, 9, 9, 9, cv.BORDER_CONSTANT, value=0)
                out.append((num, None, D.blur_f(D.normalize_symbol(cv.threshold(img, 127, 255, cv.THRESH_BINARY)[1]))))
        return out

    def _examples(self):
        if self.die not in self._cache:
            ok = allowed(self.die)
            both = '6' in ok and '9' in ok                # dan is een 6 zonder streepje dubbelzinnig
            use = [(v, t) for v, m, t in self.own + self._composed() if v in ok and not (both and m == 'geen')]
            if not use:
                raise SystemExit(f'Nog geen voorbeelden voor {self.die or "alle getallen"} in {self.folder}')
            self._cache[self.die] = ([v for v, _ in use], D._zn(np.stack([t for _, t in use])))
        return self._cache[self.die]

    def read(self, frame):
        """Lijst dicts: value (of None), score, margin, center, size, mask, box."""
        values, T = self._examples()
        found = []
        for c, size, m, corner, core in candidates(frame):
            rect = cv.minAreaRect(cv.findNonZero(m))[1]
            if max(rect) > 9 * max(min(rect), 1) or not SIZE[0] <= size / frame.shape[0] <= SIZE[1]:
                continue                                  # reflectie op een rand, of cijfers van meerdere vlakken samen
            v, score, margin = match(D.normalize_symbol(m), values, T)
            found.append({'value': str(v), 'score': score, 'margin': margin, 'center': c, 'size': size,
                          'core': core, 'mask': m, 'box': (*corner, m.shape[1], m.shape[0])})
        # het echte cijfer is wit: helderheid telt mee, zodat een reflectie op een zijvlak verliest,
        # en een klein fragment van de tekening mag het niet winnen van een heel cijfer
        # (een grote, minder witte of onzekere vlek telt niet als heel cijfer)
        top = max((r['core'] for r in found), default=0)
        found = [r for r in found if r['core'] >= 0.7 * top]   # zijvlakken en reflecties zijn minder wit
        good = [r for r in found if r['score'] >= MIN_SCORE and r['margin'] >= 0.04 and r['core'] >= 0.75 * top]
        for r in found:
            near = [g['size'] for g in good if _dist(r, g) <= NEAR * max(r['size'], g['size'])]
            q = r['size'] / max(near, default=r['size'])
            # helderste meting op deze plaats: het bovenvlak is witter dan de zijvlakken
            white = max(g['core'] for g in found if _dist(r, g) <= 0.25 * r['size'] and 0.7 <= g['size'] / r['size'] <= 1.4)
            r['rank'] = r['score'] + 1.2 * white / top + (0.5 if q >= 0.65 else 0.5 * q)
        found.sort(key=lambda r: -r['rank'])
        out = []
        for r in found:                                   # per plaats de beste overeenkomst
            if r['score'] < 0.55 or any(_dist(r, o) <= NEAR * max(r['size'], o['size']) for o in out):
                continue
            # hetzelfde cijfer bij andere drempels stemt mee: een dun streepje kan bij een drempel wegvallen
            same = [g for g in found if _dist(r, g) <= 0.25 * r['size'] and 0.8 <= g['size'] / r['size'] <= 1.25
                    and g['core'] >= 0.8 * r['core']]
            votes = {}
            for g in same:
                votes[g['value']] = votes.get(g['value'], 0) + max(g['score'] - 0.5, 0)
            best = max(votes, key=votes.get)
            r = dict(max((g for g in same if g['value'] == best), key=lambda g: g['score']))
            second = max((v for k, v in votes.items() if k != best), default=0)
            if r['score'] < MIN_SCORE or r['margin'] < MIN_MARGIN or second > 0.85 * votes[best]:
                r['value'] = None
            out.append(r)
        return sorted(out, key=lambda r: (r['center'][0], r['center'][1]))
