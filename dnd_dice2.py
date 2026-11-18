"""
dice_reader_multi.py - leest dobbelstenen van verschillende soorten (USB-camera van boven)

Soorten: D4 (driehoek, cijfers op de zijvlakken), D6, D8, D10, D12, D20 (cijfer of logo
in het MIDDEN van het bovenvlak). Het LOGO is op elke steen de HOOGSTE waarde
(D6 -> 6, D20 -> 20, ...).

Database: map 'dice_db' naast dit script, met een submap per soort:
    dice_db/d4/4_1.png   dice_db/d6/6_1.png   dice_db/d20/20_2.png ...
De map wordt automatisch aangemaakt.

Leren (eenmalig, per waarde, liefst 2-3x met een andere draaiing):
  1. kies de soort met 't' (auto -> d4 -> d6 -> d8 -> d10 -> d12 -> d20)
  2. leg de steen met de waarde boven in beeld, wacht tot de rand groen/oranje is
  3. toets 1-9 = leer die waarde | h = leer het LOGO (hoogste waarde van die soort)
     l = typ een waarde in de terminal (bv. 12)

Toetsen: q stop | t soort kiezen | 1-9 leer | h leer logo | l leer (typ waarde)
         u laatste geleerde template wissen | s beeld opslaan
Start:   python dice_reader_multi.py   (--camera 1, --image foto.jpg, --scherp 0.8)
"""
import argparse
import os
import time
from collections import Counter, deque

import cv2 as cv
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(DIR, 'dice_db')
TYPES = ['d4', 'd6', 'd8', 'd10', 'd12', 'd20']
MAX_VALUE = {'d4': '4', 'd6': '6', 'd8': '8', 'd10': '10', 'd12': '12', 'd20': '20'}
MODES = ['auto'] + TYPES
SIZE = 64
MIN_SCORE = 0.55
MIN_MARGIN = 0.03      # verschil met de op een na beste waarde (enkel middencijfer/logo)
HISTORY = 8


def ensure_db():
    for t in TYPES:
        os.makedirs(os.path.join(DB_DIR, t), exist_ok=True)


def sharpen(frame, amount):
    if amount <= 0:
        return frame
    k = np.zeros((3, 3), np.float32)
    k[1, 1] = 1.0
    k += amount * np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float32)
    return cv.filter2D(frame, -1, k)


# ----------------------------------------------------------------------------
# Steen vinden
# ----------------------------------------------------------------------------
def find_die(gray):
    """Grootste convexe vorm die niet tegen de rand ligt. Schaduw wordt weggefilterd."""
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    t, _ = cv.threshold(blur, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    border = np.concatenate([blur[0], blur[-1], blur[:, 0], blur[:, -1]])
    if np.median(border) > t:                 # donkere steen op lichte ondergrond
        _, mask = cv.threshold(blur, t * 0.6, 255, cv.THRESH_BINARY_INV)   # schaduw valt weg
    else:                                     # lichte steen op donkere ondergrond
        _, mask = cv.threshold(blur, t, 255, cv.THRESH_BINARY)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((5, 5), np.uint8))

    H, W = gray.shape
    best, best_area = None, 0
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        area = cv.contourArea(c)
        if not (0.002 * W * H <= area <= 0.4 * W * H):
            continue
        x, y, w, h = cv.boundingRect(c)
        if x <= 3 or y <= 3 or x + w >= W - 3 or y + h >= H - 3:
            continue
        hull = cv.contourArea(cv.convexHull(c))
        if hull == 0 or area / hull < 0.85:
            continue
        if area > best_area:
            best, best_area = c, area
    return best


def die_kind(contour):
    area = cv.contourArea(contour)
    tri_area, _ = cv.minEnclosingTriangle(np.asarray(contour, np.float32))
    if tri_area > 0 and area / tri_area > 0.85:
        return 'triangle'
    return 'other'


def centroid(c):
    m = cv.moments(c)
    if m['m00'] == 0:
        x, y, w, h = cv.boundingRect(c)
        return x + w / 2, y + h / 2
    return m['m10'] / m['m00'], m['m01'] / m['m00']


# ----------------------------------------------------------------------------
# Cijfers / logo isoleren
# ----------------------------------------------------------------------------
def normalize(mask):
    pts = cv.findNonZero(mask)
    if pts is None:
        return None
    (cx, cy), r = cv.minEnclosingCircle(pts)
    s = (SIZE / 2 - 2) / max(r, 3.0)
    M = np.float32([[s, 0, SIZE / 2 - cx * s], [0, s, SIZE / 2 - cy * s]])
    out = cv.warpAffine(mask, M, (SIZE, SIZE), flags=cv.INTER_AREA)
    return cv.threshold(out, 127, 255, cv.THRESH_BINARY)[1]


def get_digits(gray, contour, kind):
    """Lijst genormaliseerde tekens. Driehoek: alle cijfers. Anders: cijfer/logo in het midden."""
    H, W = gray.shape
    x, y, w, h = cv.boundingRect(contour)
    x0, y0, x1, y1 = max(0, x - 4), max(0, y - 4), min(W, x + w + 4), min(H, y + h + 4)
    crop = cv.GaussianBlur(gray[y0:y1, x0:x1], (3, 3), 0)

    die = np.zeros(gray.shape, np.uint8)
    cv.drawContours(die, [contour], -1, 255, -1)
    er = max(2, int((0.04 if kind == 'triangle' else 0.10) * min(w, h)))
    inner = cv.erode(die[y0:y1, x0:x1],
                     cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1)))

    bs = max(11, int(0.6 * min(w, h))) | 1
    dark = cv.adaptiveThreshold(crop, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, bs, 8)
    light = cv.adaptiveThreshold(crop, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, bs, -8)
    dark, light = cv.bitwise_and(dark, inner), cv.bitwise_and(light, inner)
    sym = dark if cv.countNonZero(dark) <= cv.countNonZero(light) else light
    sym = cv.morphologyEx(sym, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))

    area = cv.contourArea(contour)

    if kind == 'triangle':
        blobs = [c for c in cv.findContours(sym, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
                 if 12 <= cv.contourArea(c) <= 0.2 * area]
        biggest = max((cv.contourArea(c) for c in blobs), default=0)
        digits = []
        for c in blobs:
            if cv.contourArea(c) < 0.4 * biggest:
                continue
            m = np.zeros_like(sym)
            cv.drawContours(m, [c], -1, 255, -1)
            n = normalize(m)
            if n is not None:
                digits.append(n)
        return digits

    # vierkant/overig: stukjes samenvoegen (logo of getal van 2 cijfers blijft heel) en
    # alles dicht bij het midden van de steen bewaren, rommel aan de rand valt weg.
    k = max(5, int(0.06 * min(w, h))) | 1
    merged = cv.morphologyEx(sym, cv.MORPH_CLOSE,
                             cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)))
    blobs = [c for c in cv.findContours(merged, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
             if 30 <= cv.contourArea(c) <= 0.5 * area]
    if not blobs:
        return []
    biggest = max(cv.contourArea(c) for c in blobs)
    dcx, dcy = centroid(contour)
    dcx, dcy = dcx - x0, dcy - y0
    keep = np.zeros_like(sym)
    for c in blobs:
        mx, my = centroid(c)
        if np.hypot(mx - dcx, my - dcy) <= 0.3 * min(w, h) and cv.contourArea(c) >= 0.08 * biggest:
            cv.drawContours(keep, [c], -1, 255, -1)
    n = normalize(keep)
    return [n] if n is not None else []


# ----------------------------------------------------------------------------
# Database en matching
# ----------------------------------------------------------------------------
def blur_f(im):
    return cv.GaussianBlur(im, (7, 7), 0).astype(np.float32)


def load_db():
    """db[soort] = lijst van (waarde, afbeelding)."""
    ensure_db()
    db = {t: [] for t in TYPES}
    for t in TYPES:
        folder = os.path.join(DB_DIR, t)
        for f in sorted(os.listdir(folder)):
            if not f.lower().endswith('.png'):
                continue
            img = cv.imread(os.path.join(folder, f), cv.IMREAD_GRAYSCALE)
            if img is None:
                continue
            db[t].append((f[:-4].split('_')[0], blur_f(cv.resize(img, (SIZE, SIZE)))))
    return db


def save_template(digits, die_type, value):
    folder = os.path.join(DB_DIR, die_type)
    os.makedirs(folder, exist_ok=True)
    n = len([f for f in os.listdir(folder) if f.startswith(f'{value}_')])
    saved = []
    for i, d in enumerate(digits, 1):
        path = os.path.join(folder, f'{value}_{n + i}.png')
        cv.imwrite(path, d)
        saved.append(path)
    return saved


def match(digit, pool, step=10):
    """pool = lijst (soort, waarde, afbeelding). Geeft (soort, waarde, score, marge)."""
    if not pool:
        return None, None, 0.0, 0.0
    best = {}                                     # waarde -> (score, soort)
    h, w = digit.shape
    for a in range(0, 360, step):
        r = blur_f(cv.warpAffine(digit, cv.getRotationMatrix2D((w / 2, h / 2), a, 1.0), (w, h)))
        for t, v, tpl in pool:
            s = float(cv.matchTemplate(r, tpl, cv.TM_CCOEFF_NORMED)[0, 0])
            if v not in best or s > best[v][0]:
                best[v] = (s, t)
    ranked = sorted(best.items(), key=lambda kv: kv[1][0], reverse=True)
    second = ranked[1][1][0] if len(ranked) > 1 else -1.0
    v, (s, t) = ranked[0]
    return t, v, s, s - second


def make_pool(db, types):
    return [(t, v, img) for t in types for v, img in db[t]]


def read_value(kind, digits, db, mode):
    """Geeft (soort, waarde) of None."""
    if not digits:
        return None
    if kind == 'triangle':
        pool = make_pool(db, ['d4'])
        votes = Counter()
        for d in digits:
            t, v, s, _ = match(d, pool)
            if v is not None and s >= MIN_SCORE:
                votes[v] += 1
        if votes:
            v, k = votes.most_common(1)[0]
            if k >= 2 or len(digits) == 1:
                return ('d4', v)
        return None
    types = [t for t in TYPES if t != 'd4'] if mode == 'auto' else [mode]
    t, v, s, margin = match(digits[0], make_pool(db, types))
    if v is not None and s >= MIN_SCORE and margin >= MIN_MARGIN:
        return (t, v)
    return None


def put_text(img, text, org, scale, color, thick=2):
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, color, thick)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description='Dobbelsteenlezer voor meerdere soorten')
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--image', default=None)
    ap.add_argument('--scherp', type=float, default=0.8, help='verscherping (0 = uit)')
    args = ap.parse_args()

    cap, still = None, None
    if args.image:
        still = cv.imread(args.image)
        if still is None:
            print(f'Fout: kan {args.image} niet openen')
            return
    else:
        cap = cv.VideoCapture(args.camera, cv.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv.VideoCapture(args.camera)
        if not cap.isOpened():
            print(f'Fout: camera {args.camera} niet gevonden. Probeer --camera 1.')
            return
        cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

    db = load_db()
    print(f'Database: {DB_DIR}')
    print('Templates: ' + ', '.join(f'{t}={len(db[t])}' for t in TYPES))
    mode_i = 0
    history = deque(maxlen=HISTORY)
    last_saved = []

    while True:
        if still is not None:
            frame = still.copy()
        else:
            ok, frame = cap.read()
            if not ok:
                print('Fout: geen beeld van de camera.')
                break
        frame = sharpen(frame, args.scherp)
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        out = frame.copy()
        mode = MODES[mode_i]

        contour = find_die(gray)
        digits, kind, result = [], None, None
        if contour is None:
            history.clear()
            put_text(out, 'Leg de dobbelsteen in beeld', (10, 30), 0.8, (255, 255, 255))
        else:
            if mode == 'auto':
                kind = die_kind(contour)
            else:
                kind = 'triangle' if mode == 'd4' else 'other'
            digits = get_digits(gray, contour, kind)
            history.append(read_value(kind, digits, db, mode))
            top = Counter(history).most_common(1)[0]
            result = top[0] if top[0] is not None and top[1] >= HISTORY // 2 + 1 else None
            color = (0, 255, 0) if result else (0, 165, 255)
            cv.drawContours(out, [contour], -1, color, 2)
            cx, cy = centroid(contour)
            if result:
                die_type, value = result
                logo = ' (logo)' if value == MAX_VALUE[die_type] else ''
                label, text = value, f'{die_type.upper()} = {value}{logo}'
            else:
                label, text = '?', 'onleesbaar'
            put_text(out, label, (int(cx) - 15, int(cy) + 15), 1.6, color, 3)
            put_text(out, f'{text}   ({len(digits)} teken(s) gezien)',
                     (10, out.shape[0] - 15), 0.8, (255, 255, 255))
        put_text(out, f'soort: {mode}   (t = wisselen)', (10, 60), 0.7, (255, 255, 0), 2)
        if digits:
            cv.imshow('cijfer', cv.resize(digits[0], (192, 192)))

        cv.imshow('Dice reader (q stop, t soort, 1-9/h/l leer)', out)
        key = cv.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('t'):
            mode_i = (mode_i + 1) % len(MODES)
            history.clear()
            print(f'Soort: {MODES[mode_i]}')
        elif key == ord('s'):
            name = os.path.join(DIR, f'worp_{time.strftime("%Y%m%d_%H%M%S")}.jpg')
            cv.imwrite(name, out)
            print('Opgeslagen:', name)
        elif key == ord('u'):
            for p in last_saved:
                if os.path.exists(p):
                    os.remove(p)
            print(f'{len(last_saved)} template(s) gewist.' if last_saved else 'Niets om te wissen.')
            last_saved = []
            db = load_db()
            history.clear()
        elif key in range(ord('1'), ord('9') + 1) or key in (ord('l'), ord('h')):
            if not digits:
                print('Geen teken gevonden op de steen, leren niet mogelijk.')
                continue
            if mode == 'auto':
                if kind != 'triangle':
                    print('Kies eerst de soort met de toets t (d6, d8, d20, ...).')
                    continue
                learn_type = 'd4'
            else:
                learn_type = mode
            if key == ord('h'):
                value = MAX_VALUE[learn_type]
            elif key == ord('l'):
                value = input('Welke waarde ligt boven? ').strip()
            else:
                value = chr(key)
            if value:
                last_saved = save_template(digits, learn_type, value)
                db = load_db()
                history.clear()
                extra = ' (logo = hoogste waarde)' if value == MAX_VALUE[learn_type] else ''
                print(f'Geleerd: {learn_type} = {value}{extra}, {len(last_saved)} template(s). '
                      + ', '.join(f'{t}={len(db[t])}' for t in TYPES))

    if cap is not None:
        cap.release()
    cv.destroyAllWindows()


if __name__ == '__main__':
    main()