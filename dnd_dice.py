"""
dice_reader.py - leest EEN dobbelsteen met cijfers (USB-camera van boven, OpenCV + NumPy)

  driehoek (D4)            -> cijfers op de zijvlakken, stemmen (>= 2 gelijke)
  vierkant/overig (D6 met  -> het cijfer in het MIDDEN van het bovenvlak
   cijfers, D8, D10, ...)

Templates leren (eenmalig, per waarde):
  steen met de waarde boven in beeld leggen, wachten tot de rand groen/oranje is, dan
    toets 1-9 = leer die waarde        toets l = typ een waarde in de terminal (bv. 12, 00)
  Liefst 2-3 keer per waarde met een andere draaiing.

Toetsen: q stop | 1-9 leer | l leer (typ waarde) | s beeld opslaan
Start:   python dice_reader.py   (--camera 1, --image foto.jpg, --scherp 0.8)
"""
import argparse
import os
import time
from collections import Counter, deque

import cv2 as cv
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
TPL_DIR = os.path.join(DIR, 'templates_dice')
D4 = 'd4_'            # prefix voor D4-templates (kleine cijfers op de zijvlakken)
SIZE = 64
MIN_SCORE = 0.55
MIN_MARGIN = 0.03     # verschil met de op een na beste waarde (enkel middencijfer)
HISTORY = 8


def sharpen(frame, amount):
    """Verscherpen met een convolutiekernel: identiteit + amount * Laplacian."""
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
    """Grootste convexe vorm die niet tegen de rand ligt. Polariteit automatisch."""
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    t, _ = cv.threshold(blur, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    border = np.concatenate([blur[0], blur[-1], blur[:, 0], blur[:, -1]])
    flag = cv.THRESH_BINARY_INV if np.median(border) > t else cv.THRESH_BINARY
    _, mask = cv.threshold(blur, 0, 255, flag + cv.THRESH_OTSU)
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
        if hull == 0 or area / hull < 0.85:           # rommel/schaduw/hand is niet convex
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
    return m['m10'] / m['m00'], m['m01'] / m['m00']


# ----------------------------------------------------------------------------
# Cijfers isoleren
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
    """Lijst genormaliseerde cijfers. Driehoek: alle cijfers. Anders: het middencijfer."""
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
    sym = dark if cv.countNonZero(dark) <= cv.countNonZero(light) else light   # tekens = kleinste klasse
    sym = cv.morphologyEx(sym, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))

    area = cv.contourArea(contour)
    blobs = [c for c in cv.findContours(sym, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
             if 12 <= cv.contourArea(c) <= 0.5 * area]

    if kind == 'triangle':
        blobs = [c for c in blobs if cv.contourArea(c) <= 0.2 * area]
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

    # vierkant/overig: het midden van het bovenvlak = midden van ALLE tekens (het kader
    # rond het cijfer is symmetrisch). De contour zelf is onbetrouwbaar door schaduw en
    # het zichtbare zijvlak. Daarna enkel de blobs dicht bij dat midden = het cijfer.
    if not blobs:
        return []
    bx, by, bw, bh = cv.boundingRect(np.vstack(blobs))
    cx, cy = bx + bw / 2, by + bh / 2
    radius = 0.22 * max(bw, bh)
    keep = np.zeros_like(sym)
    for c in blobs:
        mx, my = centroid(c)
        if np.hypot(mx - cx, my - cy) <= radius:
            cv.drawContours(keep, [c], -1, 255, -1)
    n = normalize(keep)
    return [n] if n is not None else []


# ----------------------------------------------------------------------------
# Templates
# ----------------------------------------------------------------------------
def blur_f(im):
    return cv.GaussianBlur(im, (7, 7), 0).astype(np.float32)


def load_templates():
    general, d4 = [], []
    if os.path.isdir(TPL_DIR):
        for f in sorted(os.listdir(TPL_DIR)):
            img = cv.imread(os.path.join(TPL_DIR, f), cv.IMREAD_GRAYSCALE)
            if not f.lower().endswith('.png') or img is None:
                continue
            img = blur_f(cv.resize(img, (SIZE, SIZE)))
            parts = f[:-4].split('_')
            if f.startswith(D4):
                d4.append((parts[1], img))
            else:
                general.append((parts[0], img))
    return general, d4


def save_templates(digits, value, kind):
    os.makedirs(TPL_DIR, exist_ok=True)
    prefix = D4 if kind == 'triangle' else ''
    n = len([f for f in os.listdir(TPL_DIR) if f.startswith(f'{prefix}{value}_')])
    for i, d in enumerate(digits, 1):
        cv.imwrite(os.path.join(TPL_DIR, f'{prefix}{value}_{n + i}.png'), d)


def match(digit, pool, step=10):
    """(waarde, score, marge t.o.v. de beste ANDERE waarde), draai-onafhankelijk."""
    if not pool:
        return None, 0.0, 0.0
    best = {}
    h, w = digit.shape
    for a in range(0, 360, step):
        r = blur_f(cv.warpAffine(digit, cv.getRotationMatrix2D((w / 2, h / 2), a, 1.0), (w, h)))
        for v, t in pool:
            s = float(cv.matchTemplate(r, t, cv.TM_CCOEFF_NORMED)[0, 0])
            if s > best.get(v, -1.0):
                best[v] = s
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
    second = ranked[1][1] if len(ranked) > 1 else -1.0
    return ranked[0][0], ranked[0][1], ranked[0][1] - second


def read_value(kind, digits, general, d4):
    if not digits:
        return None
    if kind == 'triangle':
        votes = Counter()
        for d in digits:
            v, s, _ = match(d, d4)
            if v is not None and s >= MIN_SCORE:
                votes[v] += 1
        if votes:
            v, k = votes.most_common(1)[0]
            if k >= 2 or len(digits) == 1:
                return v
        return None
    v, s, margin = match(digits[0], general)
    return v if (v is not None and s >= MIN_SCORE and margin >= MIN_MARGIN) else None


def put_text(img, text, org, scale, color, thick=2):
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, color, thick)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description='Dobbelsteenlezer (D4 en middencijfer)')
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

    general, d4 = load_templates()
    print(f'Templates: {len(general)} middencijfers, {len(d4)} D4-cijfers.')
    history = deque(maxlen=HISTORY)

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

        contour = find_die(gray)
        digits, kind = [], None
        if contour is None:
            history.clear()
            put_text(out, 'Leg de dobbelsteen in beeld', (10, 30), 0.8, (255, 255, 255))
        else:
            kind = die_kind(contour)
            digits = get_digits(gray, contour, kind)
            history.append(read_value(kind, digits, general, d4))
            top = Counter(history).most_common(1)[0]
            value = top[0] if top[0] is not None and top[1] >= HISTORY // 2 + 1 else None
            color = (0, 255, 0) if value else (0, 165, 255)
            cv.drawContours(out, [contour], -1, color, 2)
            cx, cy = centroid(contour)
            put_text(out, value or '?', (int(cx) - 15, int(cy) + 15), 1.6, color, 3)
            put_text(out, f'{"D4" if kind == "triangle" else "steen"} = {value or "onleesbaar"}'
                          f'   ({len(digits)} cijfer(s) gezien)',
                     (10, out.shape[0] - 15), 0.8, (255, 255, 255))
        if digits:                                   # laat zien wat de lezer als cijfer ziet
            cv.imshow('cijfer', cv.resize(digits[0], (192, 192)))

        cv.imshow('Dice reader (q stop, 1-9 / l leer)', out)
        key = cv.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            name = os.path.join(DIR, f'worp_{time.strftime("%Y%m%d_%H%M%S")}.jpg')
            cv.imwrite(name, out)
            print('Opgeslagen:', name)
        elif key in range(ord('1'), ord('9') + 1) or key == ord('l'):
            if not digits:
                print('Geen cijfer gevonden op de steen, leren niet mogelijk.')
                continue
            value = chr(key) if key != ord('l') else input('Welke waarde ligt boven? ').strip()
            if value:
                save_templates(digits, value, kind)
                general, d4 = load_templates()
                history.clear()
                print(f'Geleerd: {value} ({len(digits)} template(s)). '
                      f'Totaal {len(general)} + {len(d4)} D4.')

    if cap is not None:
        cap.release()
    cv.destroyAllWindows()


if __name__ == '__main__':
    main()