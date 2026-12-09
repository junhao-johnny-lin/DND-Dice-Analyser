"""
DnD dice reader – alles in één bestand.

Leest d4, d6, d8, d10, d12, d20 en procentsteen van een foto (camera van bovenaf),
bepaalt per steen het type en de bovenste waarde, en telt de worp op.
Gebaseerd op de code van [collega], uitgebreid met alternatieven per stap,
type-herkenning, training en evaluatie.

Gebruik:
  python dnd_dice_alles.py live --decor                                  (USB-camera, toetsen: q b l r f s p)
  python dnd_dice_alles.py lees foto.jpg --achtergrond leeg.jpg --out resultaat.jpg
  python dnd_dice_alles.py train data/train --alles --decor
  python dnd_dice_alles.py evaluate data/test --decor
  python dnd_dice_alles.py synth --out data/test_synth --n 60 --decor     (nep-worpen, enkel om te testen)

Elk subcommando heeft --help.
"""
import argparse
import csv
import os
import pickle
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import cv2 as cv
import numpy as np

# ============================================================================
# dice_reader/config.py
# ============================================================================
ROOT = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(ROOT, 'templates')
MODEL_DIR = os.path.join(ROOT, 'models')
LOG_PATH = os.path.join(ROOT, 'worpen.csv')

# ---------------------------------------------------------------- dobbelstenen
DIE_TYPES = ['d4', 'd6', 'd8', 'd10', 'd12', 'd20', 'd%']
VALID = {
    'd4': [str(i) for i in range(1, 5)],
    'd6': [str(i) for i in range(1, 7)],
    'd8': [str(i) for i in range(1, 9)],
    'd10': [str(i) for i in range(10)],          # '0' telt standaard als 10
    'd12': [str(i) for i in range(1, 13)],
    'd20': [str(i) for i in range(1, 21)],
    'd%': ['00'] + [f'{i}0' for i in range(1, 10)],
}
# groepen die de regel-classificatie niet uit elkaar kan houden; het gelezen cijfer beslist
GROUPS = {'d8/d20': ['d8', 'd20'], 'd10/d%': ['d10', 'd%']}

# ---------------------------------------------------------------- vaste parameters
TPL_SIZE = 64            # genormaliseerde grootte van een cijfer
FACE_SIZE = 160          # rechtgezet bovenvlak van een d6 (blob/hough)
D4_PREFIX = 'd4_'        # templates van d4-cijfers apart (klein, op de zijvlakken)
MIN_SCORE = 0.60         # minimale template-score
MIN_MARGIN = 0.03        # minimaal verschil met de beste ANDERE waarde
COARSE_STEP = 15         # graden: grove zoektocht naar de draaihoek van een cijfer
FINE_STEP = 5            # graden: verfijning rond de beste hoek
CENTRE_RADIUS = 0.40     # zoekstraal rond het midden (x steenbreedte) voor tekens op het bovenvlak
CLUSTER_GAP = 0.08       # max. tussenruimte (x steenbreedte) tussen delen van één cijfer
DECOR_FRAC = 0.035       # decoratiefilter: lijnen dunner dan 3,5 % van de steenbreedte vallen weg
MIN_SOLIDITY = 0.85      # oppervlakte / convex omhulsel: een hand of rommel is niet convex
WATERSHED_FRAC = 0.6     # distance transform: kern van een steen = > 60 % van de max. afstand
SAMPLE_EVERY = 0.3       # s tussen twee leesrondes (live)
LAYOUT_TOL = 12          # px: zoveel mag een steen bewegen zonder dat de timer herstart


@dataclass
class Settings:
    """Welke methode per stap. Elke stap heeft minstens twee alternatieven (voorstel § 3.4)."""
    seg: str = 'achtergrond'     # achtergrond | otsu | adaptive | hsv
    split: bool = True           # aanrakende stenen splitsen met distance transform + watershed
    clahe: bool = False          # CLAHE op het grijsbeeld waarop de tekens gelezen worden
    decor: bool = False          # dunne decoratielijnen (gegraveerde barsten) wegfilteren
    type: str = 'regels'         # regels | vorm (vormkenmerken + SVM) | hog (HOG + SVM)
    ogen: str = 'contour'        # contour | blob | hough
    cijfers: str = 'template'    # template | svm | tesseract
    thr: int = 0                 # vaste drempel (0 = automatisch)
    invert: bool = False         # steen donkerder dan de ondergrond (otsu)
    close_k: int = 9             # kernel om ogen/cijfers in het masker dicht te maken
    min_area: int = 2000         # px²
    max_area: int = 60000        # px²
    zero_is_ten: bool = True     # losse d10 met '0' telt als 10

    def label(self):
        return (f"seg={self.seg}{'+ws' if self.split else ''}{' decor' if self.decor else ''} type={self.type} "
                f"ogen={self.ogen} cijfers={self.cijfers}")


# ============================================================================
# dice_reader/segment.py
# ============================================================================
SEG_METHODS = ('achtergrond', 'otsu', 'adaptive', 'hsv')


def to_gray(frame, clahe=False):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    if clahe:
        gray = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return gray


def prepare_background(frame):
    return None if frame is None else cv.GaussianBlur(frame, (5, 5), 0)


def _border_mean(mask):
    return np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]]).mean()


def _minority_flip(mask):
    """True als de witte klasse de meerderheid is: dan is wit de ondergrond en moet het masker om."""
    return cv.countNonZero(mask) > 0.5 * mask.size


def _fill_holes(mask):
    out = np.zeros_like(mask)
    cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    cv.drawContours(out, cnts, -1, 255, cv.FILLED)
    return out


def make_mask(frame, background, s):
    """Binair masker: 255 = dobbelsteen. 'background' = geblurde foto van de lege tray."""
    method = s.seg
    if method == 'achtergrond' and background is None:
        method = 'hsv'                     # nog geen achtergrond vastgelegd

    if method == 'achtergrond':
        # verschil met de lege tray: werkt voor alle kleuren stenen
        if background.shape[:2] != frame.shape[:2]:
            (bh, bw), (fh, fw) = background.shape[:2], frame.shape[:2]
            if abs(bh - fh) > 0.02 * fh or abs(bw - fw) > 0.02 * fw:
                raise SystemExit(f'achtergrondfoto is {bw}x{bh}, foto is {fw}x{fh}: maak beide '
                                 'met de camera op dezelfde plaats en dezelfde resolutie')
            background = cv.resize(background, (fw, fh))
        diff = cv.absdiff(cv.GaussianBlur(frame, (5, 5), 0), background).max(axis=2)
        _, mask = cv.threshold(diff, s.thr if s.thr > 0 else 30, 255, cv.THRESH_BINARY)

    elif method == 'otsu':
        g = cv.GaussianBlur(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (5, 5), 0)
        flag = cv.THRESH_BINARY_INV if s.invert else cv.THRESH_BINARY
        if s.thr == 0:
            _, mask = cv.threshold(g, 0, 255, flag + cv.THRESH_OTSU)
        else:
            _, mask = cv.threshold(g, s.thr, 255, flag)
        if not s.invert and _minority_flip(mask):        # stenen beslaan de kleinste oppervlakte
            mask = cv.bitwise_not(mask)

    elif method == 'adaptive':
        g = to_gray(cv.GaussianBlur(frame, (5, 5), 0), clahe=True)
        block = max(31, (min(g.shape) // 4) | 1)          # groter dan een steen
        mask = cv.adaptiveThreshold(g, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, block, -10)
        if _minority_flip(mask):
            mask = cv.adaptiveThreshold(g, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, block, 10)

    elif method == 'hsv':
        # afstand tot de kleur van de ondergrond in HSV. De ondergrond = de mediaan van het
        # hele beeld (de stenen beslaan altijd de minderheid van de pixels, de beeldrand kan
        # iets anders zijn, bv. het bureau rond de tray).
        # hue is cirkelvormig en telt enkel mee waar de kleur verzadigd is
        hsv = cv.cvtColor(cv.medianBlur(frame, 5), cv.COLOR_BGR2HSV).astype(np.float32)
        h, sat, v = cv.split(hsv)
        hb, sb, vb = np.median(hsv.reshape(-1, 3), axis=0)
        dh = np.abs(h - hb)
        dh = np.minimum(dh, 180 - dh) / 90.0 * 255
        dist = 0.5 * dh * np.minimum(sat, sb + 1e-3) / 255.0 + np.abs(sat - sb) + np.abs(v - vb)
        dist = cv.normalize(dist, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
        _, mask = cv.threshold(dist, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    else:
        raise ValueError(f'onbekende segmentatiemethode: {method}')

    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (s.close_k, s.close_k))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, k)                         # ogen/cijfers dicht
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))  # ruis weg
    return _fill_holes(mask)


def split_touching(mask, frame):
    """Aanrakende stenen splitsen: distance transform -> kern per steen -> watershed.
    Enkel vlekken met meer dan één kern worden opgesplitst."""
    n, labels = cv.connectedComponents(mask)
    dist = cv.distanceTransform(mask, cv.DIST_L2, 5)
    sure_fg = np.zeros(mask.shape, np.uint8)
    for i in range(1, n):
        comp = labels == i
        dmax = dist[comp].max()
        sure_fg[comp & (dist > WATERSHED_FRAC * dmax)] = 255
    nm, markers = cv.connectedComponents(sure_fg)
    if nm - 1 <= n - 1:                     # nergens meer kernen dan vlekken: niets te splitsen
        return mask
    markers = markers + 1                   # achtergrond = 1, kernen = 2..
    markers[(mask > 0) & (sure_fg == 0)] = 0  # onbekend gebied: watershed beslist
    markers = cv.watershed(frame.copy(), markers)
    out = np.zeros_like(mask)
    out[markers > 1] = 255
    out[markers == -1] = 0                  # grenslijnen tussen stenen
    out = cv.erode(out, np.ones((3, 3), np.uint8))   # grens iets verbreden
    return out


def find_dice(mask, s):
    """Contouren met een geldige oppervlakte die convex genoeg zijn."""
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    dice = []
    for c in contours:
        area = cv.contourArea(c)
        if not (s.min_area <= area <= s.max_area):
            continue
        hull = cv.contourArea(cv.convexHull(c))
        if hull == 0 or area / hull < MIN_SOLIDITY:
            continue
        dice.append(c)
    return dice


def centroid(contour):
    m = cv.moments(contour)
    return (m['m10'] / m['m00'], m['m01'] / m['m00'])


def detect(frame, background, s):
    mask = make_mask(frame, background, s)
    if s.split:
        mask = split_touching(mask, frame)
    return find_dice(mask, s), mask


# ============================================================================
# dice_reader/total.py
# ============================================================================
def compute_total(dice, zero_is_ten=True):
    """
    dice = lijst (type, label); label None = onleesbaar (telt niet mee).
      - procentsteen (d%) + één d10 = d100: '00' + '0' = 100, anders tientallen + eenheden
      - een losse d10 met '0' telt als 10 (zero_is_ten)
      - een steen zonder gekend type telt met zijn gelezen waarde
    Geeft (totaal, aantal onleesbaar, uitleg-string).
    """
    readable = [(t, l) for t, l in dice if l is not None]
    unreadable = len(dice) - len(readable)
    pct = [l for t, l in readable if t == 'd%']
    d10 = [l for t, l in readable if t == 'd10']
    rest = [(t, l) for t, l in readable if t not in ('d%', 'd10')]

    total, parts = 0, []
    while pct and d10:                               # d100-paren
        p, u = pct.pop(0), d10.pop(0)
        v = int(p) + int(u)
        v = 100 if v == 0 else v
        total += v
        parts.append(f'd100={v}')
    for u in d10:
        v = 10 if (u == '0' and zero_is_ten) else int(u)
        total += v
        parts.append(f'd10={v}')
    for p in pct:                                    # procentsteen zonder d10
        total += int(p)
        parts.append(f'd%={int(p)}')
    for t, l in rest:
        total += int(l)
        parts.append(f'{t or "?"}={l}')
    return total, unreadable, ' + '.join(parts)


# ============================================================================
# dice_reader/classify.py
# ============================================================================
TYPE_METHODS = ('regels', 'vorm', 'hog')


# ---------------------------------------------------------------- regels
def n_vertices(contour, eps=0.04):
    hull = cv.convexHull(contour)
    return len(cv.approxPolyDP(hull, eps * cv.arcLength(hull, True), True))


def classify_rules(contour):
    """Geeft een type of een groep ('d8/d20', 'd10/d%') die het cijfer later beslist."""
    area = cv.contourArea(contour)
    tri_area, _ = cv.minEnclosingTriangle(np.asarray(contour, dtype=np.float32))
    if tri_area > 0 and area / tri_area > 0.85:
        return 'd4'
    (_, (w, h), _) = cv.minAreaRect(contour)
    if w * h > 0 and area / (w * h) > 0.88 and 0.8 < w / h < 1.25:
        return 'd6'
    n = n_vertices(contour)
    if n >= 8:
        return 'd12'          # tienhoekige omtrek
    if n in (4, 5):
        return 'd10/d%'       # vliegervorm
    return 'd8/d20'           # zeshoekige omtrek


# ---------------------------------------------------------------- kenmerken
def shape_features(contour, gray):
    area = cv.contourArea(contour)
    peri = cv.arcLength(contour, True)
    hull = cv.convexHull(contour)
    (_, (w, h), _) = cv.minAreaRect(contour)
    (_, _), r = cv.minEnclosingCircle(contour)
    tri_area, _ = cv.minEnclosingTriangle(np.asarray(contour, dtype=np.float32))
    hu = cv.HuMoments(cv.moments(contour)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    diag = np.hypot(*gray.shape[:2])
    return np.array([
        n_vertices(contour, 0.02), n_vertices(contour, 0.04), n_vertices(contour, 0.06),
        area / max(cv.contourArea(hull), 1),            # soliditeit
        area / max(w * h, 1),                           # extent t.o.v. draaiende rechthoek
        area / max(np.pi * r * r, 1),                   # t.o.v. omschreven cirkel
        area / max(tri_area, 1),                        # t.o.v. omschreven driehoek
        min(w, h) / max(w, h, 1),                       # aspect ratio
        4 * np.pi * area / max(peri * peri, 1),         # rondheid
        np.sqrt(area) / diag,                           # grootte (vaste camerahoogte)
        *hu[:4],
    ], np.float32)


def hog(img, cell=8, block=2, bins=9):
    """
    HOG-beschrijving (Histogram of Oriented Gradients), zelf geschreven met NumPy zodat de
    code niet afhangt van cv.HOGDescriptor (ontbreekt in sommige OpenCV-versies).
    Zelfde opbouw als de standaard: cellen van 8x8, 9 richtingen (0-180 graden),
    blokken van 2x2 cellen met stap 1 cel, L2-Hys-normalisatie.
    """
    img = img.astype(np.float32)
    gx = cv.Sobel(img, cv.CV_32F, 1, 0, ksize=1)
    gy = cv.Sobel(img, cv.CV_32F, 0, 1, ksize=1)
    mag, ang = cv.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180
    ch, cw = img.shape[0] // cell, img.shape[1] // cell
    b = np.minimum((ang / (180 / bins)).astype(int), bins - 1)
    hist = np.zeros((ch, cw, bins), np.float32)
    for k in range(bins):
        m = np.where(b == k, mag, 0)[:ch * cell, :cw * cell]
        hist[:, :, k] = m.reshape(ch, cell, cw, cell).sum(axis=(1, 3))
    feats = []
    for y in range(ch - block + 1):
        for x in range(cw - block + 1):
            v = hist[y:y + block, x:x + block].ravel()
            v = v / (np.linalg.norm(v) + 1e-6)
            v = np.minimum(v, 0.2)
            feats.append(v / (np.linalg.norm(v) + 1e-6))
    return np.concatenate(feats)


def die_patch(contour, gray, angle_extra=0.0, size=64):
    """Uitgesneden steen, achtergrond zwart, rechtgezet volgens minAreaRect, 64x64."""
    (cx, cy), (w, h), ang = cv.minAreaRect(contour)
    side = int(max(w, h) * 1.15) + 2
    mask = np.zeros(gray.shape, np.uint8)
    cv.drawContours(mask, [contour], -1, 255, -1)
    img = cv.bitwise_and(gray, mask)
    M = cv.getRotationMatrix2D((cx, cy), ang + angle_extra, 1.0)
    M[0, 2] += side / 2 - cx
    M[1, 2] += side / 2 - cy
    patch = cv.warpAffine(img, M, (side, side))
    return cv.resize(patch, (size, size), interpolation=cv.INTER_AREA)


def hog_features(contour, gray, angle_extra=0.0):
    return hog(die_patch(contour, gray, angle_extra))


# ---------------------------------------------------------------- SVM
class TypeClassifier:
    def __init__(self, kind):
        assert kind in ('vorm', 'hog')
        self.kind = kind
        self.model = None

    @property
    def path(self):
        return os.path.join(MODEL_DIR, f'type_{self.kind}.pkl')

    def features(self, contour, gray, angle_extra=0.0):
        if self.kind == 'vorm':
            return shape_features(contour, gray)
        return hog_features(contour, gray, angle_extra)

    def fit(self, samples):
        """samples = lijst (contour, gray, type). HOG: extra gedraaide kopieën (augmentatie)."""
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        X, y = [], []
        for c, g, t in samples:
            angles = (0, 90, 180, 270) if self.kind == 'hog' else (0,)
            for a in angles:
                X.append(self.features(c, g, a))
                y.append(t)
        self.model = make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10, gamma='scale'))
        self.model.fit(np.array(X), np.array(y))
        return self

    def predict(self, contour, gray):
        return str(self.model.predict(self.features(contour, gray)[None])[0])

    def save(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(self.path, 'wb') as f:
            pickle.dump(self.model, f)

    def load(self):
        if not os.path.exists(self.path):
            raise FileNotFoundError(f'{self.path} bestaat niet: train eerst met train.py')
        with open(self.path, 'rb') as f:
            self.model = pickle.load(f)
        return self


def make_classifier(kind):
    """Geeft een functie (contour, gray) -> type of groep."""
    if kind == 'regels':
        return lambda c, g: classify_rules(c)
    clf = TypeClassifier(kind).load()
    return clf.predict


# ============================================================================
# dice_reader/read.py
# ============================================================================
PIP_METHODS = ('contour', 'blob', 'hough')
DIGIT_METHODS = ('template', 'svm', 'tesseract')


# ---------------------------------------------------------------- tekens isoleren
def side_length(contour):
    """Korte zijde van de draaiende rechthoek: onafhankelijk van de draaihoek van de steen."""
    (_, (w, h), _) = cv.minAreaRect(contour)
    return max(min(w, h), 1.0)


def symbol_mask(gray, contour, erode_frac, decor=False):
    """Masker (volledig beeld) met enkel de tekens op de steen, lokale drempel,
    polariteit = de kleinste klasse (tekens beslaan minder oppervlak dan de steen)."""
    H, W = gray.shape
    x, y, w, h = cv.boundingRect(contour)
    pad = 4
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    crop = cv.GaussianBlur(gray[y0:y1, x0:x1], (3, 3), 0)
    die = np.zeros(gray.shape, np.uint8)
    cv.drawContours(die, [contour], -1, 255, -1)
    die = die[y0:y1, x0:x1]
    side = side_length(contour)
    er = max(2, int(erode_frac * side))
    inner = cv.erode(die, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1)))
    bs = max(11, int(0.6 * side)) | 1
    dark = cv.adaptiveThreshold(crop, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, bs, 8)
    light = cv.adaptiveThreshold(crop, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, bs, -8)
    dark, light = cv.bitwise_and(dark, inner), cv.bitwise_and(light, inner)
    sym = dark if cv.countNonZero(dark) <= cv.countNonZero(light) else light
    sym = cv.morphologyEx(sym, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if decor:
        # decoratie (dunne gegraveerde lijnen) weg: opening met een kernel breder dan een
        # decoratielijn maar smaller dan een cijferstreek, daarna de cijfers terug laten groeien
        k = max(3, int(DECOR_FRAC * side)) | 1
        ker = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
        core = cv.morphologyEx(sym, cv.MORPH_OPEN, ker)
        sym = cv.bitwise_and(sym, cv.dilate(core, ker))
    full = np.zeros(gray.shape, np.uint8)
    full[y0:y1, x0:x1] = sym
    return full


def blobs_of(sym, min_area=12):
    contours, _ = cv.findContours(sym, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if cv.contourArea(c) >= min_area]


# ---------------------------------------------------------------- d6: ogen tellen
def pips_contour(gray, contour):
    """Origineel: ronde, ongeveer even grote blobs in het tekenmasker."""
    die_area = cv.contourArea(contour)
    pips = []
    for c in blobs_of(symbol_mask(gray, contour, 0.12)):
        a = cv.contourArea(c)
        if not (0.008 * die_area <= a <= 0.12 * die_area):
            continue
        peri = cv.arcLength(c, True)
        if peri == 0 or 4 * np.pi * a / (peri * peri) < 0.6:
            continue
        pips.append(a)
    if not 1 <= len(pips) <= 6 or max(pips) / min(pips) > 2.2:
        return 0
    return len(pips)


def rectify(gray, contour, size=FACE_SIZE, inner=0.92):
    """Bovenvlak van een d6 rechtzetten naar een vierkant (perspectieftransformatie)."""
    box = cv.boxPoints(cv.minAreaRect(contour)).astype(np.float32)
    dst = np.float32([[0, size], [0, 0], [size, 0], [size, size]])
    face = cv.warpPerspective(gray, cv.getPerspectiveTransform(box, dst), (size, size))
    m = int((1 - inner) / 2 * size)
    return cv.resize(face[m:size - m, m:size - m], (size, size))


def _pips_dark(face):
    _, bw = cv.threshold(face, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    return (bw == 255).mean() > 0.5


def pips_blob(gray, contour):
    face = rectify(gray, contour)
    s = face.shape[0]
    if not hasattr(cv, 'SimpleBlobDetector_Params'):
        raise RuntimeError('SimpleBlobDetector ontbreekt in deze OpenCV-versie: gebruik --ogen contour of hough')
    p = cv.SimpleBlobDetector_Params()
    p.filterByColor, p.blobColor = True, 0 if _pips_dark(face) else 255
    p.filterByArea, p.minArea, p.maxArea = True, np.pi * (0.035 * s) ** 2, np.pi * (0.13 * s) ** 2
    p.filterByCircularity, p.minCircularity = True, 0.6
    p.filterByConvexity, p.minConvexity = True, 0.8
    p.filterByInertia, p.minInertiaRatio = True, 0.4
    p.minDistBetweenBlobs = 0.08 * s
    n = len(cv.SimpleBlobDetector_create(p).detect(cv.GaussianBlur(face, (5, 5), 0)))
    return n if 1 <= n <= 6 else 0


def pips_hough(gray, contour):
    face = rectify(gray, contour)
    s = face.shape[0]
    c = cv.HoughCircles(cv.GaussianBlur(face, (5, 5), 1.5), cv.HOUGH_GRADIENT, dp=1.2,
                        minDist=0.15 * s, param1=100, param2=18,
                        minRadius=int(0.035 * s), maxRadius=int(0.13 * s))
    n = 0 if c is None else len(c[0])
    return n if 1 <= n <= 6 else 0


PIP_FUNCS = {'contour': pips_contour, 'blob': pips_blob, 'hough': pips_hough}


# ---------------------------------------------------------------- cijfers normaliseren
def normalize_symbol(sym):
    """Naar TPL_SIZE x TPL_SIZE, gecentreerd op de omschreven cirkel (draai-onafhankelijk)."""
    pts = cv.findNonZero(sym)
    if pts is None:
        return None
    (cx, cy), r = cv.minEnclosingCircle(pts)
    s = (TPL_SIZE / 2 - 2) / max(r, 3.0)
    M = np.float32([[s, 0, TPL_SIZE / 2 - cx * s], [0, s, TPL_SIZE / 2 - cy * s]])
    out = cv.warpAffine(sym, M, (TPL_SIZE, TPL_SIZE), flags=cv.INTER_AREA)
    return cv.threshold(out, 127, 255, cv.THRESH_BINARY)[1]


def rotate(img, angle):
    h, w = img.shape
    return cv.warpAffine(img, cv.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), (w, h))


def centre_symbol(gray, contour, decor=False):
    """
    Het cijfer op het bovenvlak, inclusief losse delen (2 cijfers, streepje/punt onder 6 en 9).
    Start bij het teken het dichtst bij het midden en voeg tekens toe die er vlak naast liggen
    (kleiner dan CLUSTER_GAP x steenbreedte). Randen van het vlak liggen verder en vallen weg.
    """
    sym = symbol_mask(gray, contour, 0.10, decor)
    cx, cy = centroid(contour)
    side = side_length(contour)
    blobs = [c for c in blobs_of(sym)
             if np.hypot(*(np.array(centroid(c)) - (cx, cy))) <= CENTRE_RADIUS * side]
    if not blobs:
        return None
    blobs.sort(key=lambda c: np.hypot(*(np.array(centroid(c)) - (cx, cy))))
    cluster = [blobs.pop(0)]
    grown = True
    while grown and blobs:
        grown = False
        pts = np.vstack(cluster).reshape(-1, 2).astype(np.float32)
        rest = []
        for c in blobs:
            q = c.reshape(-1, 2).astype(np.float32)
            gap = np.sqrt(((pts[:, None, :] - q[None, :, :]) ** 2).sum(-1)).min()
            if gap <= CLUSTER_GAP * side:
                cluster.append(c)
                grown = True
            else:
                rest.append(c)
        blobs = rest
    keep = np.zeros_like(sym)
    cv.drawContours(keep, cluster, -1, 255, -1)
    return normalize_symbol(keep)


def d4_symbols(gray, contour, decor=False):
    """Alle cijfers op een d4 (van boven zie je 3 zijvlakken)."""
    sym = symbol_mask(gray, contour, 0.04, decor)
    area = cv.contourArea(contour)
    blobs = [c for c in blobs_of(sym) if cv.contourArea(c) <= 0.2 * area]
    biggest = max((cv.contourArea(c) for c in blobs), default=0)
    norms = []
    for c in blobs:
        if cv.contourArea(c) < 0.4 * biggest:
            continue
        m = np.zeros_like(sym)
        cv.drawContours(m, [c], -1, 255, -1)
        n = normalize_symbol(m)
        if n is not None:
            norms.append(n)
    return norms


def symbols_for_learning(gray, contour, is_d4, decor=False):
    if is_d4:
        return d4_symbols(gray, contour, decor)
    return [s for s in [centre_symbol(gray, contour, decor)] if s is not None]


# ---------------------------------------------------------------- templates
def blur_f(im):
    return cv.GaussianBlur(im, (7, 7), 0).astype(np.float32)


def load_templates():
    general, d4 = [], []
    if os.path.isdir(TEMPLATE_DIR):
        for f in sorted(os.listdir(TEMPLATE_DIR)):
            if not f.lower().endswith('.png'):
                continue
            img = cv.imread(os.path.join(TEMPLATE_DIR, f), cv.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv.resize(img, (TPL_SIZE, TPL_SIZE))
            parts = f[:-4].split('_')
            if f.startswith(D4_PREFIX):
                d4.append((parts[1], img))
            else:
                general.append((parts[0], img))
    return general, d4


def save_template(norm, value, d4):
    os.makedirs(TEMPLATE_DIR, exist_ok=True)
    prefix = D4_PREFIX if d4 else ''
    n = len([f for f in os.listdir(TEMPLATE_DIR) if f.startswith(f'{prefix}{value}_')])
    path = os.path.join(TEMPLATE_DIR, f'{prefix}{value}_{n + 1}.png')
    cv.imwrite(path, norm)
    return path


def _zn(stack):
    """Elk beeld: gemiddelde 0 en norm 1 (dan is het inproduct = TM_CCOEFF_NORMED)."""
    flat = stack.reshape(len(stack), -1).astype(np.float32)
    flat -= flat.mean(1, keepdims=True)
    return flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-6)


def match_template(norm, pool):
    """
    Draai-onafhankelijk template matching. Het teken wordt gedraaid (grof per COARSE_STEP
    graden, daarna fijn rond de beste hoeken) en vergeleken met alle templates tegelijk:
    voor even grote beelden is TM_CCOEFF_NORMED gelijk aan de correlatie, dus één
    matrixvermenigvuldiging in plaats van duizenden matchTemplate-oproepen.
    pool = lijst (waarde, geblurde template). Geeft (waarde, score, marge t.o.v. andere waarde).
    """
    if norm is None or not pool:
        return None, 0.0, 0.0
    values = np.array([v for v, _ in pool])
    T = _zn(np.stack([t for _, t in pool]))

    def scores(angles):
        R = _zn(np.stack([blur_f(rotate(norm, a)) for a in angles]))
        return R @ T.T                                   # (hoeken x templates)

    coarse = list(range(0, 360, COARSE_STEP))
    S = scores(coarse)
    best_angles = {coarse[i] for i in np.argsort(S.max(1))[-3:]}
    fine = sorted({a + d for a in best_angles for d in range(-COARSE_STEP + FINE_STEP, COARSE_STEP, FINE_STEP) if d})
    per_tpl = np.maximum(S.max(0), scores(fine).max(0))
    best = {}
    for v, sc in zip(values, per_tpl):
        best[v] = max(best.get(v, -1.0), float(sc))
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
    value, score = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else -1.0
    return value, score, score - second


# ---------------------------------------------------------------- HOG + SVM op cijfers
# (hog(): zie hierboven)


class DigitSVM:
    """Leert de cijfers uit de templates-map, met gedraaide kopieën (draai-onafhankelijk)."""
    path = os.path.join(MODEL_DIR, 'cijfers_svm.pkl')

    def fit(self, templates, step=15):
        from sklearn.svm import SVC
        X, y = [], []
        for value, img in templates:
            for a in range(0, 360, step):
                X.append(hog(rotate(img, a)))
                y.append(value)
        from sklearn.calibration import CalibratedClassifierCV
        # gekalibreerde SVM: geeft kansen, zodat we een zekerheidsmarge kunnen eisen
        self.model = CalibratedClassifierCV(SVC(kernel='rbf', C=10, gamma='scale'),
                                            ensemble=False, cv=3).fit(np.array(X), y)
        return self

    def save(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(self.path, 'wb') as f:
            pickle.dump(self.model, f)

    def load(self):
        if not os.path.exists(self.path):
            raise FileNotFoundError(f'{self.path} bestaat niet: train eerst met train.py --cijfers')
        with open(self.path, 'rb') as f:
            self.model = pickle.load(f)
        return self

    def predict(self, norm, allowed):
        if norm is None:
            return None, 0.0, 0.0
        p = self.model.predict_proba(hog(norm)[None])[0]
        ranked = sorted(((c, pr) for c, pr in zip(self.model.classes_, p) if c in allowed),
                        key=lambda kv: kv[1], reverse=True)
        if not ranked:
            return None, 0.0, 0.0
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        return ranked[0][0], ranked[0][1], ranked[0][1] - second


# ---------------------------------------------------------------- Tesseract
def tesseract_read(norm, allowed, step=30):
    """Tesseract (pytesseract + tesseract-programma vereist). Probeert meerdere draaihoeken."""
    import pytesseract
    if norm is None:
        return None, 0.0, 0.0
    best = {}
    for a in range(0, 360, step):
        img = cv.copyMakeBorder(255 - rotate(norm, a), 20, 20, 20, 20, cv.BORDER_CONSTANT, value=255)
        d = pytesseract.image_to_data(img, config='--psm 8 -c tessedit_char_whitelist=0123456789',
                                      output_type=pytesseract.Output.DICT)
        for txt, conf in zip(d['text'], d['conf']):
            txt = txt.strip()
            if txt in allowed and float(conf) / 100 > best.get(txt, 0):
                best[txt] = float(conf) / 100
    if not best:
        return None, 0.0, 0.0
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    return ranked[0][0], ranked[0][1], ranked[0][1] - second


# ---------------------------------------------------------------- één steen lezen
def candidate_types(type_or_group):
    return GROUPS.get(type_or_group, [type_or_group])


def resolve_type(types, label):
    """Groep -> type op basis van het gelezen cijfer (bv. 17 kan enkel een d20 zijn)."""
    fitting = [t for t in types if label in VALID[t]]
    if not fitting:
        return types[0], None
    if set(types) == {'d8', 'd20'}:
        return ('d8' if 'd8' in fitting else 'd20'), label      # 1-8: d8 waarschijnlijker? zie readme
    if set(types) == {'d10', 'd%'}:
        return ('d%' if len(label) == 2 else 'd10'), label
    return fitting[0], label


class Reader:
    def __init__(self, ogen='contour', cijfers='template', decor=False):
        self.ogen, self.cijfers, self.decor = ogen, cijfers, decor
        self.reload()
        self.svm = DigitSVM().load() if cijfers == 'svm' else None

    def reload(self):
        general, d4 = load_templates()
        self.general = [(v, blur_f(t)) for v, t in general]
        self.d4 = [(v, blur_f(t)) for v, t in d4]

    def _digit(self, norm, allowed, pool=None):
        if self.cijfers == 'svm':
            return self.svm.predict(norm, allowed)
        if self.cijfers == 'tesseract':
            return tesseract_read(norm, allowed)
        pool = self.general if pool is None else pool
        return match_template(norm, [(v, t) for v, t in pool if v in allowed])

    def read(self, gray, contour, type_or_group):
        """Geeft (type, label of None)."""
        types = candidate_types(type_or_group)

        if 'd6' in types:
            n = PIP_FUNCS[self.ogen](gray, contour)
            if n:
                return 'd6', str(n)
            # d6 met cijfers in plaats van ogen: gewoon verder als cijfer

        if 'd4' in types:
            votes = Counter()
            norms = d4_symbols(gray, contour, self.decor)
            for n in norms:
                v, score, _ = self._digit(n, set(VALID['d4']), self.d4)
                if v is not None and score >= MIN_SCORE:
                    votes[v] += 1
            if votes:
                v, k = votes.most_common(1)[0]
                if k >= 2 or len(norms) == 1:
                    return 'd4', v
            return 'd4', None

        allowed = set().union(*(VALID[t] for t in types))
        v, score, margin = self._digit(centre_symbol(gray, contour, self.decor), allowed)
        if v is None or score < MIN_SCORE or margin < MIN_MARGIN:
            return types[0] if len(types) == 1 else type_or_group, None
        return resolve_type(types, v)


# ============================================================================
# dice_reader/labels.py
# ============================================================================
def parse_dice(text):
    dice = []
    for item in text.split():
        tv, _, pos = item.partition('@')
        t, _, v = tv.partition(':')
        xy = tuple(float(p) for p in pos.split(',')) if pos else None
        dice.append({'type': t, 'label': v, 'xy': xy})
    return dice


def format_dice(dice):
    return ' '.join(f"{d['type']}:{d['label']}@{d['xy'][0]:.0f},{d['xy'][1]:.0f}" for d in dice)


def load_labels(folder):
    path = os.path.join(folder, 'labels.csv')
    if not os.path.exists(path):
        return {}
    with open(path, newline='', encoding='utf-8') as f:
        return {r['bestand']: parse_dice(r['stenen']) for r in csv.DictReader(f, delimiter=';')}


def save_labels(folder, labels):
    with open(os.path.join(folder, 'labels.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, delimiter=';')
        w.writerow(['bestand', 'stenen'])
        for name in sorted(labels):
            w.writerow([name, format_dice(labels[name])])


def list_images(folder):
    return sorted(f for f in os.listdir(folder)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png')) and not f.startswith('achtergrond'))


def load_background(folder):
    import cv2 as cv
    for name in ('achtergrond.png', 'achtergrond.jpg'):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            return cv.imread(p)
    return None


def match_dice(gt, results, max_dist):
    """Koppel gelabelde stenen aan gevonden stenen (dichtste eerst). Geeft lijst (gt, result|None)
    en de lijst gevonden stenen zonder label (valse detecties)."""
    pairs = sorted(((((g['xy'][0] - r.center[0]) ** 2 + (g['xy'][1] - r.center[1]) ** 2) ** 0.5, i, j)
                    for i, g in enumerate(gt) for j, r in enumerate(results)), key=lambda p: p[0])
    used_g, used_r, match = set(), set(), {}
    for d, i, j in pairs:
        if d > max_dist or i in used_g or j in used_r:
            continue
        used_g.add(i)
        used_r.add(j)
        match[i] = results[j]
    return [(g, match.get(i)) for i, g in enumerate(gt)], [r for j, r in enumerate(results) if j not in used_r]


# ============================================================================
# dice_reader/pipeline.py
# ============================================================================
@dataclass
class DieResult:
    contour: np.ndarray
    center: tuple
    type: str | None
    label: str | None


class Pipeline:
    def __init__(self, settings):
        self.s = settings
        self.classify = make_classifier(settings.type)
        self.reader = Reader(settings.ogen, settings.cijfers, settings.decor)

    def analyse(self, frame, background=None):
        """Geeft (lijst DieResult, masker, verwerkingstijd in ms)."""
        t0 = time.perf_counter()
        contours, mask = detect(frame, background, self.s)
        gray = to_gray(frame, self.s.clahe)
        results = []
        for c in contours:
            group = self.classify(c, gray)
            t, label = self.reader.read(gray, c, group)
            results.append(DieResult(c, centroid(c), t, label))
        return results, mask, (time.perf_counter() - t0) * 1000


# ============================================================================
# train.py
# ============================================================================
MAX_PER_VALUE = 10  # templates per waarde (meer = robuuster, iets trager)


def matched_dice(folder, s, max_dist):
    """Levert (gray, contour, gt) voor elke gelabelde steen die ook gevonden werd."""
    labels = load_labels(folder)
    bg = prepare_background(load_background(folder))
    for name in list_images(folder):
        if name not in labels:
            continue
        frame = cv.imread(os.path.join(folder, name))
        contours, _ = detect(frame, bg, s)
        gray = to_gray(frame, s.clahe)

        class R:  # klein object met .center zoals DieResult
            def __init__(self, c):
                self.c, self.center = c, centroid(c)
        pairs, _ = match_dice(labels[name], [R(c) for c in contours], max_dist)
        for gt, r in pairs:
            if r is not None:
                yield gray, r.c, gt


def learn_templates(folder, s, max_dist, reset):
    if reset and os.path.isdir(TEMPLATE_DIR):
        shutil.rmtree(TEMPLATE_DIR)
    count = Counter(f'{"d4_" if f.startswith("d4_") else ""}{f.split("_")[-2]}'
                    for f in (os.listdir(TEMPLATE_DIR) if os.path.isdir(TEMPLATE_DIR) else []))
    saved = 0
    for gray, c, gt in matched_dice(folder, s, max_dist):
        if gt['type'] == 'd6':
            continue                                  # ogen worden geteld, niet geleerd
        is_d4 = gt['type'] == 'd4'
        key = f'{"d4_" if is_d4 else ""}{gt["label"]}'
        if count[key] >= MAX_PER_VALUE:
            continue
        syms = symbols_for_learning(gray, c, is_d4, s.decor)
        if is_d4:
            # enkel de cijfers die op de bovenste waarde lijken zijn zeker juist: neem de 3 grootste
            syms = syms[:3]
        for n in syms:
            save_template(n, gt['label'], is_d4)
            saved += 1
        count[key] += 1
    print(f'{saved} templates opgeslagen in {TEMPLATE_DIR}')


def train_types(folder, s, max_dist):
    samples = [(c, g, gt['type']) for g, c, gt in matched_dice(folder, s, max_dist)]
    print(f'{len(samples)} stenen om op te trainen: {dict(Counter(t for _, _, t in samples))}')
    for kind in ('vorm', 'hog'):
        clf = TypeClassifier(kind).fit(samples)
        clf.save()
        print(f'type-SVM ({kind}) opgeslagen: {clf.path}')


def train_digits():
    general, _ = load_templates()
    if not general:
        raise SystemExit('Geen templates: eerst --templates of leer cijfers live met de l-toets.')
    m = DigitSVM().fit(general)
    m.save()
    print(f'cijfer-SVM getraind op {len(general)} templates: {m.path}')


def main_train(argv):
    ap = argparse.ArgumentParser(prog='dnd_dice_alles.py train')
    ap.add_argument('folder')
    ap.add_argument('--templates', action='store_true')
    ap.add_argument('--type', action='store_true')
    ap.add_argument('--cijfers', action='store_true')
    ap.add_argument('--alles', action='store_true')
    ap.add_argument('--opnieuw', action='store_true', help='bestaande templates eerst wissen')
    ap.add_argument('--seg', default='achtergrond')
    ap.add_argument('--decor', action='store_true', help='decoratiefilter (ook bij evaluate/app gebruiken!)')
    ap.add_argument('--max-afstand', type=float, default=40, help='px tussen label en gevonden steen')
    a = ap.parse_args(argv)
    s = Settings(seg=a.seg, decor=a.decor)
    if a.templates or a.alles:
        learn_templates(a.folder, s, a.max_afstand, a.opnieuw)
    if a.type or a.alles:
        train_types(a.folder, s, a.max_afstand)
    if a.cijfers or a.alles:
        train_digits()


# ============================================================================
# evaluate.py
# ============================================================================
SIX_NINE = {('6', '9'), ('9', '6'), ('66', '99'), ('99', '66')}


def evaluate(folder, s, max_dist, labels, frames, bg):
    pipe = Pipeline(s)
    st = Counter()
    conf = defaultdict(Counter)                    # conf[echt][voorspeld]
    per_type = defaultdict(Counter)
    times = []
    for name in labels:
        gt = labels[name]
        results, _, ms = pipe.analyse(frames[name], bg)
        times.append(ms)
        pairs, false_pos = match_dice(gt, results, max_dist)
        st['gt'] += len(gt)
        st['gevonden'] += len(results)
        st['vals'] += len(false_pos)
        all_ok = not false_pos
        for g, r in pairs:
            pt = per_type[g['type']]
            pt['n'] += 1
            if r is None:
                conf[g['type']]['gemist'] += 1
                all_ok = False
                continue
            st['match'] += 1
            pt['gevonden'] += 1
            conf[g['type']][r.type if r.type in DIE_TYPES else (r.type or '?')] += 1
            if r.type == g['type']:
                st['type_ok'] += 1
            if r.label is None:
                pt['onleesbaar'] += 1
            elif r.label == g['label']:
                pt['waarde_ok'] += 1
                st['waarde_ok'] += 1
            elif (g['label'], r.label) in SIX_NINE:
                st['zes_negen'] += 1
            if r.label != g['label'] or r.type != g['type']:
                all_ok = False
        st['worpen'] += 1
        st['worp_ok'] += all_ok
        gt_total = compute_total([(g['type'], g['label']) for g in gt], s.zero_is_ten)[0]
        pr_total = compute_total([(r.type, r.label) for r in results], s.zero_is_ten)[0]
        st['totaal_ok'] += gt_total == pr_total
    n = st['worpen']
    row = {
        'instelling': s.label(),
        'detectie_precision': st['match'] / max(st['gevonden'], 1),
        'detectie_recall': st['match'] / max(st['gt'], 1),
        'type_accuracy': st['type_ok'] / max(st['match'], 1),
        'waarde_accuracy': st['waarde_ok'] / max(st['match'], 1),
        '6/9_fouten': st['zes_negen'],
        'worp_juist': st['worp_ok'] / n,
        'totaal_juist': st['totaal_ok'] / n,
        'ms_per_beeld': sum(times) / len(times),
    }
    return row, conf, per_type


def fmt(v):
    return f'{v:.3f}' if isinstance(v, float) else str(v)


def md_table(rows, cols):
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    out += ['| ' + ' | '.join(fmt(r[c]) for c in cols) + ' |' for r in rows]
    return '\n'.join(out)


def conf_table(conf):
    pred_cols = DIE_TYPES + sorted({p for c in conf.values() for p in c} - set(DIE_TYPES))
    rows = [{'echt \\ voorspeld': t, **{p: conf[t][p] for p in pred_cols}} for t in DIE_TYPES if t in conf]
    return md_table(rows, ['echt \\ voorspeld'] + pred_cols)


def type_table(per_type):
    rows = []
    for t in DIE_TYPES:
        if t not in per_type:
            continue
        p = per_type[t]
        rows.append({'type': t, 'aantal': p['n'], 'gevonden': p['gevonden'] / p['n'],
                     'waarde_juist': p['waarde_ok'] / max(p['gevonden'], 1),
                     'onleesbaar': p['onleesbaar'] / max(p['gevonden'], 1)})
    return md_table(rows, ['type', 'aantal', 'gevonden', 'waarde_juist', 'onleesbaar'])


def variants(base, args):
    """Basisinstelling + per stap elk alternatief (de rest gelijk), tenzij --enkel."""
    out = [base]
    if args.enkel:
        return out
    steps = [('seg', SEG_METHODS), ('split', (True, False)), ('type', TYPE_METHODS),
             ('ogen', PIP_METHODS), ('cijfers', DIGIT_METHODS)]
    for field, options in steps:
        if args.stappen and field not in args.stappen:
            continue
        for o in options:
            if o != getattr(base, field):
                out.append(replace(base, **{field: o}))
    return out


def main_evaluate(argv):
    ap = argparse.ArgumentParser(prog='dnd_dice_alles.py evaluate')
    ap.add_argument('folder')
    ap.add_argument('--seg', default='achtergrond', choices=SEG_METHODS)
    ap.add_argument('--geen-split', action='store_true')
    ap.add_argument('--decor', action='store_true', help='decoratiefilter aan in de basisinstelling')
    ap.add_argument('--type', default='regels', choices=TYPE_METHODS)
    ap.add_argument('--ogen', default='contour', choices=PIP_METHODS)
    ap.add_argument('--cijfers', default='template', choices=DIGIT_METHODS)
    ap.add_argument('--enkel', action='store_true', help='enkel de basisinstelling')
    ap.add_argument('--stappen', nargs='+', help='enkel deze stappen variëren: seg split decor type ogen cijfers')
    ap.add_argument('--max-afstand', type=float, default=40)
    a = ap.parse_args(argv)

    base = Settings(seg=a.seg, split=not a.geen_split, decor=a.decor, type=a.type, ogen=a.ogen, cijfers=a.cijfers)
    labels = load_labels(a.folder)
    names = [n for n in list_images(a.folder) if n in labels]
    labels = {n: labels[n] for n in names}
    frames = {n: cv.imread(os.path.join(a.folder, n)) for n in names}
    bg = prepare_background(load_background(a.folder))
    print(f'{len(names)} gelabelde worpen, {sum(len(v) for v in labels.values())} stenen\n')

    rows, report = [], []
    for s in variants(base, a):
        try:
            row, conf, per_type = evaluate(a.folder, s, a.max_afstand, labels, frames, bg)
        except (FileNotFoundError, ImportError, RuntimeError) as e:
            print(f'overgeslagen: {s.label()} ({e})')
            continue
        rows.append(row)
        print(md_table([row], list(row)), '\n')
        report += [f'### {s.label()}', '', md_table([row], list(row)), '',
                   '**Confusion matrix type**', '', conf_table(conf), '',
                   '**Per type**', '', type_table(per_type), '']

    cols = list(rows[0])
    summary = md_table(rows, cols)
    print('Samenvatting\n' + summary)
    with open(os.path.join(a.folder, 'resultaten.md'), 'w', encoding='utf-8') as f:
        f.write(f'# Resultaten op {a.folder}\n\n## Samenvatting\n\n{summary}\n\n## Details\n\n')
        f.write('\n'.join(report))
    with open(os.path.join(a.folder, 'resultaten.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter=';')
        w.writeheader()
        w.writerows(rows)
    print(f"\nOpgeslagen: {os.path.join(a.folder, 'resultaten.md')} en resultaten.csv")


# ============================================================================
# tools/synthetisch.py
# ============================================================================
PIPS = {1: [(1, 1)], 2: [(0, 0), (2, 2)], 3: [(0, 0), (1, 1), (2, 2)],
        4: [(0, 0), (2, 0), (0, 2), (2, 2)], 5: [(0, 0), (2, 0), (1, 1), (0, 2), (2, 2)],
        6: [(0, 0), (2, 0), (0, 1), (2, 1), (0, 2), (2, 2)]}
STYLES = [((235, 235, 235), (25, 25, 25)), ((40, 40, 185), (245, 245, 245)),
          ((30, 30, 30), (240, 240, 240)), ((160, 90, 30), (250, 250, 250)),
          ((60, 150, 60), (250, 250, 250)), ((120, 50, 120), (240, 240, 240))]
SCALE = {'d4': 0.95, 'd6': 0.62, 'd8': 0.72, 'd10': 0.78, 'd%': 0.78, 'd12': 0.82, 'd20': 0.92}


def regular(n, R, phase=0.0):
    a = phase + np.arange(n) * 2 * np.pi / n
    return np.stack([R * np.sin(a), -R * np.cos(a)], 1)


def outline(t, R):
    if t == 'd4':
        return regular(3, R), None
    if t == 'd6':
        return regular(4, R, np.pi / 4), None
    if t in ('d8', 'd20'):
        hexa = regular(6, R)
        inner = regular(3, R * (0.98 if t == 'd8' else 0.62))
        return hexa, inner
    if t in ('d10', 'd%'):
        poly = np.array([(0, -0.85), (0.62, -0.18), (0.48, 0.6), (-0.48, 0.6), (-0.62, -0.18)]) * R
        kite = np.array([(0, -0.85), (0.42, 0.05), (0, 0.6), (-0.42, 0.05)]) * R
        return poly, kite
    if t == 'd12':
        return regular(10, R), regular(5, R * 0.62)
    raise ValueError(t)


def put_centered(img, text, c, scale, color, thick, angle=0.0, underline=False):
    font = cv.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv.getTextSize(text, font, scale, thick)
    S = int(max(tw, th) * 2.2) + 4
    tile = np.zeros((S, S), np.uint8)
    org = ((S - tw) // 2, (S + th) // 2)
    cv.putText(tile, text, org, font, scale, 255, thick, cv.LINE_AA)
    if underline:
        y = org[1] + max(3, th // 4)
        cv.line(tile, (org[0], y), (org[0] + tw, y), 255, thick)
    tile = cv.warpAffine(tile, cv.getRotationMatrix2D((S / 2, S / 2), angle, 1), (S, S))
    x0, y0 = int(c[0] - S / 2), int(c[1] - S / 2)
    roi = img[y0:y0 + S, x0:x0 + S]
    a = (tile[:roi.shape[0], :roi.shape[1]].astype(np.float32) / 255)[..., None]
    roi[:] = (roi * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)


def draw_die(t, value, size, style, rng, decor=False):
    """Steen op eigen tegel (BGR + alpha), cijfers rechtop; de tegel wordt daarna gedraaid."""
    body, ink = style
    R = size * SCALE[t]
    S = int(R * 2.6)
    c = np.array([S / 2, S / 2])
    img = np.zeros((S, S, 3), np.uint8)
    alpha = np.zeros((S, S), np.uint8)
    poly, inner = outline(t, R)
    pts = (poly + c).astype(np.int32)
    cv.fillPoly(img, [pts], body, cv.LINE_AA)
    cv.fillPoly(alpha, [pts], 255, cv.LINE_AA)
    if inner is not None:                    # randen van het bovenvlak: iets lichter vlak
        light = tuple(int(min(255, b * 1.12 + 8)) for b in body)
        cv.fillPoly(img, [(inner + c).astype(np.int32)], light, cv.LINE_AA)
    if decor:                                # dunne 'barsten' zoals op gegraveerde metalen stenen
        for _ in range(int(rng.integers(3, 6))):
            p0 = c + rng.uniform(-0.8, 0.8, 2) * R
            pts = [p0]
            for _ in range(4):
                pts.append(pts[-1] + rng.uniform(-0.35, 0.35, 2) * R)
            pts = np.array(pts)
            pts = c + (pts - c) * np.minimum(1, 0.85 * R / (np.linalg.norm(pts - c, axis=1, keepdims=True) + 1e-6))
            cv.polylines(img, [pts.astype(np.int32)], False, ink, 1, cv.LINE_AA)
    if t == 'd6':
        step, pr = size * 0.62 * 1.41 / 4, max(2, int(size * 0.075))
        half = size * 0.62 * 1.41 / 2
        for gx, gy in PIPS[int(value)]:
            cv.circle(img, (int(c[0] - half + step * (gx + 1)), int(c[1] - half + step * (gy + 1))),
                      pr, ink, -1, cv.LINE_AA)
    elif t == 'd4':
        others = [v for v in VALID['d4'] if v != value]
        for k in range(3):                    # bovenste waarde 3x bij de top (midden)
            ang = 180 + 120 * k
            pos = c + R * 0.30 * np.array([np.sin(np.radians(ang + 60)), -np.cos(np.radians(ang + 60))])
            put_centered(img, value, pos, size / 95, ink, 2, angle=-(ang + 60) + 180)
            vpos = c + R * 0.62 * np.array([np.sin(np.radians(120 * k)), -np.cos(np.radians(120 * k))])
            put_centered(img, others[k], vpos, size / 130, ink, 2, angle=-120 * k)
    else:
        two = len(value) == 2
        put_centered(img, value, c, size / (75 if two else 58), ink, 2 if two else 3,
                     underline=value in ('6', '9'))
    return img, alpha


def make_background(rng, w, h):
    felt = np.array([(40, 90, 40), (60, 50, 110), (70, 70, 70), (110, 60, 40)][rng.integers(4)], np.float32)
    gx = np.linspace(rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.2), w)[None, :, None]
    gy = np.linspace(rng.uniform(0.8, 1.0), rng.uniform(1.0, 1.1), h)[:, None, None]
    return felt, gx * gy


def render_scene(rng, felt, light, w, h, n_dice, decor=False):
    canvas = np.ones((h, w, 3), np.float32) * felt + rng.normal(0, 6, (h, w, 1))
    size = 80
    style = ((40, 150, 190), (25, 30, 35)) if decor else STYLES[rng.integers(len(STYLES))]  # goud
    types = list(rng.choice(['d4', 'd6', 'd8', 'd10', 'd12', 'd20'], n_dice))
    if n_dice and rng.random() < 0.35:
        types[-1] = 'd%'
        if 'd10' not in types:
            types[0] = 'd10'
    dice, placed = [], []
    for t in types:
        value = str(rng.choice(VALID[t]))
        tile, alpha = draw_die(t, value, size, style, rng, decor)
        M = cv.getRotationMatrix2D((tile.shape[1] / 2, tile.shape[0] / 2), rng.uniform(0, 360), 1)
        tile = cv.warpAffine(tile, M, tile.shape[:2][::-1])
        alpha = cv.warpAffine(alpha, M, tile.shape[:2][::-1])
        R = size * SCALE[t]
        S = tile.shape[0]
        for _ in range(300):
            if placed and rng.random() < 0.25:          # tegen een andere steen aan leggen
                px, py, pR = placed[rng.integers(len(placed))]
                a = rng.uniform(0, 2 * np.pi)
                cx, cy = px + (pR + R) * 0.86 * np.cos(a), py + (pR + R) * 0.86 * np.sin(a)
                ok = all(np.hypot(cx - qx, cy - qy) > (qR + R) * 0.85 for qx, qy, qR in placed)
            else:
                cx, cy = rng.uniform(S / 2 + 5, w - S / 2 - 5), rng.uniform(S / 2 + 5, h - S / 2 - 5)
                ok = all(np.hypot(cx - qx, cy - qy) > (qR + R) * 1.3 for qx, qy, qR in placed)
            if ok and S / 2 < cx < w - S / 2 and S / 2 < cy < h - S / 2:
                break
        else:
            continue
        x0, y0 = int(cx - S / 2), int(cy - S / 2)
        sh = cv.GaussianBlur(alpha, (0, 0), size / 12).astype(np.float32)[..., None] / 255 * 0.4
        canvas[y0 + 5:y0 + 5 + S, x0 + 5:x0 + 5 + S] *= 1 - sh[:min(S, h - y0 - 5), :min(S, w - x0 - 5)]
        a = alpha.astype(np.float32)[..., None] / 255
        roi = canvas[y0:y0 + S, x0:x0 + S]
        roi[:] = roi * (1 - a) + tile * a
        placed.append((cx, cy, R))
        dice.append({'type': t, 'label': value, 'xy': (cx, cy)})
    img = canvas * light + rng.normal(0, 4, canvas.shape)
    return cv.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0), dice


def main_synthetisch(argv):
    ap = argparse.ArgumentParser(prog='dnd_dice_alles.py synth')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--decor', action='store_true', help='goudkleurige stenen met barstlijnen')
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    w, h = 1000, 750
    os.makedirs(a.out, exist_ok=True)
    felt, light = make_background(rng, w, h)
    bg, _ = render_scene(rng, felt, light, w, h, 0)
    cv.imwrite(os.path.join(a.out, 'achtergrond.png'), bg)
    labels = {}
    for i in range(a.n):
        img, dice = render_scene(rng, felt, light, w, h, int(rng.integers(2, 7)), a.decor)
        name = f'worp_{i:03d}.png'
        cv.imwrite(os.path.join(a.out, name), img)
        labels[name] = dice
    save_labels(a.out, labels)
    print(f'{a.n} worpen + achtergrond.png + labels.csv in {a.out}')


# ============================================================================
# live camera-app (oorspronkelijke code van [collega], aangepast aan de pipeline)
# ============================================================================
WIN = 'DnD dice reader (q stop, b achtergrond, l leer, r opnieuw, f foto voor dataset)'


def open_camera(index, width, height, fixed_exposure):
    cap = cv.VideoCapture(index, cv.CAP_DSHOW)            # DirectShow: sneller op Windows
    if not cap.isOpened():
        cap = cv.VideoCapture(index)
    if cap.isOpened():
        cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
        if fixed_exposure:
            # automatische belichting uit, anders klopt de achtergrondfoto niet meer
            # (0.25 = manueel bij DirectShow/V4L; werkt niet bij elke camera)
            cap.set(cv.CAP_PROP_AUTO_EXPOSURE, 0.25)
            cap.set(cv.CAP_PROP_AUTO_WB, 0)
    return cap


def match_to_ref(centers, ref, tol=LAYOUT_TOL):
    """Index in 'centers' voor elke ref-positie, of None als de ligging veranderd is."""
    if ref is None or len(centers) != len(ref):
        return None
    idx, used = [], set()
    for rx, ry in ref:
        best, bd = None, tol + 1
        for i, (cx, cy) in enumerate(centers):
            d = np.hypot(cx - rx, cy - ry)
            if i not in used and d < bd:
                best, bd = i, d
        if best is None or bd > tol:
            return None
        used.add(best)
        idx.append(best)
    return idx


def log_throw(dice, total, unreadable):
    new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, 'a', newline='') as f:
        w = csv.writer(f, delimiter=';')
        if new:
            w.writerow(['tijd', 'stenen', 'totaal', 'onleesbaar'])
        w.writerow([time.strftime('%Y-%m-%d %H:%M:%S'),
                    ' '.join(f'{t or "?"}:{l or "?"}' for t, l in dice), total, unreadable])


class Analyser:
    """Wacht tot alle stenen 'wait' seconden stil liggen, leest ze om de SAMPLE_EVERY s
    en neemt per steen de meerderheid over alle leesrondes."""

    def __init__(self, settings, wait=3.0, log=True):
        self.s = settings
        self.classify = make_classifier(settings.type)
        self.reader = Reader(settings.ogen, settings.cijfers, settings.decor)
        self.wait, self.log = wait, log
        self.background = None
        self.reset()

    def reset(self):
        self.ref, self.t0, self.samples, self.last_read, self.done = None, None, [], 0.0, None

    def set_background(self, frame):
        self.background = prepare_background(frame)
        self.reset()

    def read_die(self, gray, contour):
        return self.reader.read(gray, contour, self.classify(contour, gray))

    def process(self, frame, now):
        dice, mask = detect(frame, self.background, self.s)
        gray = to_gray(frame, self.s.clahe)
        centers = [centroid(c) for c in dice]
        out = frame.copy()
        if not dice:
            self.reset()
            _text(out, 'Leg de dobbelstenen in beeld', (10, 30), 0.8, (255, 255, 255))
            return out, mask

        if self.done is not None:                       # klaar: wacht tot er iets verandert
            d_centers, result, total, bad, detail = self.done
            idx = match_to_ref(centers, d_centers)
            if idx is None:
                self.reset()
            else:
                for k, i in enumerate(idx):
                    _draw_die(out, dice[i], result[k])
                _result(out, total, bad, detail)
                return out, mask

        idx = match_to_ref(centers, self.ref)
        if idx is None:                                 # nieuwe ligging: timer opnieuw
            self.ref, self.t0, self.samples, self.last_read = centers, now, [], 0.0
            idx = list(range(len(dice)))
        if now - self.last_read >= SAMPLE_EVERY:
            self.last_read = now
            self.samples.append([self.read_die(gray, dice[i]) for i in idx])

        elapsed = now - self.t0
        live = self.samples[-1] if self.samples else [(None, None)] * len(idx)
        for k, i in enumerate(idx):
            _draw_die(out, dice[i], live[k])
        _countdown(out, elapsed, self.wait)

        if elapsed >= self.wait and self.samples:
            result = []
            for k in range(len(idx)):                   # meerderheid over alle leesrondes
                votes = Counter(smp[k] for smp in self.samples)
                (t, l), n = votes.most_common(1)[0]
                result.append((t, l) if n >= max(2, 0.5 * len(self.samples)) else (t, None))
            total, bad, detail = compute_total(result, self.s.zero_is_ten)
            self.done = (self.ref, result, total, bad, detail)
            if self.log:
                log_throw(result, total, bad)
            print(f'Worp: {detail or "-"}  totaal = {total}' + (f'  ({bad} onleesbaar)' if bad else ''))
        return out, mask


def _text(img, text, org, scale, color, thick=2):
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def _draw_die(out, contour, tl):
    t, l = tl
    color = (0, 255, 0) if l else (0, 165, 255)
    cv.drawContours(out, [contour], -1, color, 2)
    cx, cy = centroid(contour)
    _text(out, l or '?', (int(cx) - 14, int(cy) + 12), 1.1, color)
    _text(out, t or '?', (int(cx) - 14, int(cy) + 34), 0.5, color, 1)


def _countdown(out, elapsed, wait):
    w = out.shape[1]
    cv.rectangle(out, (0, 0), (w, 12), (40, 40, 40), -1)
    cv.rectangle(out, (0, 0), (int(w * min(1.0, elapsed / wait)), 12), (0, 200, 255), -1)
    _text(out, f'Meten over {max(0.0, wait - elapsed):.1f} s  (niet bewegen)', (10, 40), 0.7, (255, 255, 255))


def _result(out, total, bad, detail):
    h = out.shape[0]
    _text(out, f'TOTAAL: {total}', (10, h - 50), 1.6, (0, 255, 255), 3)
    _text(out, detail + (f'   ({bad} onleesbaar)' if bad else ''), (10, h - 15), 0.6, (255, 255, 255))


def learn_from_frame(an, frame):
    """l-toets: leer het cijfer van de steen het dichtst bij het midden van het beeld."""
    dice, _ = detect(frame, an.background, an.s)
    if not dice:
        print('Geen dobbelsteen gevonden.')
        return
    gray = to_gray(frame, an.s.clahe)
    h, w = frame.shape[:2]
    c = min(dice, key=lambda c: np.hypot(centroid(c)[0] - w / 2, centroid(c)[1] - h / 2))
    group = an.classify(c, gray)
    if group == 'd6' and PIP_FUNCS[an.s.ogen](gray, c):
        print('Dit is een d6 met ogen: die hoef je niet te leren.')
        return
    is_d4 = group == 'd4'
    if not is_d4 and input(f'Herkend als {group}. Is het een d4? (j/N) ').strip().lower() == 'j':
        is_d4 = True
    norms = symbols_for_learning(gray, c, is_d4, an.s.decor)
    if not norms:
        print('Geen cijfer gevonden op deze steen.')
        return
    value = input('Welke waarde ligt boven op de steen in het midden? (bv. 17, 00, 30, 0) ').strip()
    if value:
        for n in norms:
            save_template(n, value, is_d4)
        an.reader.reload()
        print(f'Geleerd: {value} ({len(norms)} template(s)).')
        an.reset()


def main_live(argv):
    ap = argparse.ArgumentParser(prog='dnd_dice_alles.py live', description='Live met een USB-camera van bovenaf.')
    ap.add_argument('--camera', type=int, default=0, help='index van de USB-camera (0, 1, 2 ...)')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--wacht', type=float, default=3.0, help='seconden stilstand voor de meting')
    ap.add_argument('--image', help='testen op een foto in plaats van de camera')
    ap.add_argument('--dataset', default='dataset', help="map voor foto's met de f-toets")
    ap.add_argument('--vaste-belichting', action='store_true', help='automatische belichting uitzetten')
    ap.add_argument('--seg', default='achtergrond', choices=SEG_METHODS)
    ap.add_argument('--geen-split', action='store_true')
    ap.add_argument('--decor', action='store_true')
    ap.add_argument('--type', default='regels', choices=TYPE_METHODS)
    ap.add_argument('--ogen', default='contour', choices=PIP_METHODS)
    ap.add_argument('--cijfers', default='template', choices=DIGIT_METHODS)
    ap.add_argument('--nul-is-nul', action='store_true', help="losse d10 met '0' telt als 0 (standaard 10)")
    a = ap.parse_args(argv)

    cap, still = None, None
    if a.image:
        still = cv.imread(a.image)
        if still is None:
            raise SystemExit(f'kan {a.image} niet openen')
    else:
        cap = open_camera(a.camera, a.width, a.height, a.vaste_belichting)
        if not cap.isOpened():
            raise SystemExit(f'USB-camera {a.camera} niet gevonden. Probeer --camera 1 of 2.')

    s = Settings(seg=a.seg, split=not a.geen_split, decor=a.decor, type=a.type, ogen=a.ogen,
                 cijfers=a.cijfers, zero_is_ten=not a.nul_is_nul)
    cv.namedWindow(WIN)
    cv.createTrackbar('Drempel (0=auto)', WIN, 0, 255, lambda x: None)
    cv.createTrackbar('Invert (steen donker=1)', WIN, 0, 1, lambda x: None)
    cv.createTrackbar('Close kernel', WIN, 9, 31, lambda x: None)
    cv.createTrackbar('Min opp (x100)', WIN, 20, 500, lambda x: None)
    cv.createTrackbar('Max opp (x100)', WIN, 600, 3000, lambda x: None)

    an = Analyser(s, wait=a.wacht)
    print(f'Templates: {len(an.reader.general)} cijfers, {len(an.reader.d4)} d4-cijfers. Instelling: {s.label()}')
    print("Tip: leg eerst een lege tray in beeld en druk op 'b' (achtergrond).")
    n_saved = 0
    while True:
        if still is not None:
            frame = still.copy()
        else:
            ok, frame = cap.read()
            if not ok:
                print('Fout: geen beeld van de camera.')
                break
        s.thr = cv.getTrackbarPos('Drempel (0=auto)', WIN)
        s.invert = bool(cv.getTrackbarPos('Invert (steen donker=1)', WIN))
        s.close_k = max(1, cv.getTrackbarPos('Close kernel', WIN)) | 1
        s.min_area = cv.getTrackbarPos('Min opp (x100)', WIN) * 100
        s.max_area = cv.getTrackbarPos('Max opp (x100)', WIN) * 100

        out, mask = an.process(frame, time.time())
        cv.imshow(WIN, out)
        cv.imshow('Masker', cv.resize(mask, None, fx=0.5, fy=0.5))
        key = cv.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('b'):
            an.set_background(frame)
            os.makedirs(a.dataset, exist_ok=True)
            cv.imwrite(os.path.join(a.dataset, 'achtergrond.png'), frame)
            print('Achtergrond vastgelegd (ook opgeslagen in de datasetmap).')
        elif key == ord('f'):
            os.makedirs(a.dataset, exist_ok=True)
            name = os.path.join(a.dataset, f'worp_{time.strftime("%Y%m%d_%H%M%S")}_{n_saved}.png')
            cv.imwrite(name, frame)                     # ruwe foto, zonder tekeningen
            n_saved += 1
            print('Foto voor de dataset:', name)
        elif key == ord('r'):
            an.reset()
        elif key == ord('p'):
            print(s)
        elif key == ord('s'):
            name = os.path.join(ROOT, f'resultaat_{time.strftime("%Y%m%d_%H%M%S")}.jpg')
            cv.imwrite(name, out)
            print('Opgeslagen:', name)
        elif key == ord('l'):
            learn_from_frame(an, frame)
    if cap is not None:
        cap.release()
    cv.destroyAllWindows()


# ============================================================================
# één foto lezen
# ============================================================================
def annotate(frame, results, total, bad):
    out = frame.copy()
    for r in results:
        color = (0, 255, 0) if r.label else (0, 165, 255)
        cv.drawContours(out, [r.contour], -1, color, 2)
        cx, cy = int(r.center[0]), int(r.center[1])
        txt = f"{r.type or '?'}:{r.label or '?'}"
        cv.putText(out, txt, (cx - 30, cy + 8), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
        cv.putText(out, txt, (cx - 30, cy + 8), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    msg = f'TOTAAL: {total}' + (f'  ({bad} onleesbaar)' if bad else '')
    cv.putText(out, msg, (10, 40), cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
    cv.putText(out, msg, (10, 40), cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
    return out


def main_lees(argv):
    ap = argparse.ArgumentParser(prog='dnd_dice_alles.py lees', description='Eén foto lezen.')
    ap.add_argument('image')
    ap.add_argument('--achtergrond', help='foto van de lege ondergrond (voor --seg achtergrond)')
    ap.add_argument('--seg', default='achtergrond', choices=SEG_METHODS)
    ap.add_argument('--geen-split', action='store_true')
    ap.add_argument('--decor', action='store_true')
    ap.add_argument('--type', default='regels', choices=TYPE_METHODS)
    ap.add_argument('--ogen', default='contour', choices=PIP_METHODS)
    ap.add_argument('--cijfers', default='template', choices=DIGIT_METHODS)
    ap.add_argument('--out', help='geannoteerd resultaatbeeld')
    ap.add_argument('--masker', help='segmentatiemasker opslaan (om fouten te zoeken)')
    a = ap.parse_args(argv)
    frame = cv.imread(a.image)
    if frame is None:
        raise SystemExit(f'kan {a.image} niet openen')
    bg = prepare_background(cv.imread(a.achtergrond)) if a.achtergrond else None
    s = Settings(seg=a.seg, split=not a.geen_split, decor=a.decor, type=a.type, ogen=a.ogen, cijfers=a.cijfers)
    results, mask, ms = Pipeline(s).analyse(frame, bg)
    total, bad, detail = compute_total([(r.type, r.label) for r in results], s.zero_is_ten)
    for i, r in enumerate(results, 1):
        print(f'steen {i}: type {r.type or "?"}, waarde {r.label or "?"}  (x={r.center[0]:.0f}, y={r.center[1]:.0f})')
    print(f'totaal: {total}  ({detail})' + (f', {bad} onleesbaar' if bad else '') + f'  [{ms:.0f} ms]')
    if a.out:
        cv.imwrite(a.out, annotate(frame, results, total, bad))
    if a.masker:
        cv.imwrite(a.masker, mask)


COMMANDS = {'live': main_live, 'lees': main_lees, 'train': main_train, 'evaluate': main_evaluate, 'synth': main_synthetisch}

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        sys.exit(1)
    COMMANDS[sys.argv[1]](sys.argv[2:])
