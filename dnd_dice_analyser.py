"""
autocal.py - automatisch scherpstellen en kalibreren voor dnd_dice_analyser.py

Zet dit bestand naast dnd_dice_analyser.py.

1. sharpness()        : scherptemaat = variantie van de Laplacian (een convolutie met
                        een 3x3 kernel). Hoge waarde = scherp beeld, lage = onscherp.
2. autofocus()        : zet de autofocus van de camera uit, loopt CAP_PROP_FOCUS af (grof,
                        dan fijn) en kiest de waarde met de hoogste scherpte.
                        Ondersteunt de camera dit niet -> autofocus blijft aan.
3. Preprocessor       : digitale verscherping met cv.filter2D (convolutiekernel
                        identiteit + versterking * Laplacian) en een lichte belichtings-
                        correctie. De sterkte wordt uit de gemeten scherpte afgeleid.
4. calibrate_detection(): probeert polariteit en close-kernel en kiest de combinatie die
                        de meest bruikbare (convexe, niet-afgesneden) stenen oplevert;
                        min/max oppervlakte volgen uit de beeldgrootte.
5. noise_threshold()  : drempel voor het achtergrondverschil uit de ruis van een lege tray.
py dnd_dice_analyser.py   
"""
import cv2 as cv
import numpy as np

SHARP_KERNEL = np.array([[0, -1, 0],
                         [-1, 4, -1],
                         [0, -1, 0]], np.float32)     # Laplacian-kernel (som = 0)


# ----------------------------------------------------------------------------
# Scherptemaat
# ----------------------------------------------------------------------------
def sharpness(img, roi=0.6):
    """Variantie van de Laplacian in het middelste deel van het beeld."""
    gray = img if img.ndim == 2 else cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    dh, dw = int(h * (1 - roi) / 2), int(w * (1 - roi) / 2)
    crop = cv.GaussianBlur(gray[dh:h - dh, dw:w - dw], (3, 3), 0)   # ruis niet meetellen
    return float(cv.Laplacian(crop, cv.CV_64F).var())


# ----------------------------------------------------------------------------
# Autofocus via de camera
# ----------------------------------------------------------------------------
def autofocus(cap, settle=6, verbose=True):
    """
    Geeft (gelukt, focuswaarde, scherpte). Werkt alleen als de camera CAP_PROP_FOCUS
    ondersteunt (veel USB-webcams op Windows/DirectShow wel, sommige niet).
    """
    def measure(v):
        cap.set(cv.CAP_PROP_FOCUS, v)
        for _ in range(settle):                 # lens laten bewegen/instellen
            cap.read()
        vals = []
        for _ in range(3):
            ok, f = cap.read()
            if ok:
                vals.append(sharpness(f))
        return float(np.median(vals)) if vals else 0.0

    cap.set(cv.CAP_PROP_AUTOFOCUS, 0)
    if not cap.set(cv.CAP_PROP_FOCUS, 0):
        cap.set(cv.CAP_PROP_AUTOFOCUS, 1)       # niet ondersteund -> laat de camera zelf doen
        if verbose:
            print('Autofocus: camera laat handmatige focus niet toe, interne autofocus aan.')
        return False, None, None

    coarse = {v: measure(v) for v in range(0, 256, 16)}
    if max(coarse.values()) - min(coarse.values()) < 1e-6:
        cap.set(cv.CAP_PROP_AUTOFOCUS, 1)
        if verbose:
            print('Autofocus: focus heeft geen effect, interne autofocus aan.')
        return False, None, None
    best = max(coarse, key=coarse.get)
    fine = {v: measure(v) for v in range(max(0, best - 16), min(255, best + 16) + 1, 4)}
    best = max(fine, key=fine.get)
    cap.set(cv.CAP_PROP_FOCUS, best)
    for _ in range(settle):
        cap.read()
    if verbose:
        print(f'Autofocus: focus = {best}, scherpte = {fine[best]:.0f}')
    return True, best, fine[best]


# ----------------------------------------------------------------------------
# Digitale verscherping + belichting
# ----------------------------------------------------------------------------
class Preprocessor:
    """Past op elk beeld dezelfde (gekalibreerde) filtering toe, ook op de achtergrond."""

    def __init__(self, amount=0.8):
        self.amount = amount      # sterkte van de verscherping (0 = uit)
        self.gain = 1.0           # belichtingsfactor

    def apply(self, frame):
        out = frame
        if abs(self.gain - 1.0) > 0.02:
            out = cv.convertScaleAbs(out, alpha=self.gain, beta=0)
        if self.amount > 0:
            k = np.zeros((3, 3), np.float32)
            k[1, 1] = 1.0
            k += self.amount * SHARP_KERNEL     # identiteit + versterking * Laplacian
            out = cv.filter2D(out, -1, k)       # convolutie
        return out

    def calibrate(self, raw_frames, verbose=True):
        """Leidt belichting en verscherping af uit de gemeten kwaliteit van het beeld."""
        raw_frames = [f for f in raw_frames if f is not None]
        if not raw_frames:
            return
        mean = float(np.mean([cv.cvtColor(f, cv.COLOR_BGR2GRAY).mean() for f in raw_frames]))
        if mean < 90:
            self.gain = min(1.8, 90 / max(mean, 1))      # te donker
        elif mean > 190:
            self.gain = max(0.7, 190 / mean)             # te licht
        else:
            self.gain = 1.0
        s = float(np.median([sharpness(f) for f in raw_frames]))
        # onscherp -> sterk verscherpen, al scherp -> nauwelijks (anders versterk je ruis)
        self.amount = float(np.interp(s, [20, 400], [2.0, 0.2]))
        if verbose:
            print(f'Kalibratie beeld: helderheid {mean:.0f}, scherpte {s:.0f} '
                  f'-> gain {self.gain:.2f}, verscherping {self.amount:.2f}')


# ----------------------------------------------------------------------------
# Kalibratie van de detectie
# ----------------------------------------------------------------------------
def _touches_border(contour, W, H, m=3):
    x, y, w, h = cv.boundingRect(contour)
    return x <= m or y <= m or x + w >= W - m or y + h >= H - m


def calibrate_detection(frame, background, make_mask, find_dice, verbose=True):
    """
    Probeert polariteit (steen donker/licht) en close-kernel. Beste = meeste stenen die
    convex zijn en niet tegen de rand liggen (de achtergrond zelf raakt altijd de rand).
    Geeft dict met thr, invert, close, min_area, max_area, found.
    """
    H, W = frame.shape[:2]
    min_area, max_area = int(0.0015 * W * H), int(0.30 * W * H)
    best, best_score = None, 0.0
    for inv in ((0,) if background is not None else (0, 1)):
        for ck in (5, 9, 15, 21):
            _, mask = make_mask(frame, background, 0, bool(inv), ck)
            dice = [c for c in find_dice(mask, min_area, max_area)
                    if not _touches_border(c, W, H)]
            if not dice:
                continue
            solid = np.mean([cv.contourArea(c) / max(cv.contourArea(cv.convexHull(c)), 1)
                             for c in dice])
            score = len(dice) + solid
            if score > best_score + 1e-6:
                best, best_score = (inv, ck, len(dice)), score
    if best is None:                                   # niets gevonden: polariteit via de rand
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        t, _ = cv.threshold(cv.GaussianBlur(gray, (5, 5), 0), 0, 255,
                            cv.THRESH_BINARY + cv.THRESH_OTSU)
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        best = (int(np.median(border) > t), 9, 0)
    inv, ck, found = best
    if verbose:
        print(f'Kalibratie detectie: invert={inv}, close={ck}, '
              f'oppervlakte {min_area}-{max_area}, {found} steen/stenen gevonden')
    return dict(thr=0, invert=inv, close=ck, min_area=min_area, max_area=max_area, found=found)


def noise_threshold(frames, background):
    """Drempel voor het achtergrondverschil: net boven de ruis van een lege tray."""
    vals = []
    for f in frames:
        d = cv.absdiff(cv.GaussianBlur(f, (5, 5), 0), background).max(axis=2)
        vals.append(d[::4, ::4].ravel())
    noise = float(np.percentile(np.concatenate(vals), 99.5))
    return int(np.clip(noise * 1.5 + 5, 15, 80))