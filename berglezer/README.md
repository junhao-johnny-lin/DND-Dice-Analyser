# Berglezer

Leest de witte cijfers op de dobbelstenen van de berg-set met een camera van bovenaf
(getest met een Canon EOS R50 als webcam).

## Bestanden
- `berg_lezer.py` – het programma: live camera of een foto inlezen.
- `cijfer_lezer.py` – zoekt de witte cijfers en vergelijkt ze in alle draaihoeken met de voorbeelden.
- `dnd_dice_alles.py` – hulpfuncties (normaliseren, draaien, DnD-totaal).
- `testcodes/test_alles.py` – meet hoeveel foto's in `berg/worpen` juist gelezen worden.
- `berg/cijfers/` – eigen voorbeelden van elk cijfer (64×64), per steentype.

## Gebruik
    python berg_lezer.py live --camera 1 --steen d8
    python berg_lezer.py lees foto.png --steen d%

`--steen`: d4, d6, d8, d10, d12, d20, d%, d100 (d% + d10) of alle.

Toetsen (live): `c` camera, `d` steentype, `f` foto bewaren in `berg/worpen`,
`r` reset, `0`-`9` verbeter de lezing (bewaart een voorbeeld), `z` ongedaan maken, `q` stop.

## Resultaten (foto's van 25-11-2026)
| Steen | Juist |
|---|---|
| d6 | 35/35 |
| d8 | 30/30 |
| d10 | 37/37 |
| d% (onafhankelijke reeks) | 29/31 |

Nog niet getest: d4, d12, d20.

Voorbewerking: minimum van R, G en B, Gaussiaanse filter (3×3) en unsharp masking (k = 1, σ = 2).
Meten op alle foto's: `python testcodes/test_alles.py` (of met `geen`, `median`, `gamma`, `grijs`, `equalize`).
