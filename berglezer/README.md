# Berglezer

Leest de witte cijfers op de dobbelstenen van de berg-set met een camera van bovenaf
(getest met een Canon EOS R50 als webcam).

## Bestanden
- `berg_lezer.py` – het programma: live camera of een foto inlezen.
- `cijfer_lezer.py` – zoekt de witte cijfers en vergelijkt ze in alle draaihoeken met de voorbeelden.
- `dnd_dice_alles.py` – hulpfuncties (normaliseren, draaien, DnD-totaal).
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
| d8 | 29/30 |
| d10 | 37/37 |
| d% (onafhankelijke reeks) | 29/31 |

Nog niet getest: d4, d12, d20.
