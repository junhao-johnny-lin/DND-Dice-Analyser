# Testcodes

Scripts om te meten hoe goed de berglezer werkt. Ze gebruiken de lezer en de foto's uit de
map erboven (`berglezer/`), dus je kan ze van overal starten.

## test_alles.py

Leest alle foto's in `berg/worpen` van 25-11-2026 en vergelijkt de lezing met het juiste
antwoord. De juiste antwoorden staan in het script (`SETS`), per fotoreeks in volgorde van
opname.

    python test_alles.py                  huidige lezer (standaard voorbewerking)
    python test_alles.py geen             zonder extra voorbewerking
    python test_alles.py median           met een andere voorbewerking
    python test_alles.py median unsharp   meerdere tegelijk

Mogelijke voorbewerkingen (zie `PRE` in `cijfer_lezer.py`):

| Optie | Techniek (hoofdstuk cursus) |
|---|---|
| `unsharp` | unsharp masking (4.6) – staat standaard aan |
| `median` | mediaanfilter 3×3 (4.5) |
| `gamma` | gammacorrectie via een LUT (2.5, 4.3) |
| `grijs` | gewone grijswaarden Y = 0,299R + 0,587G + 0,114B (2.6) i.p.v. het minimum van R, G en B |
| `equalize` | histogramequalisatie (3.5) |

De uitvoer geeft per fotoreeks het aantal juiste lezingen, het totaal, de rekentijd en een lijst
van de foute foto's (`juist -> gelezen`; `-` = niets gevonden, `None` = te onzeker).

Duur: ongeveer 25 seconden voor 165 foto's.

### Resultaten (165 foto's: d6, d8, d10 en d%)

| Voorbewerking | Juist |
|---|---|
| geen | 164/165 |
| **unsharp (standaard)** | **165/165** |
| median | 164/165 |
| median + unsharp | 165/165 |
| gamma | 160/165 |
| grijs | 158/165 |
| equalize | 130/165 |

Unsharp masking is stabiel bij een milde sterkte (k = 0,5–1, σ = 1–2); bij k = 1,5 of σ = 4 komen
er weer 2 fouten bij. Gekozen: k = 1, σ = 2 (`UNSHARP` in `cijfer_lezer.py`).

Let op: de lezer is op deze foto's afgesteld en de voorbeelden in `berg/cijfers` komen er deels
uit. Dit is dus geen onafhankelijke test. De enige onafhankelijke meting is de reeks
"d% nieuw" vóór de laatste aanpassing van de lezer: 29/31.

## Verschil met de tests van 25-11-2026 (twee weken geleden)

| | Toen | Nu |
|---|---|---|
| Waar | losse scripts in een tijdelijke map buiten het project, niet op GitHub | één script in de repo (`testcodes/`), voor iedereen te gebruiken |
| Juiste antwoorden | per test opnieuw ingetypt | één keer vastgelegd in `SETS`; het script controleert dat het aantal foto's per reeks klopt |
| Wat getest werd | telkens enkel de steen waar we mee bezig waren | alle 8 fotoreeksen (d6, d8, d10, d%) in één keer |
| Voorbewerking | vast: minimum van R, G en B + Gaussiaanse filter | schakelbaar, om technieken uit de cursus te vergelijken; unsharp masking staat nu standaard aan |
| Resultaat | 164/165 (d8: één 4 gelezen als 1) | 165/165 |

Nog niet in dit script (toen wel apart getest): twee stenen samen in één beeld (d% + d10 als
d100, met samengeplakte foto's) en de berekening van het totaal volgens de DnD-regels.
