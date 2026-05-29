# DMSTI darbuotojų publikacijų vizualizatorius

Python įrankis skirtas atvaizduoti VU MIF DMSTI mokslinių grupių darbuotojus plokštumoje pagal bendras tarpusavio publikacijas.
Kuo daugiau bendrų publikacijų turi du darbuotojai, tuo arčiau vienas kito jie bus atvaizduoti.


Naudojimas
--------

Įdiegti reikalavimus:
```
pip install -r requirements.txt
```

Paleisti:
```
python main.py
```

Opcijos:
- `clean` — ištrinti talpykla ir surinkti duomenis iš naujo procese
- `attempts=N` — kiek kartų bandyti SMACOF įterpimą N = skaičius arba "pca" (PCA pradinė padėtis)
  - Kuo didesnis N tuo ilgesnis runtime, bet tikslesnis rezultatas
- `links` — tarp darbuotojų bus taip pat nubrėžtos linijos
- `3d` — atvaizdavimas bus trijų dimensijų

Paleidimo su visai argumentais pvz.:
```
python main.py clean attempts=20 links 3d
```


Išvestis
-------
Išvesties kataloge `output` bus sukurti du paveikslėliai:
- `DMSTI_employees-pca.png` — darbuotojų atvaizdavimas naudojant PCA metodą
- `DMSTI_employees-smacof.png` — darbuotojų atvaizdavimas naudojant SMACOF metodą

Jei naudojamas `3d` argumentas, sukurti failai bus du puslapiai su interaktyviais 3D grafais:
- `DMSTI_employees-pca-3d.html` - PCA metodas
- `DMSTI_employees-smacof-3d.html` - SMACOF metodas


Papildoma konfigūracija
-----------------
`config.py` faile galima keisti išvesties failų pavadinimus ir duomenų rinkimo parametrus.
- Norint greitesnio parsisiuntimo sumažinkite `REQUEST_DELAY`, norint per daug neapkrauti serverių — padidinkite.


Intuicija
---------
Iš bendrų publikacijų skaičiaus yra sudaroma matrica $M$, kur $M[i, j]$ yra bendrų publikacijų skaičius tarp darbuotojų $i$ ir $j$.  
Šis duomenų tipas yra gana "kontrastingas" t.y. darbuotojai dažniausiai neturi bendrų publikacijų, arba jei turi, tai dažnai daug, todėl kad plokštuma atrodytų "gražiau", šį skaičių sumažinam eksponentiškai. Komponentų transformavimo formulė:

<div align="center">
  
$$D[i, j] = \frac{1}{\sqrt[3]{M[i, j]} + 1}$$

</div>

Taip gauname "dissimilarity" matricą $D$, kur mažesnis skaičius reiškia didesnį panašumą.  
Šaknies laipsnis $3$ parinktas rankiniu būdu, nes atrodo "gražiausiai" (kitais atvejais taškeliai overlap'ina ir t.t.)


Failų struktūra
-----------------
- `main.py` — pagrindinis failas, suklijuojantis visus komponentus
- `data_collector.py` — atsakingas už duomenų rinkimą iš tinklapių
- `data_visualizer.py` — atsakingas už duomenų vizualizavimą
- `config.py` — konfigūracijos failas, žr. "Papildoma konfigūracija"
- `output/` — išvesties failai, žr. "Išvestis"
- `cache/` — talpyklos failai, saugomi laikinai, kad nereikėtų kartoti duomenų rinkimo proceso kiekvieną kartą
- `confirm_employees.py` — atskiras įrankis, nesusietas su main.py, greitesnė web-scraper'io alternatyva skirta testavimui


Pavyzdžiai
---------
Pavyzdžius galite rasti čia: [DMSTI duomenų atvaizdavimo pavyzdžiai](https://ctrlon.github.io/co-publications-visualizer/assets/examples/)  
Bei direktorijoje `assets/examples/`
