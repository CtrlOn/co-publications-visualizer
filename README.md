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
- `attempts=N` — kiek kartų bandyti SMACOF įterpimą
  - Kuo didesnis N tuo ilgesnis runtime, bet tikslesnis rezultatas
- `links` — tarp darbuotojų bus taip pat nubrėžtos linijos

Paleidimo su argumentais pvz.:
```
python main.py clean attempts=20 links
```


Išvestis
-------
Išvesties kataloge `output` bus sukurti du paveikslėliai:
- `DMSTI_employees-pca.png` — darbuotojų atvaizdavimas naudojant PCA metodą
- `DMSTI_employees-smacof.png` — darbuotojų atvaizdavimas naudojant SMACOF metodą


Papildoma konfigūracija
-----------------
`config.py` faile galima keisti išvesties failų pavadinimus ir duomenų rinkimo parametrus.
- Norint greitesnio parsisiuntimo sumažinkite `REQUEST_DELAY`, norint per daug neapkrauti serverių — padidinkite.