# Vilniaus Universiteto autorių publikacijų vizualizatorius

Šis Python įrankis nuskaito mokslo darbuotojų publikacijų XLS failus, konvertuoja juos į UTF-8 CSV, atlieka automatinį koautorių identifikavimą ir vizualizuoja bendradarbiavimo žemėlapį 2D arba 3D plokštumoje naudojant SMACOF (MDS) algoritmą.

Programa veikia **100% offline režimu** ir nereikalauja jokių tinklo užklausų.

---

## Naudojimas

### 1. Įdiegti bibliotekas:
```bash
pip install -r requirements.txt
```

### 2. Paleisti vizualizatorių:
```bash
python main.py
```

### Argumentai ir parinktys:
- `clean` — Išvalyti talpyklą (cache) ir atlikti naują XLS failų konvertavimą bei analizę iš naujo.
- `links` — Nubrėžti ryšių linijas tarp autorių pagal bendrų publikacijų skaičių.
- `3d` — Sukurti interaktyvų trijų dimensijų (3D) HTML grafiką.
- TODO: bubbles arg.

#### Paleidimo pavyzdys (pilnas perbraižymas su ryšiais):
```bash
python main.py clean links
```

#### Paleidimo pavyzdys (3D interaktyvus modelis):
```bash
python main.py links 3d
```

---

## Išvestis

Išvesties kataloge `output` bus sukurti šie failai:
* **2D Vizualizacija (numatytoji)**:
  - `VU_authors-smacof.png` — 16K ultra-aukštos rezoliucijos ($16000 \times 16000$ pikselių, ~84 MB) bendradarbiavimo žemėlapis, kuriame aiškiai matomi pilni autorių vardai ir jų priklausomybė fakultetams.
* **3D Vizualizacija (jei nurodytas `3d` argumentas)**:
  - `VU_authors-smacof-3d.html` — Standalone interaktyvus 3D modelis, atidaromas per interneto naršyklę, kuriame matomi autorių pilni vardai užvedus pelę.

---

## Kaip tai veikia

1. **XLS Konvertavimas**: Programa nuskaito `publications/` kataloge esančius failus ir išsaugo juos kaip UTF-8 CSV failus `cache/pubs-csv/` kataloge. Naudojamas patobulintas `xlrd` dekoderis, atsparus senų XLS failų formatų koduočių klaidoms.
2. **Autorių atranka**: Programa nuskaito visus autorius (viso ~59k), atrenka aktyviausius (nurodoma `MAX_WORKERS` konfigūracijoje, pvz., 1500) ir atmeta neturinčius bendrų darbų.
3. **MDS (SMACOF) įterpimas**: 
   - Norint užtikrinti deterministinį ir ypač greitą skaičiavimą, pirmiausia atliekama PCA dekompozicija, kuri naudojama kaip **pradinė padėtis (starting seed)** SMACOF algoritmui.
   - SMACOF iteracijos optimizuotos (`max_iter=300`, `eps=1e-4`), todėl visas procesas trunka mažiau nei 20 sekundžių!
4. **Fakultetų priskyrimas**: Autoriai automatiškai grupuojami pagal fakultetą, kuriame publikavo daugiausiai darbų. Naudojama `tab20` spalvų paletė leidžia unikaliai nuspalvinti iki 20 skirtingų akademinių padalinių.
