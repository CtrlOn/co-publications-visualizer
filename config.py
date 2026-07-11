# Užklausos
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
REQUEST_DELAY = 0.1  # Sekundės tarp užklausų (nes mes civilizuoti)
REQUEST_TIMEOUT = 8  # Timeout sekundėmis


# Išvesties failai
CACHE_DIR = "cache"
EMPLOYEE_CACHE_FILE = "employees_data.json"
MATRIX_CACHE_FILE = "publication_matrix.npz"

OUTPUT_DIR = "output"
SMACOF_PLOT_FILE = "VU_authors-smacof.png"


# Našumo apribojimai
MAX_WORKERS = 100000  # Maksimalus darbuotojų skaičius (kad neperkaistų vizualizatorius)


# 2D Vizualizacijos raiškos nustatymai (pagal nutylėjimą 16K: 80x80 in @ 200 DPI = 16000x16000 px)
PLOT_FIGSIZE = (250, 250)  # Fizinis paveikslėlio dydis coliais (plotis, aukštis)
PLOT_DPI = 100           # Taškų skaičius colyje (DPI)


