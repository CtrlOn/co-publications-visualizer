import os
import sys

from config import CACHE_DIR, EMPLOYEE_CACHE_FILE, MATRIX_CACHE_FILE
from data_collector import collect_employees_and_matrix
from data_visualizer import main as visualize


def _cache_path(filename: str) -> str:
	return os.path.join(CACHE_DIR, filename)


def _cache_is_ready() -> bool:
	return os.path.exists(_cache_path(EMPLOYEE_CACHE_FILE)) and os.path.exists(_cache_path(MATRIX_CACHE_FILE))


def _clear_cache() -> None:
	for path in (EMPLOYEE_CACHE_FILE, MATRIX_CACHE_FILE):
		cache_path = _cache_path(path)
		if os.path.exists(cache_path):
			os.remove(cache_path)


def main() -> None:
	args = [arg.lower() for arg in sys.argv[1:]]
	clean_requested = "clean" in args
	attempts = 1
	attempts_raw = 1
	links = False

	for arg in args:
		if arg.startswith("attempts="):
			attempts_value = arg.split("=", 1)[1]
			if attempts_value == "pca":
				attempts_raw = "pca"
				continue
			try:
				attempts = int(attempts_value)
				attempts_raw = attempts
			except ValueError as exc:
				raise SystemExit("Neteisingas attempts formatas. Naudokite attempts=<sveikas_skaicius> arba attempts=pca.") from exc
		if arg == "links" or (arg.startswith("links=") and arg.split("=", 1)[1] in ("1", "true", "yes")):
			links = True

	if attempts < 1:
		raise SystemExit("attempts turi buti >= 1")

	if clean_requested:
		_clear_cache()

	if clean_requested or not _cache_is_ready():
		data = collect_employees_and_matrix()
		employee_count = len(data["employees"])
		print(f"Surinkta darbuotoju: {employee_count}")
		print(f"Irasyti failai: {_cache_path(EMPLOYEE_CACHE_FILE)}, {_cache_path(MATRIX_CACHE_FILE)}")
	else:
		print("Talpykla jau egzistuoja, naudojama esama informacija. Noredami isvalyti talpykla, paleiskite su 'clean' argumentu.")

	visualize(attempts=attempts_raw, links=links)
	print("Vizualizacijos sukurtos: output/DMSTI_employees-pca.png, output/DMSTI_employees-smacof.png")


if __name__ == "__main__":
	main()
