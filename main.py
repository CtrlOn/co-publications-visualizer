import os
import sys

from config import EMPLOYEE_CACHE_FILE, MATRIX_CACHE_FILE
from data_collector import collect_employees_and_matrix
from data_visualizer import main as visualize


def _cache_is_ready() -> bool:
	return os.path.exists(EMPLOYEE_CACHE_FILE) and os.path.exists(MATRIX_CACHE_FILE)


def _clear_cache() -> None:
	for path in (EMPLOYEE_CACHE_FILE, MATRIX_CACHE_FILE):
		if os.path.exists(path):
			os.remove(path)


def main() -> None:
	clean_requested = len(sys.argv) > 1 and sys.argv[1].lower() == "clean"

	if clean_requested:
		_clear_cache()

	if clean_requested or not _cache_is_ready():
		data = collect_employees_and_matrix()
		employee_count = len(data["employees"])
		print(f"Surinkta darbuotoju: {employee_count}")
		print("Irasyti failai: cache/employees_data.json, cache/publication_matrix.npz")
	else:
		print("Cache already present, skipping data collection.")

	visualize()
	print("Vizualizacijos irasyta: output/DMSTI_employees-pca.png, output/DMSTI_employees-smacof.png")


if __name__ == "__main__":
	main()
