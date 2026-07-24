import csv
import json
import os
import re
import unicodedata
from itertools import combinations
from typing import Any, Dict, List, Tuple

import numpy as np
import xlrd
import xlrd.book

# Monkey-patch xlrd string decoder to handle legacy XLS encoding errors gracefully
xlrd.book.unicode = lambda b, enc: b.decode(enc, errors="replace")

from config import (
	CACHE_DIR,
	EMPLOYEE_CACHE_FILE,
	MATRIX_CACHE_FILE,
	MAX_WORKERS,
	OUTPUT_DIR,
)


def _normalize_name_key(name: str) -> str:
	text = unicodedata.normalize("NFKD", name)
	text = "".join(ch for ch in text if not unicodedata.combining(ch))
	text = re.sub(r"[^a-zA-Z ]+", " ", text)
	return " ".join(text.lower().split())


def _count_diacritics(name: str) -> int:
	normalized = unicodedata.normalize("NFKD", name)
	return sum(1 for ch in normalized if unicodedata.combining(ch))


def _parse_authors_with_display(publication_text: str) -> List[Tuple[str, str]]:
	left = publication_text.split("//", 1)[0].strip()
	left = left.split(".", 1)[0].strip()
	parts = [part.strip() for part in left.split(";") if part.strip()]
	authors: List[Tuple[str, str]] = []
	for part in parts:
		part = re.sub(r"\([^)]*\)", "", part).strip()
		if "," in part:
			surname, names = [piece.strip() for piece in part.split(",", 1)]
			# Svarbu: Apverčiame "Pavardė, Vardas" į "Vardas Pavardė", kad sutaptų su oficialiu VU_darbuotojai.json sąrašu!
			display_name = f"{names} {surname}".strip()
		else:
			display_name = part
		normalized = _normalize_name_key(display_name)
		if normalized:
			authors.append((display_name, normalized))
	return authors


def _ensure_output_dirs() -> None:
	os.makedirs(CACHE_DIR, exist_ok=True)
	os.makedirs(OUTPUT_DIR, exist_ok=True)
	os.makedirs(os.path.join(CACHE_DIR, "pubs-csv"), exist_ok=True)


def collect_employees_and_matrix() -> Dict[str, Any]:
	_ensure_output_dirs()
	
	# 1. Krauname ir analizuojame darbuotojų JSON failą
	json_path = os.path.join("authors", "VU_darbuotojai.json")
	if not os.path.exists(json_path):
		raise FileNotFoundError(f"Darbuotojų failas '{json_path}' nerastas.")
		
	print(f"Kraunamas darbuotojų katalogas: {json_path}...", flush=True)
	with open(json_path, "r", encoding="utf-8") as f_json:
		json_data = json.load(f_json)
		
	json_worker_displays: Dict[str, str] = {}
	json_worker_faculties: Dict[str, Dict[str, int]] = {}
	
	def traverse(node, current_level1_faculty: str = None):
		# Išrenkame padalinio pavadinimą ir lygį
		dept_name = node.get("pavadinimas", "")
		level = node.get("lygis", 0)
		
		# Jei lygis 1, tai yra pagrindinis fakultetas (parent faculty)
		if level == 1:
			current_level1_faculty = dept_name
			
		# Sukaupiame visus darbuotojus šiame padalinyje
		employees_list = node.get("darbuotojai", [])
		for emp in employees_list:
			name = emp.get("vardas_pavarde", "").strip()
			if not name:
				continue
				
			norm_key = _normalize_name_key(name)
			if not norm_key:
				continue
				
			# Išsaugome spelling variantą su daugiausiai diakritinių ženklų
			curr_disp = json_worker_displays.get(norm_key)
			if curr_disp is None:
				json_worker_displays[norm_key] = name
			else:
				if _count_diacritics(name) > _count_diacritics(curr_disp):
					json_worker_displays[norm_key] = name
					
			# Registruojame fakulteto pasikartojimą (polimorfiškai downgradinam į 1 lygį)
			fac_name = current_level1_faculty if current_level1_faculty else "Kita"
			if norm_key not in json_worker_faculties:
				json_worker_faculties[norm_key] = {}
			json_worker_faculties[norm_key][fac_name] = json_worker_faculties[norm_key].get(fac_name, 0) + 1
			
		# Keliaujame gilyn į sub-padalinius
		for sub_dept in node.get("padaliniai", []):
			traverse(sub_dept, current_level1_faculty)
			
	# Pradedame rekursinę paiešką nuo pirmo lygio padalinių
	for dept in json_data.get("padaliniai", []):
		traverse(dept)
		
	json_employees_set = set(json_worker_displays.keys())
	print(f"Darbuotojų kataloge rasta unikalių darbuotojų: {len(json_employees_set)}", flush=True)
	
	# 2. Skenuojame XLS publikacijas
	publications_dir = "publications"
	if not os.path.exists(publications_dir):
		raise FileNotFoundError(f"Katalogas '{publications_dir}' nerastas.")
		
	files = [f for f in os.listdir(publications_dir) if f.lower().endswith(".xls")]
	if not files:
		raise FileNotFoundError(f"Kataloge '{publications_dir}' nerasta jokių .XLS failų.")
	print(f"Rasta {len(files)} .XLS failų. Pradedamas konvertavimas ir analizė...", flush=True)
	
	raw_publications: List[Tuple[str, List[Tuple[str, str]], str]] = []
	worker_pub_counts: Dict[str, int] = {}
	
	pub_pattern = re.compile(r"^\d+\.$")
	
	for f in files:
		xls_path = os.path.join(publications_dir, f)
		csv_path = os.path.join(CACHE_DIR, "pubs-csv", os.path.splitext(f)[0] + ".csv")
		
		name_without_ext = os.path.splitext(f)[0]
		match = re.match(r"^(.*?)-\d{4}-\d{2}-\d{2}$", name_without_ext)
		faculty_name = match.group(1) if match else name_without_ext
		
		print(f"  - Apdorojamas ir konvertuojamas {f}...", flush=True)
		# Užkrauname be formatavimo informacijos (daug greičiau ir mažiau RAM!)
		book = xlrd.open_workbook(xls_path)
		sheet = book.sheet_by_index(0)
		
		with open(csv_path, "w", encoding="utf-8", newline="") as csv_f:
			writer = csv.writer(csv_f)
			for r in range(sheet.nrows):
				row_vals = sheet.row_values(r)
				writer.writerow(row_vals)
				
				# Analizuojame eilutę, jei tai yra publikacija
				if len(row_vals) >= 3:
					val_col0 = str(row_vals[0]).strip()
					if pub_pattern.match(val_col0):
						pub_text = str(row_vals[2]).strip()
						authors = _parse_authors_with_display(pub_text)
						if not authors:
							continue
							
						raw_publications.append((pub_text, authors, faculty_name))
						
						for display_name, normalized_key in authors:
							worker_pub_counts[normalized_key] = worker_pub_counts.get(normalized_key, 0) + 1
							
	print(f"Iš viso rasta unikalių autorių publikacijose: {len(worker_pub_counts)}", flush=True)
	
	# 3. Atrenkame aktyviausius autorius, kurie yra tikri VU darbuotojai (sąrašas iš JSON)
	sorted_authors = sorted(worker_pub_counts.items(), key=lambda x: x[1], reverse=True)
	employed_sorted_authors = [
		(k, count) for k, count in sorted_authors 
		if k in json_employees_set
	]
	
	top_authors_keys = [k for k, _ in employed_sorted_authors[:MAX_WORKERS]]
	top_authors_set = set(top_authors_keys)
	print(f"Pasirinkta {len(top_authors_keys)} aktyviausių oficialių VU darbuotojų.", flush=True)
	
	# 4. Sukuriame darbuotojų sąrašą
	employees: List[Dict[str, Any]] = []
	key_to_index: Dict[str, int] = {}
	
	for idx, key in enumerate(top_authors_keys):
		display_name = json_worker_displays[key]
		fac_counts = json_worker_faculties[key]
		primary_faculty = max(fac_counts.items(), key=lambda x: x[1])[0]
		
		emp_entry = {
			"name": display_name,
			"group": primary_faculty,
			"faculties": fac_counts,
		}
		employees.append(emp_entry)
		key_to_index[key] = idx
		
	# 5. Skaičiuojame koautoriavimo matricą
	matrix = np.zeros((len(employees), len(employees)), dtype=np.float32)
	seen_publications = set()
	
	total_pubs = len(raw_publications)
	print(f"Skaičiuojama koautoriavimo matrica iš {total_pubs} publikacijų...", flush=True)
	for idx, (pub_text, authors, faculty_name) in enumerate(raw_publications):
		if idx % 10000 == 0 and idx > 0:
			print(f"  Apdorota {idx}/{total_pubs} publikacijų...", flush=True)
		pub_key = _normalize_name_key(pub_text)
		if pub_key not in seen_publications:
			seen_publications.add(pub_key)
			
			present_indices = sorted(list(set(key_to_index[norm] for _, norm in authors if norm in top_authors_set)))
			N = len(authors)
			if N > 0 and len(present_indices) >= 2:
				weight = 1.0 / N
				for left_index, right_index in combinations(present_indices, 2):
					matrix[left_index, right_index] += weight
					matrix[right_index, left_index] += weight
					
	# 6. Atmetame darbuotojus, kurie neturi jokių bendrų darbų su kitais atrinktais darbuotojais
	print("Atmetami darbuotojai be bendrų publikacijų...", flush=True)
	row_sums = matrix.sum(axis=1)
	keep_indices = np.flatnonzero(row_sums > 0)
	
	if len(keep_indices) != len(employees):
		keep_set = {int(index) for index in keep_indices}
		employees = [emp for index, emp in enumerate(employees) if index in keep_set]
		matrix = matrix[np.ix_(keep_indices, keep_indices)] if matrix.size else matrix
		
	print(f"Išsaugojamas darbuotojų skaičius: {len(employees)}", flush=True)
	
	# 7. Įrašome failus į talpyklą
	with open(os.path.join(CACHE_DIR, EMPLOYEE_CACHE_FILE), "w", encoding="utf-8") as f_out:
		json.dump(employees, f_out, ensure_ascii=False, indent=2)
		
	np.savez_compressed(os.path.join(CACHE_DIR, MATRIX_CACHE_FILE), matrix=matrix)
	print("Duomenų apdorojimas baigtas sėkmingai!", flush=True)
	
	return {
		"employees": employees,
		"matrix": matrix,
	}


def main() -> None:
	collect_employees_and_matrix()


if __name__ == "__main__":
	main()
