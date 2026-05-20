import json
import os
import re
import time
import unicodedata
import shutil
from dataclasses import dataclass, asdict
from itertools import combinations
from typing import Any, Dict, List, Tuple
from urllib.parse import quote_plus, urljoin

import numpy as np
import requests
from bs4 import BeautifulSoup, Tag

from config import (
    CACHE_DIR,
	EMPLOYEE_CACHE_FILE,
	MATRIX_CACHE_FILE,
	OUTPUT_DIR,
	REQUEST_DELAY,
	REQUEST_TIMEOUT,
	USER_AGENT,
)


# Scraperio filtrai
MII_BASE_URL = "https://www.mii.lt"
DEPARTMENTS_URL = f"{MII_BASE_URL}/struktura/moksliniai-padaliniai"
STAFF_BY_DEPARTMENT_URL = f"{MII_BASE_URL}/struktura/darbuotojai/pagal-akademinius-padalinius"
EMPLOYEE_PROFILE_PATH_FRAGMENT = "/struktura/darbuotojai/"

ELABA_BASE_URL = "https://elaba.mb.vu.lt/dmsti/"

SCIENTIFIC_GROUP_KEYWORDS = ("grupe", "laboratorija")


@dataclass
class Employee:
	name: str
	group: str
	profile_url: str
	elaba_url: str


def _normalize_space(text: str) -> str:
	return " ".join(text.replace("\xa0", " ").split())


def _normalize_name_key(name: str) -> str:
	text = unicodedata.normalize("NFKD", name)
	text = "".join(ch for ch in text if not unicodedata.combining(ch))
	text = re.sub(r"[^a-zA-Z ]+", " ", text)
	return " ".join(text.lower().split())


def _ensure_output_dirs() -> None:
	os.makedirs(CACHE_DIR, exist_ok=True)
	os.makedirs(OUTPUT_DIR, exist_ok=True)


def _print_status_line(message: str) -> None:
	width = shutil.get_terminal_size(fallback=(80, 20)).columns
	print(f"\r{message.ljust(width)}", end="", flush=True)


def _request_soup(session: requests.Session, url: str) -> BeautifulSoup:
	response = session.get(url, timeout=REQUEST_TIMEOUT)
	response.raise_for_status()
	return BeautifulSoup(response.text, "html.parser")


def _build_default_elaba_url(employee_name: str) -> str:
	names = employee_name.split()
	# Parametras 'aut' pateikiamas forma "Vardas Pavarde"
	if len(names) >= 2:
		author_q = f"{' '.join(names[1:])} {names[0]}"
	else:
		author_q = employee_name
	return f"{ELABA_BASE_URL}?aut={quote_plus(author_q)}"


def _extract_elaba_url(session: requests.Session, employee_name: str, profile_url: str) -> str:
	try:
		soup = _request_soup(session, profile_url)
		for anchor in soup.find_all("a", href=True):
			href = anchor.get("href", "")
			if href.startswith(ELABA_BASE_URL):
				return href
		return _build_default_elaba_url(employee_name)
	except requests.RequestException:
		return _build_default_elaba_url(employee_name)


def _extract_scientific_groups(session: requests.Session) -> set[str]:
	soup = _request_soup(session, DEPARTMENTS_URL)
	groups: set[str] = set()

	# Pagrindinėje lentelėje pirmame stulpelyje yra grupių pavadinimai.
	for row in soup.find_all("tr"):
		cells = row.find_all("td")
		if not cells:
			continue

		group_name = _normalize_space(cells[0].get_text(" ", strip=True))
		if not group_name:
			continue

		name_key = _normalize_name_key(group_name)
		if any(keyword in name_key for keyword in SCIENTIFIC_GROUP_KEYWORDS):
			groups.add(group_name)

	return groups


def _extract_employees(session: requests.Session) -> List[Employee]:
	soup = _request_soup(session, STAFF_BY_DEPARTMENT_URL)
	target_groups = _extract_scientific_groups(session)

	employees: List[Employee] = []
	seen_names: set[str] = set()
	current_group: str = ""

	for h3 in soup.find_all("h3"):
		heading_text = _normalize_space(h3.get_text(" ", strip=True))
		if heading_text in target_groups:
			current_group = heading_text
			continue

		anchor = h3.find("a", href=True)
		if current_group and isinstance(anchor, Tag):
			href = anchor.get("href", "")
			if EMPLOYEE_PROFILE_PATH_FRAGMENT not in href:
				continue

			employee_name = _normalize_space(anchor.get_text(" ", strip=True))
			if not employee_name or employee_name in seen_names:
				continue

			seen_names.add(employee_name)
			profile_url = urljoin(MII_BASE_URL, href)
			employees.append(
				Employee(
					name=employee_name,
					group=current_group,
					profile_url=profile_url,
					elaba_url="",
				)
			)

	# Pereiname pro darbuotojų URL'us su pagarbiu delsimu.
	for employee in employees:
		employee.elaba_url = _extract_elaba_url(session, employee.name, employee.profile_url)
		time.sleep(REQUEST_DELAY)

	return sorted(employees, key=lambda w: (_normalize_name_key(w.group), _normalize_name_key(w.name)))


def _extract_publication_entries(session: requests.Session, elaba_url: str) -> List[str]:
	soup = _request_soup(session, elaba_url)
	entries: List[str] = []

	for row in soup.find_all("tr"):
		cells = row.find_all("td")
		if len(cells) < 2:
			continue

		idx_text = _normalize_space(cells[0].get_text(" ", strip=True))
		if not idx_text.isdigit():
			continue

		text = _normalize_space(cells[1].get_text(" ", strip=True))
		if text:
			entries.append(text)

	return entries


def _parse_authors_and_pub_key(publication_text: str) -> Tuple[List[str], str]:
	left = publication_text.split("//", 1)[0].strip()
	parts = [p.strip() for p in left.split(";") if p.strip()]

	author_keys: List[str] = []
	for part in parts:
		part = re.sub(r"\([^)]*\)", "", part).strip()
		if "," in part:
			surname, names = [x.strip() for x in part.split(",", 1)]
			normalized = f"{surname} {names}".strip()
		else:
			normalized = part
		author_keys.append(_normalize_name_key(normalized))

	# Priskiriame publikacijai unikalų raktą
	pub_key = _normalize_name_key(publication_text)
	return author_keys, pub_key


def collect_employees_and_matrix() -> Dict[str, Any]:
	_ensure_output_dirs()
	print("Renkami darbuotojai ir publikacijos...", flush=True)

	session = requests.Session()
	session.headers["User-Agent"] = USER_AGENT

	employees = _extract_employees(session)
	print(f"Rasta darbuotojų: {len(employees)}", flush=True)

	employee_keys: Dict[str, int] = {
		_normalize_name_key(employee.name): idx for idx, employee in enumerate(employees)
	}

	size = len(employees)
	matrix = [[0 for _ in range(size)] for _ in range(size)]
	seen_publications: set[str] = set()

	for index, employee in enumerate(employees, start=1):
		_print_status_line(f"  Apdorojamas darbuotojas {index}/{len(employees)}: {employee.name}")

		try:
			publications = _extract_publication_entries(session, employee.elaba_url)
		except requests.RequestException:
			publications = []

		for publication in publications:
			author_keys, pub_key = _parse_authors_and_pub_key(publication)
			if not pub_key or pub_key in seen_publications:
				continue
			seen_publications.add(pub_key)

			present_indices = sorted(
				{
					employee_keys[key]
					for key in author_keys
					if key in employee_keys
				}
			)

			if len(present_indices) < 2:
				continue

			for i, j in combinations(present_indices, 2):
				matrix[i][j] += 1
				matrix[j][i] += 1

		time.sleep(REQUEST_DELAY)

	print()

	print("Publikacijų matrica užpildyta.", flush=True)

	employees_payload = [asdict(employee) for employee in employees]
	print("Įrašomi cache failai...", flush=True)

	with open(os.path.join(CACHE_DIR, EMPLOYEE_CACHE_FILE), "w", encoding="utf-8") as f:
		json.dump(employees_payload, f, ensure_ascii=False, indent=2)

	np.savez_compressed(os.path.join(CACHE_DIR, MATRIX_CACHE_FILE), matrix=np.array(matrix))
	print("Surinkimas baigtas.", flush=True)

	return {
		"employees": employees_payload,
		"matrix": matrix,
	}
