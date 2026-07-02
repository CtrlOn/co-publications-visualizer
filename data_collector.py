import json
import os
import re
import shutil
import time
import unicodedata
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any, Dict, List, Tuple
from urllib.parse import quote_plus, urljoin

import numpy as np
import requests
from bs4 import BeautifulSoup

from config import (
	CACHE_DIR,
	EMPLOYEE_CACHE_FILE,
	MATRIX_CACHE_FILE,
	OUTPUT_DIR,
	REQUEST_DELAY,
	REQUEST_TIMEOUT,
	USER_AGENT,
)

MII_BASE_URL = "https://www.mii.lt"
STAFF_URL = f"{MII_BASE_URL}/struktura/darbuotojai/"
ELABA_BASE_URL = "https://elaba.mb.vu.lt/dmsti/"

PROFILE_GROUP_PATTERN = re.compile(
	r"Padalinys\s*:?(?:\s+)?(.+?(?:grupė|laboratorija))",
	re.IGNORECASE,
)


@dataclass
class Employee:
	full_name: str
	group: str
	profile_url: str
	elaba_url: str = ""
	author_aliases: Tuple[str, ...] = ()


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


def _collect_profile_urls(session: requests.Session) -> List[Tuple[str, str]]:
	soup = _request_soup(session, STAFF_URL)
	hrefs: List[Tuple[str, str]] = []
	seen: set[str] = set()

	for table in soup.find_all("table"):
		for anchor in table.find_all("a", href=True):
			href = anchor.get("href", "")
			if "/struktura/darbuotojai/" not in href:
				continue
			if href == "/struktura/darbuotojai/":
				continue

			full_url = urljoin(MII_BASE_URL, href)
			if full_url in seen:
				continue

			name = _normalize_space(anchor.get_text(" ", strip=True))
			if not name:
				continue

			seen.add(full_url)
			hrefs.append((name, full_url))

	return hrefs


def _extract_profile_group(session: requests.Session, profile_url: str) -> str:
	try:
		soup = _request_soup(session, profile_url)
		text = _normalize_space(soup.get_text(" ", strip=True))
		match = PROFILE_GROUP_PATTERN.search(text)
		if not match:
			return ""
		return _normalize_space(match.group(1))
	except requests.RequestException:
		return ""


def _extract_profile_author_alias(session: requests.Session, profile_url: str) -> str:
	try:
		soup = _request_soup(session, profile_url)
		meta = soup.find("meta", attrs={"name": "author"})
		if meta and meta.get("content"):
			content = _normalize_space(meta.get("content", ""))
			parts = content.split()
			if len(parts) >= 2:
				return _normalize_space(f"{' '.join(parts[1:])} {parts[0]}")
			return content

		title_tag = soup.find("title")
		if title_tag:
			title_text = _normalize_space(title_tag.get_text(" ", strip=True))
			if " - " in title_text:
				title_text = title_text.split(" - ", 1)[0].strip()
			return title_text
	except requests.RequestException:
		return ""

	return ""


def _build_elaba_url(full_name: str) -> str:
	parts = full_name.split()
	if len(parts) >= 2:
		author_q = f"{' '.join(parts[1:])} {parts[0]}"
	else:
		author_q = full_name
	return f"{ELABA_BASE_URL}?aut={quote_plus(author_q)}"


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


def _parse_authors(publication_text: str) -> List[str]:
	left = publication_text.split("//", 1)[0].strip()
	left = left.split(".", 1)[0].strip()
	parts = [part.strip() for part in left.split(";") if part.strip()]
	author_keys: List[str] = []

	for part in parts:
		part = re.sub(r"\([^)]*\)", "", part).strip()
		if "," in part:
			surname, names = [piece.strip() for piece in part.split(",", 1)]
			normalized = f"{surname} {names}".strip()
		else:
			normalized = part
		author_keys.append(_normalize_name_key(normalized))

	return author_keys


def _build_publication_status(session: requests.Session, employee: Employee, name_to_index: Dict[str, int]) -> Tuple[bool, int]:
	try:
		publications = _extract_publication_entries(session, employee.elaba_url)
	except requests.RequestException:
		publications = []

	seen_other_staff: set[str] = set()
	self_keys = {
		_normalize_name_key(employee.full_name),
		*{_normalize_name_key(alias) for alias in employee.author_aliases if alias},
	}

	for publication in publications:
		author_keys = set(_parse_authors(publication))
		if not self_keys.intersection(author_keys):
			continue

		for key in author_keys:
			if key in self_keys or key not in name_to_index:
				continue
			seen_other_staff.add(key)

	return True, len(seen_other_staff)


def _publication_key(publication_text: str) -> str:
	return _normalize_name_key(publication_text)


def _build_coauthorship_matrix(session: requests.Session, employees: List[Employee]) -> np.ndarray:
	name_to_index: Dict[str, int] = {
		_normalize_name_key(employee.full_name): index for index, employee in enumerate(employees)
	}
	for index, employee in enumerate(employees):
		for alias in employee.author_aliases:
			alias_key = _normalize_name_key(alias)
			name_to_index.setdefault(alias_key, index)

	matrix = np.zeros((len(employees), len(employees)), dtype=float)
	seen_publications: set[str] = set()

	for employee in employees:
		employee.elaba_url = _build_elaba_url(employee.full_name)

	for index, employee in enumerate(employees, start=1):
		_, encounter_count = _build_publication_status(session, employee, name_to_index)
		_print_status_line(f"  ELABA {index}/{len(employees)}: {employee.full_name} | {employee.elaba_url} ({encounter_count} rasta koautorių)")
		try:
			publications = _extract_publication_entries(session, employee.elaba_url)
		except requests.RequestException:
			publications = []

		for publication in publications:
			pub_key = _publication_key(publication)
			if not pub_key or pub_key in seen_publications:
				continue
			seen_publications.add(pub_key)

			author_keys = _parse_authors(publication)
			present_indices = sorted(
				{
					name_to_index[key]
					for key in author_keys
					if key in name_to_index
					}
			)

			if len(present_indices) < 2:
				continue

			weight = 1.0 / len(present_indices)
			for left_index, right_index in combinations(present_indices, 2):
				matrix[left_index, right_index] += weight
				matrix[right_index, left_index] += weight

		time.sleep(REQUEST_DELAY)

	print()
	return matrix


def _prune_zero_rows_and_columns(matrix: np.ndarray) -> np.ndarray:
	if matrix.size == 0:
		return matrix

	keep_indices = np.flatnonzero(matrix.sum(axis=1) > 0)
	if len(keep_indices) == len(matrix):
		return matrix

	return matrix[np.ix_(keep_indices, keep_indices)]


def collect_employees_and_matrix() -> Dict[str, Any]:
	_ensure_output_dirs()
	print("Ieskoma darbuotoju... (gali uztrukti)", flush=True)

	session = requests.Session()
	session.headers["User-Agent"] = USER_AGENT

	hrefs = _collect_profile_urls(session)
	print(f"Rasta darbuotoju: {len(hrefs)}", flush=True)

	employees: List[Employee] = []
	for full_name, profile_url in hrefs:
		group_name = _extract_profile_group(session, profile_url)
		if not group_name:
			continue

		author_alias = _extract_profile_author_alias(session, profile_url)
		aliases = (author_alias,) if author_alias else ()
		employees.append(Employee(full_name=full_name, group=group_name, profile_url=profile_url, author_aliases=aliases))

	print(f"Rasta darbuotoju su padaliniais: {len(employees)}", flush=True)
	matrix = _build_coauthorship_matrix(session, employees)
	keep_indices = np.flatnonzero(matrix.sum(axis=1) > 0) if matrix.size else np.array([], dtype=int)
	if len(keep_indices) != len(employees):
		keep_set = {int(index) for index in keep_indices}
		employees = [employee for index, employee in enumerate(employees) if index in keep_set]
		matrix = matrix[np.ix_(keep_indices, keep_indices)] if matrix.size else matrix
	else:
		matrix = _prune_zero_rows_and_columns(matrix)

	employees_payload = []
	for employee in employees:
		payload = asdict(employee)
		payload["name"] = employee.full_name
		employees_payload.append(payload)
	with open(os.path.join(CACHE_DIR, EMPLOYEE_CACHE_FILE), "w", encoding="utf-8") as f:
		json.dump(employees_payload, f, ensure_ascii=False, indent=2)

	np.savez_compressed(os.path.join(CACHE_DIR, MATRIX_CACHE_FILE), matrix=matrix)
	print("Pildoma talpykla", flush=True)

	return {
		"employees": employees_payload,
		"matrix": matrix,
	}


def main() -> None:
	collect_employees_and_matrix()


if __name__ == "__main__":
	main()
