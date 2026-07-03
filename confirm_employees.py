import re
import time
import unicodedata
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Tuple
from urllib.parse import quote_plus, urljoin

import numpy as np
import requests
from bs4 import BeautifulSoup

# OUT OF DATE!!!

MII_BASE_URL = "https://www.mii.lt"
STAFF_URL = f"{MII_BASE_URL}/struktura/darbuotojai/"
ELABA_BASE_URL = "https://elaba.mb.vu.lt/dmsti/"

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
REQUEST_DELAY = 0.1
REQUEST_TIMEOUT = 8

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
	# Pavardė, Vardas; Pavardė, Vardas; ... . (pasibaigia tašku)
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
	# elaba puslapis egzistuoja visada (jei vardo neranda, tai tiesiog duoda puslapį su tuščia lentele)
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
		print(f"  ELABA {index}/{len(employees)}: {employee.full_name} | {employee.elaba_url} ({encounter_count} rasta koautorių)")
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

	return matrix


def _prune_zero_rows_and_columns(matrix: np.ndarray) -> np.ndarray:
	if matrix.size == 0:
		return matrix

	keep_indices: List[int] = []
	for index in range(matrix.shape[0]):
		row_sum = int(matrix[index].sum())

		if row_sum > 0:
			keep_indices.append(index)

	if len(keep_indices) == len(matrix):
		return matrix

	return matrix[np.ix_(keep_indices, keep_indices)]


### Surenkami visi darbuotojai ir atmetimo būdų atmedami, kol atitinka visus kriterijus
def main() -> None:
	session = requests.Session()
	session.headers["User-Agent"] = USER_AGENT

	print("ieskoma darbuotoju...")
	hrefs = _collect_profile_urls(session)
	print(f"Darbuotoju kiekis: {len(hrefs)}")

	print("priskiriami padaliniai...")
	employees: List[Employee] = []
	for full_name, profile_url in hrefs:
		group_name = _extract_profile_group(session, profile_url)
		if group_name:
			author_alias = _extract_profile_author_alias(session, profile_url)
			aliases = (author_alias,) if author_alias else ()
			employees.append(Employee(full_name=full_name, group=group_name, profile_url=profile_url, author_aliases=aliases))
	print(f"Darbuotoju kiekis: {len(employees)}")

	print("Atrenkami darbuotojai su bendromis publikacijomis...")
	matrix = _build_coauthorship_matrix(session, employees)
	pruned_matrix = _prune_zero_rows_and_columns(matrix)
	print(f"Darbuotoju kiekis: {pruned_matrix.shape[0]} x {pruned_matrix.shape[1]}")
	# TODO: išsiaiškinti; su dabartine logika gaunasi 87 grand total, duodam pavyzdyje - 102

if __name__ == "__main__":
	main()