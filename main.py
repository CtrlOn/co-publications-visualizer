from data_collector import collect_employees_and_matrix


def main() -> None:
	data = collect_employees_and_matrix()
	employee_count = len(data["employees"])
	print(f"Surinkta darbuotoju: {employee_count}")
	print("Irasyti failai: cache/employees_data.json, cache/publication_matrix.json, output/co_publication_matrix.csv")


if __name__ == "__main__":
	main()
