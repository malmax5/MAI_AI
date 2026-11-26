from pathlib import Path
import subprocess
import sys
import time


PROJECT_DIR = Path(__file__).resolve().parent
NOTEBOOKS = [
    "lab1_knn.ipynb",
    "lab2_linear_models.ipynb",
    "lab3_decision_tree.ipynb",
    "lab4_random_forest.ipynb",
    "lab5_gradient_boosting.ipynb",
    "final_comparison.ipynb",
]


def run_notebook(filename):
    notebook_path = PROJECT_DIR / filename
    if not notebook_path.is_file():
        raise FileNotFoundError(f"Не найден ноутбук: {notebook_path}")

    print(f"\n{'=' * 72}")
    print(f"Запуск: {filename}")
    print(f"{'=' * 72}", flush=True)
    started_at = time.perf_counter()

    command = [
        sys.executable,
        "-m",
        "jupyter",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--inplace",
        "--ExecutePreprocessor.timeout=-1",
        filename,
    ]
    subprocess.run(command, cwd=PROJECT_DIR, check=True)

    elapsed = time.perf_counter() - started_at
    print(f"Завершено: {filename} ({elapsed:.1f} с)")


def main():
    print(f"Рабочая папка: {PROJECT_DIR}")
    print("Ноутбуки будут выполнены последовательно с сохранением результатов.")

    total_started_at = time.perf_counter()
    for filename in NOTEBOOKS:
        try:
            run_notebook(filename)
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            print(f"\nОшибка при выполнении {filename}: {error}", file=sys.stderr)
            print("Выполнение остановлено. Исправьте ошибку и запустите скрипт повторно.", file=sys.stderr)
            return 1

    total_elapsed = time.perf_counter() - total_started_at
    print(f"\nВсе ноутбуки успешно выполнены за {total_elapsed:.1f} с.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
