# Оптимизация размера заказа и страхового запаса

Учебный проект по задаче № 5. Файловый решатель сравнивает метод множителей Лагранжа и метод ломаных при математическом ожидании затрат и при минимаксе. Игрового режима нет.

```text
cd inventory_optimization
python -m app.src.cli app/data/example.json result.json
python -m unittest discover -s app/tests -v
```

- [Анализ](docs/01_analysis.md) · [Модель](docs/02_formulation.md) · [Методы](docs/03_solution_scheme.md) · [Алгоритмы](docs/04_algorithm.md)
- [Приложение](app/README.md) · [Пример](docs/05_example.md) · [Выводы](docs/06_conclusion.md)
- [ПрИС: дизайн-документ](docs/design/design-document.md)

Версия 1.0: два метода, два критерия риска, JSON-отчёт и учебный пример. История по папке: `git log -- inventory_optimization` из корня репозитория.
