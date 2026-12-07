- [Отчет](https://github.com/MkrtchyanKarina/OptimizationMethods/blob/master/lab1/%D0%9B%D0%A0-1%20%D0%BE%D1%82%D1%87%D0%B5%D1%82.pdf)
- [Решение в файле](https://github.com/MkrtchyanKarina/OptimizationMethods/blob/master/lab1/%D1%81%D0%B8%D0%BC%D0%BF%D0%BB%D0%B5%D0%BA%D1%81%20%D0%BC%D0%B5%D1%82%D0%BE%D0%B4.pdf)
- [Решение в Excel](https://github.com/MkrtchyanKarina/OptimizationMethods/blob/master/lab1/%D0%9C%D0%B5%D1%82%D0%9E%D0%BF%D1%82%20%D0%A1%D0%B8%D0%BC%D0%BF%D0%BB%D0%B5%D0%BA%D1%81.xlsx)
- [Программное решение](https://github.com/MkrtchyanKarina/OptimizationMethods/blob/master/lab1/simplex.py)
- [Дополнительное задание: двойственная задача и ЦЛП](additional_task.py)

### Запуск дополнительного задания

```bash
python -m pip install "scipy>=1.9"
python lab1/additional_task.py --demo
python lab1/additional_task.py
```

Без `--demo` программа запрашивает коэффициенты в том же формате, что и `simplex.py`.
Из исходной задачи строится двойственная, а для ЦЛП к исходной модели добавляется
требование целочисленности всех переменных. Двойственная задача относится к
непрерывной ЛП-релаксации, а не к ЦЛП.

Для примера из первой лабораторной программа получает прямой и целочисленный план
`x = (0, 8, 0, 6)` и двойственный план `y = (1, 4, 0)`. Значения целей совпадают:
`F = 8 + 4·6 = 32` и `G = 8·1 + 6·4 + 4·0 = 32`. Поскольку оптимальный план
ЛП уже целочисленный, он также оптимален для ЦЛП.
