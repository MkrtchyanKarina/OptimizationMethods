"""Допзадание ЛР-1: двойственная задача и ЦЛП (SciPy >= 1.9)."""

import argparse

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

if __package__:
    from .simplex import input_problem
else:
    from simplex import input_problem


def build_dual(problem):
    """Строит двойственную задачу в формате (тип, c, A, b, знаки, границы)."""
    direction, c, a, b, signs, free = problem
    maximize = direction == "max"
    bounds = []
    for sign in signs:
        if sign == "=":
            bounds.append((None, None))
        elif (sign == "<=") == maximize:
            bounds.append((0, None))
        else:
            bounds.append((None, 0))

    dual_signs = ["=" if unrestricted else ">=" if maximize else "<="
                  for unrestricted in free]
    return "min" if maximize else "max", b, a.T, c, dual_signs, bounds


def solve_lp(direction, c, a, b, signs, bounds):
    """Решает непрерывную задачу двойственным симплекс-методом HiGHS."""
    upper_rows, upper_rhs, equal_rows, equal_rhs = [], [], [], []
    for row, rhs, sign in zip(a, b, signs):
        if sign == "=":
            equal_rows.append(row)
            equal_rhs.append(rhs)
        else:
            factor = -1 if sign == ">=" else 1
            upper_rows.append(factor * row)
            upper_rhs.append(factor * rhs)

    return linprog(
        -c if direction == "max" else c,
        A_ub=upper_rows or None, b_ub=upper_rhs or None,
        A_eq=equal_rows or None, b_eq=equal_rhs or None,
        bounds=bounds, method="highs-ds",
    )


def solve_integer(problem):
    """Решает ЦЛП методом ветвей и отсечений HiGHS, без округления ЛП."""
    direction, c, a, b, signs, free = problem
    lower = [rhs if sign != "<=" else -np.inf for rhs, sign in zip(b, signs)]
    upper = [rhs if sign != ">=" else np.inf for rhs, sign in zip(b, signs)]
    return milp(
        -c if direction == "max" else c,
        integrality=np.ones(len(c), dtype=int),
        bounds=Bounds(np.where(free, -np.inf, 0), np.inf),
        constraints=LinearConstraint(a, lower, upper) if len(b) else None,
        options={"mip_rel_gap": 0.0},
    )


def print_model(title, direction, c, a, b, signs, bounds, variable, integer=False):
    def expression(row):
        return " ".join(f"{coef:+.8g}·{variable}{j}" for j, coef in enumerate(row, 1))

    print(f"\n{title}: {expression(c)} → {direction}")
    for row, rhs, sign in zip(a, b, signs):
        print(f"  {expression(row)} {sign} {rhs:.8g}")
    for j, (lo, hi) in enumerate(bounds, 1):
        domain = f">= {lo}" if lo is not None else f"<= {hi}" if hi is not None else "свободная"
        print(f"  {variable}{j}: {domain}" + (", целая" if integer else ""))


def print_result(result, c, variable, integer=False):
    if not result.success:
        messages = {2: "Нет допустимых решений.", 3: "Целевая функция не ограничена."}
        print(messages.get(result.status, f"Оптимум не подтверждён: {result.message}"))
        return None

    # HiGHS возвращает целые координаты с численной погрешностью.
    values = np.rint(result.x) if integer else result.x
    print(", ".join(f"{variable}{i} = {value:.8g}" for i, value in enumerate(values, 1)))
    objective = float(c @ values)
    print(f"Значение целевой функции: {objective:.8g}")
    return objective


def run(raw_problem):
    direction, c, a, b, signs, free = raw_problem
    if not c or len(a) != len(b) or len(signs) != len(b) or len(free) != len(c):
        raise ValueError("Некорректные размеры задачи.")
    c, a, b = np.asarray(c), np.asarray(a).reshape(len(b), len(c)), np.asarray(b)
    if not all(np.isfinite(v).all() for v in (c, a, b)):
        raise ValueError("Коэффициенты должны быть конечными числами.")
    if set(signs) - {"<=", ">=", "="}:
        raise ValueError("Знак ограничения должен быть <=, >= или =.")

    problem = direction, c, a, b, signs, free
    bounds = [(None if unrestricted else 0, None) for unrestricted in free]
    print_model("Прямая задача (ЛП)", direction, c, a, b, signs, bounds, "x")
    primal_value = print_result(solve_lp(direction, c, a, b, signs, bounds), c, "x")

    dual = build_dual(problem)
    print_model("Двойственная задача", *dual, "y")
    if len(b):
        dual_value = print_result(solve_lp(*dual), b, "y")
    else:
        # У двойственной задачи без переменных левая часть каждого ограничения равна нулю.
        feasible = all(rhs == 0 if sign == "=" else rhs <= 0 if sign == ">=" else rhs >= 0
                       for rhs, sign in zip(c, dual[4]))
        dual_value = 0.0 if feasible else None
        print("Пустой план, значение целевой функции: 0" if feasible else "Нет допустимых решений.")

    if primal_value is not None and dual_value is not None:
        print(f"Расхождение значений прямой и двойственной задач: {abs(primal_value - dual_value):.3g}")

    print_model("Целочисленная задача", direction, c, a, b, signs, bounds, "x", integer=True)
    integer_value = print_result(solve_integer(problem), c, "x", integer=True)
    if primal_value is not None and integer_value is not None:
        print(f"Разрыв между ЛП-релаксацией и ЦЛП: {abs(primal_value - integer_value):.8g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="пример из simplex.py")
    args = parser.parse_args()
    try:
        if args.demo:
            run(("max", [3, 1, 2, 4], [[2, 1, 1, 0], [1, 0, 1, 1], [0, 1, 0, 1]],
                 [8, 6, 4], ["<=", "=", ">="], [False] * 4))
        else:
            run(input_problem())
    except (ValueError, EOFError) as error:
        parser.exit(1, f"Ошибка ввода: {error}\n")


if __name__ == "__main__":
    main()
