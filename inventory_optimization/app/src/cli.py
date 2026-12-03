import argparse
import json
from pathlib import Path
from time import perf_counter

from .methods import METHODS
from .model import Problem, number


def solve(problem, method, mode, tolerance=0.001, limit=20000):
    start = perf_counter()
    q, iterations, gap, status = METHODS[method](problem, mode, tolerance, limit)
    s = problem.capacity - q
    checks = problem.check(q, s)
    if not all(checks.values()):
        raise ValueError('Решатель вернул недопустимый план')
    return dict(method=method, mode=mode, order=q, reserve=s,
                criterion=problem.cost(q, mode), expected=problem.cost(q, 'expected'),
                worst=problem.cost(q, 'worst'), checks=checks, evaluations=iterations,
                seconds=perf_counter() - start, gap=gap, status=status)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Оптимизация складского запаса')
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--method', choices=[*METHODS, 'both'], default='both')
    parser.add_argument('--mode', choices=['expected', 'worst', 'both'], default='both')
    parser.add_argument('--tol', type=float, default=0.001)
    parser.add_argument('--limit', type=int, default=20000)
    args = parser.parse_args(argv)
    try:
        if args.input.resolve() == args.output.resolve() or (
                args.output.exists() and args.input.samefile(args.output)):
            raise ValueError('Входной и выходной файлы должны различаться')
        tolerance = number(args.tol, 'tol', 1e-8, 1000)
        limit = int(number(args.limit, 'limit', 0, 100000))
        problem = Problem.from_json(json.loads(args.input.read_text(encoding='utf-8-sig')))
        methods = METHODS if args.method == 'both' else [args.method]
        modes = ['expected', 'worst'] if args.mode == 'both' else [args.mode]
        results = [solve(problem, method, mode, tolerance, limit)
                   for mode in modes for method in methods]
        args.output.write_text(json.dumps({'runs': results}, indent=2, allow_nan=False) + '\n',
                               encoding='utf-8')
    except (OSError, ValueError) as error:
        parser.exit(2, f'Ошибка: {error}\n')
    print(f'Расчёт завершён: {args.output}')


if __name__ == '__main__':
    main()
