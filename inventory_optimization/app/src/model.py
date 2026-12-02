"""Модель планирования запаса в нормированных денежных единицах."""
from dataclasses import dataclass
from math import isclose, isfinite


def number(value, name, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f'{name}: ожидается число от {low} до {high}')
    return float(value)


@dataclass(frozen=True)
class Problem:
    capacity: float
    min_order: float
    setup: float
    holding: float
    shortage: float
    scenarios: tuple

    @classmethod
    def from_json(cls, data):
        fields = {'capacity', 'min_order', 'setup', 'holding', 'shortage', 'scenarios'}
        if not isinstance(data, dict) or set(data) != fields:
            raise ValueError('Ожидаются поля: ' + ', '.join(sorted(fields)))
        cap = number(data['capacity'], 'capacity', 1, 1000)
        qmin = number(data['min_order'], 'min_order', 1, cap)
        rows = data['scenarios']
        if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
            raise ValueError('scenarios: нужен список из 1–100 сценариев')
        scenarios = []
        for i, row in enumerate(rows, 1):
            if not isinstance(row, dict) or set(row) != {'rate', 'lead', 'prob'}:
                raise ValueError(f'Сценарий {i}: ожидаются rate, lead, prob')
            rate = number(row['rate'], f'Сценарий {i}: rate', 0, 1000)
            lead = number(row['lead'], f'Сценарий {i}: lead', 0, 1000)
            prob = number(row['prob'], f'Сценарий {i}: prob', 1e-12, 1)
            scenarios.append((rate * lead, prob))
        total = sum(w for _, w in scenarios)
        if not isclose(total, 1, rel_tol=0, abs_tol=1e-9):
            raise ValueError('Вероятности сценариев должны суммироваться в 1')
        return cls(cap, qmin, number(data['setup'], 'setup', 1e-6, 1000),
                   number(data['holding'], 'holding', 0, 1000),
                   number(data['shortage'], 'shortage', 0, 1000),
                   tuple((x, w / total) for x, w in scenarios))

    def weights(self, mode):
        if mode == 'expected':
            return self.scenarios
        if mode == 'worst':
            return ((max(x for x, _ in self.scenarios), 1.0),)
        raise ValueError('Неизвестный режим')

    def cost(self, q, mode):
        s = self.capacity - q
        deficit = sum(w * max(0, x - s) for x, w in self.weights(mode))
        return self.setup / q + self.holding * q / 2 + self.shortage * deficit

    def check(self, q, s):
        return {'minimum_order': isfinite(q) and q >= self.min_order,
                'nonnegative_reserve': isfinite(s) and s >= 0,
                'capacity': q + s <= self.capacity + 1e-9}
