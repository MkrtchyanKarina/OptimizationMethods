"""
Дифференциальная эволюция + имитация отжига (DE + SA), вариант № 18.
Автор: <Фамилия И. О.>, группа <...>.

Обязательный интерфейс (не менять):
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict

Возвращаемый словарь:
    x         — np.ndarray shape (2,) — найденная точка (обязательно)
    f         — float — значение f(x) (обязательно)
    nfe       — int — число вычислений f (обязательно)
    history   — list[float] — лучшее значение после каждого вычисления f (для графика сходимости)
    switches  — list[(int, str)] — моменты переключения методов: (nfe, "название этапа")
    snapshots — list[(int, str, np.ndarray)] — положения популяции/роя: (nfe, подпись, точки (n, 2))

Правила:
  * все компоненты гибрида — собственная реализация; scipy.optimize и другие готовые оптимизаторы запрещены;
  * не импортируйте functions.py и не используйте известный минимум: метод знает только f и bounds;
  * никакой печати и рисования внутри optimize (это искажает время);
  * все случайные числа — только из rng = np.random.default_rng(seed);
  * не превышать max_nfe: на битве лишнее вычисление прерывает запуск (запуск — неуспешный);
  * параметры метода задаются значениями по умолчанию ниже и на защите не меняются.
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    mode="hybrid",  # hybrid — DE + SA, de — обычная DE, sa — обычный отжиг
    pop_size=50,    # Размер популяции
    F=0.8,          # Фактор мутации (обычно от 0.4 до 1.0)
    CR=0.7,         # Вероятность кроссовера (от 0.0 до 1.0)
    tol=0.0,        # Порог остановки по разбросу значений функции (0 — отключен)
    F_end=0.4,      # Фактор мутации в конце охлаждения
    CR_end=0.3,     # Вероятность кроссовера в конце охлаждения
    temp_ratio=1e-12,  # Конечная температура как доля начальной
    sa_step=0.1,    # Начальный шаг отжига как доля ширины области
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []
        self.best_path = []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
            self.best_path.append(self.best_x)
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots,
                "best_path": self.best_path}


# ------------------------------------------------------------- правило отжига
def metropolis(delta_energy, temp, rng):
    # Если новое решение не хуже ИЛИ срабатывает вероятность перехода
    return delta_energy <= 0 or rng.random() < np.exp(-delta_energy / temp)


# ------------------------------------------------------------- DE и гибрид DE + SA
def differential_evolution(B: Budget, rng, p):
    pop_size, F, CR, tol = p["pop_size"], p["F"], p["CR"], p["tol"]
    hybrid = p["mode"] == "hybrid"
    if pop_size < 4:
        raise ValueError("Для DE rand/1 нужны как минимум 4 точки")
    if B.left <= 0:
        return

    # 1. Инициализация: создаем случайную популяцию в заданных границах
    dim = len(B.lo)
    pop_size = min(pop_size, B.left)
    pop = rng.uniform(B.lo, B.hi, size=(pop_size, dim))
    fitness = np.array([B.eval(ind) for ind in pop])
    B.snap("старт", pop)
    midpoint_saved = False
    remaining = B.left
    if hybrid:
        # Оцениваем начальную температуру по уже вычисленным значениям популяции.
        temp_start = max(float(np.median(np.abs(fitness - np.min(fitness)))), 1e-12)
        if remaining > 0:
            B.stage("DE: отбор по Метрополису")

    # Вместо ограничения на число поколений используем бюджет вычислений f
    while B.left > 0:
        for i in range(pop_size):
            if B.left <= 0:
                break

            # Геометрическое охлаждение по бюджету; F и CR меняются вместе с ним.
            if hybrid:
                progress = (remaining - B.left) / max(1, remaining - 1)
                temp = temp_start * p["temp_ratio"] ** progress
                factor = F + progress * (p["F_end"] - F)
                cross_rate = CR + progress * (p["CR_end"] - CR)
            else:
                factor, cross_rate = F, CR

            # 2. Мутация (схема rand/1)
            # Выбираем 3 случайных различных индекса, не равных текущему i
            idxs = [idx for idx in range(pop_size) if idx != i]
            a, b, c = pop[rng.choice(idxs, 3, replace=False)]

            # Создаем мутантный вектор и обрезаем его по границам поиска
            mutant = B.clip(a + factor * (b - c))

            # 3. Кроссовер (биномиальный)
            # Гарантируем, что хотя бы один ген (j_rand) возьмется от мутанта
            cross_points = rng.random(dim) < cross_rate
            j_rand = rng.integers(0, dim)
            cross_points[j_rand] = True

            # Формируем пробный вектор (trial)
            trial = np.where(cross_points, mutant, pop[i])

            # 4. Селекция (жадный отбор или критерий Метрополиса)
            f_trial = B.eval(trial)
            delta_energy = f_trial - fitness[i]
            if f_trial <= fitness[i] or (hybrid and metropolis(delta_energy, temp, rng)):
                fitness[i] = f_trial
                pop[i] = trial

            if not midpoint_saved and B.nfe >= B.max_nfe // 2 and B.left > 0:
                B.snap("середина поиска", pop)
                midpoint_saved = True

        # Условие ранней остановки: если значения функции почти не различаются
        if tol > 0 and np.std(fitness) < tol:
            break

    B.snap("конец поиска", pop)


# ------------------------------------------------------------- отдельный отжиг для сравнения
def get_neighbor(state, step_size, B: Budget, rng):
    # Генерируем соседнее состояние небольшим случайным шагом и обрезаем по границам.
    return B.clip(state + rng.uniform(-step_size, step_size))


def simulated_annealing(B: Budget, rng, p):
    if B.left <= 0:
        return

    # Задаем случайную стартовую точку.
    current_state = rng.uniform(B.lo, B.hi)
    current_energy = B.eval(current_state)
    B.snap("старт", [current_state])
    step_size = p["sa_step"] * (B.hi - B.lo)

    # Первый сосед помогает оценить температуру и сразу участвует в отборе.
    if B.left > 0:
        neighbor = get_neighbor(current_state, step_size, B, rng)
        neighbor_energy = B.eval(neighbor)
        temp_start = max(abs(neighbor_energy - current_energy), 1e-12)
        if metropolis(neighbor_energy - current_energy, temp_start, rng):
            current_state, current_energy = neighbor, neighbor_energy

    remaining = B.left
    midpoint_saved = False
    while B.left > 0:
        # Охлаждаем систему геометрически и постепенно уменьшаем случайный шаг.
        progress = (remaining - B.left) / max(1, remaining - 1)
        temp = temp_start * p["temp_ratio"] ** progress

        # Генерируем нового кандидата и вычисляем разницу энергий (дельта).
        neighbor = get_neighbor(current_state, step_size * 0.001 ** progress, B, rng)
        neighbor_energy = B.eval(neighbor)
        delta_energy = neighbor_energy - current_energy

        # Обновляем текущее состояние; лучшее за весь запуск хранит Budget.eval.
        if metropolis(delta_energy, temp, rng):
            current_state, current_energy = neighbor, neighbor_energy

        if not midpoint_saved and B.nfe >= B.max_nfe // 2 and B.left > 0:
            B.snap("середина поиска", [current_state])
            midpoint_saved = True

    B.snap("конец поиска", [current_state])


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    if p["mode"] in ("hybrid", "sa") and not 0 < p["temp_ratio"] <= 1:
        raise ValueError("temp_ratio должен быть в интервале (0, 1]")
    if p["mode"] in ("hybrid", "de"):
        differential_evolution(B, rng, p)
    elif p["mode"] == "sa":
        simulated_annealing(B, rng, p)
    else:
        raise ValueError('mode должен быть "hybrid", "de" или "sa"')
    return B.result()
