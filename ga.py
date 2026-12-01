import numpy as np
from dataclasses import dataclass
from typing import Callable
from time import perf_counter


# Арифметическое скрещивание
def arithmetic_crossover(a, b, rng):
    alpha = rng.uniform(0, 1)

    c1 = alpha * a + (1 - alpha) * b
    c2 = (1 - alpha) * a + alpha * b

    return c1, c2


# Имитация бинарного скрещивания (SBX)
def sbx_crossover(a, b, rng, eta_c=10):
    q = rng.random(a.size)

    beta = np.where(
        q <= 0.5,
        (2 * q) ** (1 / (eta_c + 1)),
        (1 / (2 * (1 - q))) ** (1 / (eta_c + 1))
    )

    c1 = 0.5 * ((1 + beta) * a + (1 - beta) * b)
    c2 = 0.5 * ((1 - beta) * a + (1 + beta) * b)

    return c1, c2


# Гауссова мутация
def gaussian_mutation(x, lower, upper, rng):
    d = x.size
    probability = 1 / d
    sigma = 0.07 * (upper - lower)

    mask = rng.random(d) < probability
    noise = rng.normal(0, sigma, size=d)

    return x + mask * noise


# Проекция на допустимые границы
def project_bounds(x, lower, upper):
    return np.clip(x, lower, upper)

# Равномерная инициализация популяции
def uniform_initialization(n, lower, upper, rng):
    return rng.uniform(
        lower, upper,
        size=(n, lower.size)
    )


# Турнирный отбор с возвращением
def tournament_selection(fitness, rng, k=3):
    candidates = rng.choice(
        len(fitness),
        size=k,
        replace=True
    )

    best_fitness = np.max(fitness[candidates])
    winners = candidates[fitness[candidates] == best_fitness]

    return int(np.min(winners))


# Усечённое замещение родителей и потомков
def plus_replacement(population, offspring,
                     parent_fitness, offspring_fitness):

    candidates = np.concatenate(
        (population, offspring), axis=0
    )

    fitness = np.concatenate(
        (parent_fitness, offspring_fitness)
    )

    n = len(population)

    indices = np.argsort(-fitness, kind="stable")[:n]

    return candidates[indices], fitness[indices], indices


# Конфигурация операторов генетического алгоритма
@dataclass(frozen=True)
class GAConfig:
    initializer: Callable = uniform_initialization
    selection: Callable = tournament_selection
    crossover: Callable = arithmetic_crossover
    mutation: Callable = gaussian_mutation
    replacement: Callable = plus_replacement
    repair: Callable = project_bounds


# Конфигурации для сравнительного эксперимента
CONFIG_A = GAConfig(
    crossover=arithmetic_crossover
)

CONFIG_B = GAConfig(
    crossover=sbx_crossover
)
# Оценивание отдельного решения
def evaluate(x, objective, direction, constraints=None, tolerance=1e-6):
    value = float(objective(x))

    # Преобразование целевой функции в fitness
    fitness = -value if direction == "min" else value

    feasible = True
    violations = np.empty(0)
    penalty = 0.0

    # Обработка нелинейных ограничений
    if constraints is not None:
        g = np.asarray(constraints(x), dtype=float)
        violations = np.maximum(0, g)

        feasible = bool(np.all(violations <= tolerance))
        penalty = 100 * np.sum(violations ** 2)

        fitness -= penalty

    return {
        "objective": value,
        "fitness": fitness,
        "feasible": feasible,
        "violations": violations,
        "penalty": penalty
    }


# Оценивание популяции
def evaluate_population(population, objective, direction,
                        constraints=None):

    return [
        evaluate(x, objective, direction, constraints)
        for x in population
    ]


# Разнообразие популяции
def population_diversity(population):
    center = np.mean(population, axis=0)

    return float(
        np.mean(np.sum((population - center) ** 2, axis=1))
    )


# Доля уникальных особей
def unique_share(population):
    return len(np.unique(population, axis=0)) / len(population)


# Статистика текущего поколения
def population_statistics(population, evaluations,
                          generation, n_evaluations):

    fitness = np.array([
        e["fitness"] for e in evaluations
    ])

    feasible = np.array([
        e["feasible"] for e in evaluations
    ])

    best_idx = np.argmax(fitness)

    return {
        "generation": generation,
        "best_fitness": float(fitness[best_idx]),
        "mean_fitness": float(np.mean(fitness)),
        "best_objective": evaluations[best_idx]["objective"],
        "diversity": population_diversity(population),
        "unique_share": unique_share(population),
        "feasible_share": float(np.mean(feasible)),
        "n_evaluations": n_evaluations
    }
# Универсальный генетический алгоритм
def genetic_algorithm(
    objective,
    dimension,
    bounds,
    config=CONFIG_A,
    direction="min",
    population_size=40,
    offspring_size=40,
    generations=100,
    seed=11,
    constraints=None,
    validity=None,
    invalid_fitness=None
):
    start_time = perf_counter()
    rng = np.random.default_rng(seed)

    if direction not in ("min", "max"):
        raise ValueError("Неизвестное направление оптимизации")

    if offspring_size <= 0 or offspring_size % 2 != 0:
        raise ValueError("Число потомков должно быть положительным и чётным")

    bounds = np.asarray(bounds, dtype=float)

    if bounds.shape != (dimension, 2):
        raise ValueError("Границы не соответствуют размерности")

    lower = bounds[:, 0]
    upper = bounds[:, 1]

    # История и архив решений
    history = []
    trace = []
    population_history = []
    best_path = []
    feasible_path = []

    best = None
    best_feasible = None
    n_evaluations = 0

    # Оценивание новых решений и обновление архива
    def assess(points, generation):
        nonlocal best, best_feasible, n_evaluations

        evaluations = evaluate_population(
            points, objective, direction, constraints
        )

        for x, e in zip(points, evaluations):

            # Дополнительная проверка допустимости
            if validity is not None and not validity(x):
                e["feasible"] = False

                e["fitness"] = (
                    invalid_fitness
                    if invalid_fitness is not None
                    else -np.inf
                )

            # Обработка некорректных численных значений
            if not np.isfinite(e["fitness"]):
                e["fitness"] = -np.inf
                e["feasible"] = False

            # Лучшее решение по fitness
            if best is None or e["fitness"] > best["fitness"]:
                best = {"x": x.copy(), **e}

            # Лучшее допустимое решение по целевой функции
            if e["feasible"]:
                if best_feasible is None:
                    best_feasible = {"x": x.copy(), **e}
                else:
                    improved = (
                        e["objective"] < best_feasible["objective"]
                        if direction == "min"
                        else e["objective"] > best_feasible["objective"]
                    )

                    if improved:
                        best_feasible = {"x": x.copy(), **e}

        n_evaluations += len(points)

        trace.append({
            "generation": generation,
            "points": points.copy(),
            "evaluations": evaluations
        })

        return evaluations

    # Сохранение состояния поколения
    def record(generation):
        history.append(
            population_statistics(
                population,
                evaluations,
                generation,
                n_evaluations
            )
        )

        population_history.append(population.copy())
        best_path.append(best["x"].copy())

        feasible_path.append(
            best_feasible["x"].copy()
            if best_feasible is not None
            else np.full(dimension, np.nan)
        )

    # Инициализация
    population = config.initializer(
        population_size, lower, upper, rng
    )

    population = np.array([
        config.repair(x, lower, upper)
        for x in population
    ])

    evaluations = assess(population, generation=0)
    record(generation=0)

    # Основной цикл эволюционного поиска
    for generation in range(1, generations + 1):

        parent_fitness = np.array([
            e["fitness"] for e in evaluations
        ])

        offspring = []

        # Отбор, скрещивание и мутация
        for _ in range(offspring_size // 2):

            i = config.selection(parent_fitness, rng)
            j = config.selection(parent_fitness, rng)

            c1, c2 = config.crossover(
                population[i],
                population[j],
                rng
            )

            for child in (c1, c2):

                child = config.mutation(
                    child, lower, upper, rng
                )

                child = config.repair(
                    child, lower, upper
                )

                offspring.append(child)

        offspring = np.asarray(offspring)

        # Оценивание потомков
        offspring_evaluations = assess(
            offspring, generation
        )

        offspring_fitness = np.array([
            e["fitness"] for e in offspring_evaluations
        ])

        # Замещение популяции
        population, _, indices = config.replacement(
            population,
            offspring,
            parent_fitness,
            offspring_fitness
        )

        combined_evaluations = (
            evaluations + offspring_evaluations
        )

        evaluations = [
            combined_evaluations[i] for i in indices
        ]

        # Сохранение результатов поколения
        record(generation)

    # Итоговые результаты
    return {
        "seed": seed,
        "best": best,
        "best_feasible": best_feasible,
        "population": population,
        "evaluations": evaluations,
        "history": history,
        "trace": trace,
        "population_history": population_history,
        "best_path": np.asarray(best_path),
        "feasible_path": np.asarray(feasible_path),
        "n_evaluations": n_evaluations,
        "elapsed_time": perf_counter() - start_time
    }