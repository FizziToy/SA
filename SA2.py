import math
import random
import matplotlib.pyplot as plt

coords = [
    (20.3, 1.0),
    (29.0, 16.6),
    (21.0, 13.6),
    (26.0, 4.0),
    (22.0, 6.6),
    (20.0, 5.0),
    (22.3, 3.3),
    (22.8, 14.0),
    (28.3, 12.6),
    (16.6, 15.6),
    (37.0, 13.3),
    (28.3, 9.3),
    (24.6, 13.0),
    (14.1, 12.8),
    (13.3, 5.0),
    (15.0, 10.0),
    (8.33, 7.6),
    (6.33, 13.3),
    (5.00, 18.0),
    (17.33, 11.3)
]

N = len(coords)
START_CITY = 0                    
GENES = list(range(1, N))          

dist_matrix = [[0.0 for _ in range(N)] for _ in range(N)]

for i in range(N):
    for j in range(N):
        x1, y1 = coords[i]
        x2, y2 = coords[j]
        dist_matrix[i][j] = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def route_distance(route):
    """
    route — перестановка міст без початкового міста.
    Повний маршрут: 1 -> route -> 1.
    """
    full_route = [START_CITY] + route + [START_CITY]
    total = 0.0

    for i in range(len(full_route) - 1):
        total += dist_matrix[full_route[i]][full_route[i + 1]]

    return total


def route_to_text(route):
    """
    Перетворення маршруту в людський вигляд: 1 -> ... -> 1
    """
    full_route = [START_CITY] + route + [START_CITY]
    return " -> ".join(str(city + 1) for city in full_route)


def greedy_route():
    unused = set(GENES)
    current = START_CITY
    route = []

    while unused:
        next_city = min(unused, key=lambda city: dist_matrix[current][city])
        route.append(next_city)
        unused.remove(next_city)
        current = next_city

    return route


def cycle_crossover(parent1, parent2):
    size = len(parent1)

    child1 = [None] * size
    child2 = [None] * size

    visited = [False] * size
    cycle_number = 0

    position_in_parent1 = {value: index for index, value in enumerate(parent1)}

    while not all(visited):
        start_index = next(i for i, value in enumerate(visited) if not value)
        index = start_index
        cycle = []

        while not visited[index]:
            visited[index] = True
            cycle.append(index)

            value_from_parent2 = parent2[index]
            index = position_in_parent1[value_from_parent2]

        cycle_number += 1

        for i in cycle:
            if cycle_number % 2 == 1:
                child1[i] = parent1[i]
                child2[i] = parent2[i]
            else:
                child1[i] = parent2[i]
                child2[i] = parent1[i]

    return child1, child2


def order_crossover(parent1, parent2):
    size = len(parent1)
    k1, k2 = sorted(random.sample(range(size), 2))
    k2 += 1

    def create_child(base_parent, second_parent):
        child = [None] * size

        child[k1:k2] = base_parent[k1:k2]

        remaining = [gene for gene in second_parent if gene not in child]

        positions = list(range(k2, size)) + list(range(0, k1))

        for pos, gene in zip(positions, remaining):
            child[pos] = gene

        return child

    child1 = create_child(parent1, parent2)
    child2 = create_child(parent2, parent1)

    return child1, child2


def maximal_preservative_crossover(parent1, parent2):
    size = len(parent1)
    k1, k2 = sorted(random.sample(range(size), 2))
    k2 += 1

    segment1 = parent1[k1:k2]
    child1 = segment1 + [gene for gene in parent2 if gene not in segment1]

    segment2 = parent2[k1:k2]
    child2 = segment2 + [gene for gene in parent1 if gene not in segment2]

    return child1, child2


def pmx_one_child(parent1, parent2, k1, k2):
    size = len(parent1)
    child = [None] * size

    child[k1:k2] = parent1[k1:k2]

    for i in range(k1, k2):
        gene = parent2[i]

        if gene not in child:
            position = i

            while True:
                mapped_gene = parent1[position]
                position = parent2.index(mapped_gene)

                if child[position] is None:
                    child[position] = gene
                    break

    for i in range(size):
        if child[i] is None:
            child[i] = parent2[i]

    return child


def partially_mapped_crossover(parent1, parent2):
    size = len(parent1)
    k1, k2 = sorted(random.sample(range(size), 2))
    k2 += 1

    child1 = pmx_one_child(parent1, parent2, k1, k2)
    child2 = pmx_one_child(parent2, parent1, k1, k2)

    return child1, child2

def encode_ordinal(permutation):
    
    remaining = sorted(permutation)
    code = []

    for gene in permutation:
        index = remaining.index(gene)
        code.append(index)
        remaining.pop(index)

    return code


def decode_ordinal(code, elements):
    
    remaining = sorted(elements)
    permutation = []

    for index in code:
        permutation.append(remaining.pop(index))

    return permutation


def ordered_representation_crossover(parent1, parent2):
    
    size = len(parent1)

    code1 = encode_ordinal(parent1)
    code2 = encode_ordinal(parent2)

    point = random.randint(1, size - 1)

    child_code1 = code1[:point] + code2[point:]
    child_code2 = code2[:point] + code1[point:]

    child1 = decode_ordinal(child_code1, parent1)
    child2 = decode_ordinal(child_code2, parent1)

    return child1, child2


def mutate(route, mutation_rate):
    new_route = route[:]

    if random.random() >= mutation_rate:
        return new_route

    i, j = sorted(random.sample(range(len(new_route)), 2))

    mutation_type = random.choice(["swap", "inversion", "insertion"])

    if mutation_type == "swap":
        new_route[i], new_route[j] = new_route[j], new_route[i]

    elif mutation_type == "inversion":
        new_route[i:j + 1] = reversed(new_route[i:j + 1])

    elif mutation_type == "insertion":
        fragment = new_route[i:j + 1]
        rest = new_route[:i] + new_route[j + 1:]

        insert_position = random.randint(0, len(rest))
        new_route = rest[:insert_position] + fragment + rest[insert_position:]

    return new_route


def create_initial_population(population_size):
    population = []

    population.append(greedy_route())

    while len(population) < population_size:
        individual = GENES[:]
        random.shuffle(individual)
        population.append(individual)

    return population


def tournament_selection(population, scores, tournament_size):
    indexes = random.sample(range(len(population)), tournament_size)
    best_index = min(indexes, key=lambda i: scores[i])
    return population[best_index]


def genetic_algorithm(
    crossover_function,
    seed=1,
    population_size=300,
    generations=1000,
    elite_size=6,
    mutation_rate=0.30,
    tournament_size=4
):
    random.seed(seed)

    population = create_initial_population(population_size)
    scores = [route_distance(individual) for individual in population]

    best_index = min(range(population_size), key=lambda i: scores[i])
    best_route = population[best_index][:]
    best_distance = scores[best_index]

    history = [best_distance]

    for generation in range(generations):
        sorted_indexes = sorted(range(population_size), key=lambda i: scores[i])

        new_population = []

        for i in sorted_indexes[:elite_size]:
            new_population.append(population[i][:])

        while len(new_population) < population_size:
            parent1 = tournament_selection(population, scores, tournament_size)
            parent2 = tournament_selection(population, scores, tournament_size)

            child1, child2 = crossover_function(parent1, parent2)

            child1 = mutate(child1, mutation_rate)
            child2 = mutate(child2, mutation_rate)

            new_population.append(child1)

            if len(new_population) < population_size:
                new_population.append(child2)

        population = new_population
        scores = [route_distance(individual) for individual in population]

        current_best_index = min(range(population_size), key=lambda i: scores[i])
        current_best_distance = scores[current_best_index]

        if current_best_distance < best_distance:
            best_distance = current_best_distance
            best_route = population[current_best_index][:]

        history.append(best_distance)

    return best_route, best_distance, history


def plot_route(route, title):
    full_route = [START_CITY] + route + [START_CITY]

    x = [coords[city][0] for city in full_route]
    y = [coords[city][1] for city in full_route]

    plt.figure(figsize=(7, 6))
    plt.plot(x, y, marker="o")

    for i, (cx, cy) in enumerate(coords):
        plt.text(cx + 0.15, cy + 0.15, str(i + 1), fontsize=9)

    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.show()


methods = {
    "Cycle Crossover, CX": cycle_crossover,
    "Order Crossover, OX": order_crossover,
    "Maximal Preservative Crossover, MPX": maximal_preservative_crossover,
    "Partially-Mapped Crossover, PMX": partially_mapped_crossover,
    "Впорядковане представлення": ordered_representation_crossover
}

results = {}

for method_name, crossover_func in methods.items():
    best_route, best_distance, history = genetic_algorithm(crossover_func)

    results[method_name] = {
        "route": best_route,
        "distance": best_distance,
        "history": history
    }

print("\nРЕЗУЛЬТАТИ РОЗВ'ЯЗАННЯ ЗАДАЧІ КОМІВОЯЖЕРА")
print("=" * 80)

for method_name, data in results.items():
    print(f"\nМетод: {method_name}")
    print(f"Довжина маршруту: {data['distance']:.3f}")
    print(f"Маршрут: {route_to_text(data['route'])}")

plt.figure(figsize=(9, 6))

for method_name, data in results.items():
    plt.plot(data["history"], label=method_name)

plt.title("Збіжність генетичного алгоритму")
plt.xlabel("Покоління")
plt.ylabel("Найкраща довжина маршруту")
plt.grid(True)
plt.legend()
plt.show()

for method_name, data in results.items():
    title = f"{method_name}\nДовжина маршруту = {data['distance']:.3f}"
    plot_route(data["route"], title)