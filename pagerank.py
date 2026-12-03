import argparse
import json
import logging
import sys
from math import fsum, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from pagerank_job import PageRankIteration


# чтение списка ребер и создание списков исходящих соседей
def read_graph(path):
    graph = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            if len(fields) > 2:
                raise ValueError(f"{path}:{line_number}: expected NODE or SOURCE TARGET")
            source = fields[0]
            # впервые встречающаяся вершина добавляется с пустым множеством 
            graph.setdefault(source, set())
            if len(fields) == 2:
                target = fields[1]
                graph[source].add(target)
                graph.setdefault(target, set())
    if not graph:
        raise ValueError("The input graph has no vertices")
    return {node: sorted(neighbors) for node, neighbors in graph.items()}


# Запуск итераций. Конец означает, что достигнут заданный минимум разницы 
# сумм начальных и конечных рангов, или достижение лимита итераций
def pagerank(graph, alpha, tolerance, max_iterations):
    count = len(graph)
    ranks = dict.fromkeys(graph, 1 / count)
    dangling = [node for node, neighbors in graph.items() if not neighbors]

    # Храним состояние итераций во временном каталоге
    with TemporaryDirectory(prefix="pagerank-") as directory:
        state = Path(directory) / "state.jsonl"
        protocol = PageRankIteration.INPUT_PROTOCOL()
        with state.open("wb") as stream:
            for node, neighbors in graph.items():
                stream.write(protocol.write(node, [neighbors, ranks[node]]) + b"\n")

        for iteration in range(1, max_iterations + 1):
            # Суммируем текущие ранги вершин
            mass = fsum(ranks[node] for node in dangling)
            base = (1 - alpha + alpha * mass) / count
            # Передаём заданию режим inline, параметры формулы и путь к текущему состоянию.
            job = PageRankIteration(args=[
                "-r", "inline", "--no-conf", "--alpha", str(alpha),
                "--base-rank", str(base), str(state),
            ])
            updated = {}
            # Создание исполнитель задания
            with job.make_runner() as runner:
                # MapReduce выполняется локально в текущем процессе
                runner.run()
                # Cтарое состояние заменяется после того, как задание прочитало вход
                with state.open("wb") as stream:
                    for node, record in job.parse_output(runner.cat_output()):
                        stream.write(protocol.write(node, record) + b"\n")
                        updated[node] = record[1]
            if updated.keys() != ranks.keys():
                raise RuntimeError("MapReduce output changed the set of vertices")
            # Здесь суммируются абсолютные разности старых и новых рангов
            delta = fsum(abs(updated[node] - ranks[node]) for node in ranks)
            ranks = updated
            if delta <= tolerance:
                return ranks, iteration, delta

    raise RuntimeError(f"No convergence in {max_iterations} iterations (L1 change {delta:.3g})")


def main():
    logging.getLogger("mrjob.conf").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description="Compute PageRank using iterative MRJob.")
    parser.add_argument("graph", type=Path)
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--max-iterations", type=int, default=200)
    args = parser.parse_args()
    if not 0 <= args.alpha < 1:
        parser.error("--alpha must be in [0, 1)")
    if not isfinite(args.tolerance) or args.tolerance <= 0 or args.max_iterations < 1:
        parser.error("expected a positive finite tolerance and a positive iteration limit")

    try:
        graph = read_graph(args.graph)
        ranks, iterations, delta = pagerank(
            graph, args.alpha, args.tolerance, args.max_iterations
        )
        print(f"Iterations: {iterations}, L1 change: {delta:.3g}", file=sys.stderr)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(json.dumps(ranks, indent=2, sort_keys=True, ensure_ascii=True))


if __name__ == "__main__":
    main()
