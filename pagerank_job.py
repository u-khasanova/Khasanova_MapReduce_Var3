from math import fsum

from mrjob.job import MRJob
from mrjob.protocol import JSONProtocol


# один запуск -- одна итерация PageRank
class PageRankIteration(MRJob):
    # на входе и выходе словарь
    # { вершина: [список соседей, ранг на данной итерации] }
    INPUT_PROTOCOL = OUTPUT_PROTOCOL = JSONProtocol

    def configure_args(self):
        super().configure_args()
        # начальное значение ранга для всех вершин:
        # (1 − alpha) / N + alpha * M / N, где M — ранг вершин без исходящих ребер
        self.add_passthru_arg("--base-rank", type=float, required=True)
        # alpha -- коэффициент затухания
        self.add_passthru_arg("--alpha", type=float, required=True)

    def mapper(self, node, state):
        neighbors, rank = state
        yield node, ["neighbors", neighbors]
        # доли по ребрам отправляют только вершины с исходящими соседями
        if neighbors:
            share = rank / len(neighbors)
            # ключом сообщения становится вершина, в которую ведет, с определенным выше рангом
            for neighbor in neighbors:
                yield neighbor, ["share", share]

    def reducer(self, node, messages):
        neighbors = None

        # генератор сохраняет список вершин и передает в fsum только доли ранга
        def shares():
            nonlocal neighbors
            # kind — метка сообщения, value — список соседей или доля ранга
            for kind, value in messages:
                if kind == "neighbors":
                    neighbors = value
                else:
                    yield value

        # новый ранг — начальный ранг плюс сумма долей, умноженная на коэффициент затухания
        rank = self.options.base_rank + self.options.alpha * fsum(shares())
        if neighbors is None:
            raise ValueError(f"Missing neighborhood list for {node!r}")
        yield node, [neighbors, rank]


if __name__ == "__main__":
    PageRankIteration.run()
