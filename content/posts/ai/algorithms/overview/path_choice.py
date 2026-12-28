from heapq import heappop, heappush


def choose(graph, by_cost):
    queue = [(0, "S")]
    settled = set()
    while queue:
        score, path = heappop(queue)
        node = path[-1]  # 每个节点名只有一个字符
        if node in settled:
            continue
        settled.add(node)
        if node == "G":
            return path, score
        for child, cost in graph[node]:
            heappush(queue, (score + (cost if by_cost else 1), path + child))
    raise ValueError("unreachable goal")


def check():
    for x in (100, 6, 5, 4, 0):
        graph = {"S": [("A", 1), ("B", 2)], "A": [("G", x)],
                 "B": [("C", 2)], "C": [("G", 2)]}
        costs = {"SAG": 1 + x, "SBCG": 6}
        steps = choose(graph, False)
        path, value = choose(graph, True)
        best = min(costs.values())
        if steps != ("SAG", 2) or costs[path] != best or value != best:
            raise AssertionError((x, steps, path, value))
        print(x, "fewest edges:", steps, "minimum cost:", path, value)


if __name__ == "__main__":
    check()
