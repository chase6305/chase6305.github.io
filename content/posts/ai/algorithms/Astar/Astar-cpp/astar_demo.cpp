#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>

using Cell = std::array<int, 3>;

class Grid {
public:
    std::array<int, 3> dimensions;
    std::vector<unsigned char> occupied;

    explicit Grid(std::array<int, 3> size) : dimensions(size) {
        std::size_t count = 1;
        for (int value : size) {
            if (value <= 0 || count > 10000000u / static_cast<unsigned>(value))
                throw std::invalid_argument("Invalid or excessive grid size");
            count *= static_cast<std::size_t>(value);
        }
        occupied.resize(count, 0);
    }

    bool inside(const Cell& p) const {
        for (int axis = 0; axis < 3; ++axis)
            if (p[axis] < 0 || p[axis] >= dimensions[axis]) return false;
        return true;
    }

    std::size_t id(const Cell& p) const {
        return (static_cast<std::size_t>(p[2]) * dimensions[1] + p[1])
               * dimensions[0] + p[0];
    }

    Cell cell(std::size_t index) const {
        Cell p{};
        p[0] = static_cast<int>(index % dimensions[0]);
        index /= dimensions[0];
        p[1] = static_cast<int>(index % dimensions[1]);
        p[2] = static_cast<int>(index / dimensions[1]);
        return p;
    }

    bool free(const Cell& p) const {
        return inside(p) && occupied[id(p)] == 0;
    }

    void block(const Cell& p) {
        if (!inside(p)) throw std::out_of_range("Obstacle outside grid");
        occupied[id(p)] = 1;
    }
};

double distance(const Cell& a, const Cell& b) {
    double squared = 0;
    for (int axis = 0; axis < 3; ++axis) {
        const double delta = static_cast<double>(a[axis]) - b[axis];
        squared += delta * delta;
    }
    return std::sqrt(squared);
}

bool clear_step(const Grid& grid, const Cell& current, const Cell& delta) {
    // 检查组合移动涉及的所有轴向/面对角中间格，保守禁止穿边穿角。
    for (unsigned mask = 1; mask < 8; ++mask) {
        Cell touched = current;
        for (unsigned axis = 0; axis < 3; ++axis)
            if (mask & (1u << axis)) touched[axis] += delta[axis];
        if (!grid.free(touched)) return false;
    }
    return true;
}

std::vector<Cell> astar(const Grid& grid, const Cell& start, const Cell& goal,
                        bool diagonal = false, bool use_heuristic = true) {
    if (!grid.inside(start) || !grid.inside(goal))
        throw std::invalid_argument("Endpoint outside grid");
    if (!grid.free(start) || !grid.free(goal)) return {};

    struct Entry { double f, g; std::size_t id; };
    struct Greater {
        bool operator()(const Entry& a, const Entry& b) const {
            return a.f > b.f;
        }
    };
    const auto count = grid.occupied.size();
    std::vector<double> cost(count, std::numeric_limits<double>::infinity());
    std::vector<std::size_t> parent(count, count);
    std::priority_queue<Entry, std::vector<Entry>, Greater> open;
    const auto source = grid.id(start);
    const auto target = grid.id(goal);
    const auto heuristic = [&](const Cell& p) {
        return use_heuristic ? distance(p, goal) : 0.0;
    };
    cost[source] = 0;
    open.push({heuristic(start), 0, source});

    while (!open.empty()) {
        const auto current = open.top();
        open.pop();
        if (current.g != cost[current.id]) continue; // 丢弃过期队列条目
        if (current.id == target) {
            std::vector<Cell> path;
            for (auto index = target; index != count; index = parent[index])
                path.push_back(grid.cell(index));
            std::reverse(path.begin(), path.end());
            return path;
        }
        const Cell point = grid.cell(current.id);
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int axes = (dx != 0) + (dy != 0) + (dz != 0);
                    if (axes == 0 || (!diagonal && axes != 1)) continue;
                    const Cell delta{dx, dy, dz};
                    const Cell next{point[0] + dx, point[1] + dy, point[2] + dz};
                    if (!clear_step(grid, point, delta)) continue;
                    const auto next_id = grid.id(next);
                    const double candidate = current.g + std::sqrt(axes);
                    if (candidate >= cost[next_id]) continue;
                    cost[next_id] = candidate;
                    parent[next_id] = current.id;
                    open.push({candidate + heuristic(next), candidate, next_id});
                }
    }
    return {};
}

double path_length(const std::vector<Cell>& path) {
    double result = 0;
    for (std::size_t i = 1; i < path.size(); ++i)
        result += distance(path[i - 1], path[i]);
    return result;
}

int main() {
    Grid grid({5, 5, 3});
    const Cell start{0, 0, 0}, goal{4, 4, 2};
    const auto axial = astar(grid, start, goal);
    assert(!axial.empty());
    assert(axial.front() == start && axial.back() == goal);
    assert(std::abs(path_length(axial) - 10.0) < 1e-10);
    assert(astar(grid, start, start).size() == 1);

    grid.block({2, 2, 1});
    const auto guided = astar(grid, start, goal, true);
    const auto dijkstra = astar(grid, start, goal, true, false);
    assert(!guided.empty());
    assert(std::abs(path_length(guided) - path_length(dijkstra)) < 1e-10);

    Grid corner({2, 2, 1});
    corner.block({1, 0, 0});
    corner.block({0, 1, 0});
    assert(astar(corner, {0, 0, 0}, {1, 1, 0}, true).empty());

    Grid cube({2, 2, 2});
    const Cell far{1, 1, 1};
    assert(path_length(astar(cube, start, far)) == 3.0);
    assert(std::abs(path_length(astar(cube, start, far, true)) - std::sqrt(3.0)) < 1e-10);
    cube.block({1, 0, 0});
    const auto detour = astar(cube, start, far, true);
    assert(detour.size() == 3);
    assert(std::abs(path_length(detour) - (1.0 + std::sqrt(2.0))) < 1e-10);
    cube.block(far);
    assert(astar(cube, start, far, true).empty());
    bool rejected = false;
    try { astar(cube, start, {2, 0, 0}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    std::cout << "A* checks passed; path length = " << path_length(guided) << '\n';
    return 0;
}
