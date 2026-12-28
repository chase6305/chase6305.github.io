---
title: "用 C++17 实现三维栅格 A* 并验证路径代价"
date: 2022-06-29
lastmod: 2026-12-27
draft: false
tags: ["A*", "Path Planning", "C++"]
categories: ["人工智能"]
authors: ["chase"]
summary: "给出可独立编译的三维栅格 A*，统一 6/26 邻接、欧氏边权、穿角检查和失败返回，并与 Dijkstra 验证路径代价。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "给出可独立编译的三维栅格 A*，统一 6/26 邻接、欧氏边权、穿角检查和失败返回，并与 Dijkstra 验证路径代价。"
contentLanguage: "zh-CN"
reading_prerequisites: "C++17、优先队列与栅格地图"
reading_focus: "改变邻接方式后，核对启发函数、移动代价和最短路结果。"
related_posts:
  - "/posts/ai/algorithms/Astar/Astar-introduction"
  - "/posts/planner/to_mpc_wbc"
math: true
---

从立方体的一角走到对角，空地图里可以一步穿过。只要把起点旁边的一格占住，终点仍然空闲，原来那一步却可能已经走不通。下面把这个判断放进 A* 的邻居生成过程，与路径代价一起测试。

<!-- reading-guide -->

## 实现范围与不变量

输入包括静态占用栅格、起点、终点和邻接规则。6 邻接只能沿坐标轴移动。26 邻接还可以走面对角线和体对角线，但每一步都要检查是否穿角。

读返回值时，先区分“已经到达”和“无法到达”。起终点重合且空闲时，路径只含这一个点。其他成功路径也都包含首尾。端点被占或无路可走时返回空数组，端点越界则抛出异常。

$$
f(n)=g(n)+h(n),\qquad h(n)=\|n-\mathrm{goal}\|_2.
$$

轴向、面对角和体对角边分别取 $1,\sqrt2,\sqrt3$，对应单位栅格尺寸。若真实分辨率为 $s$，几何长度乘以 $s$；各轴分辨率不同则需同时调整边权与启发函数。

## 完整代码：astar_demo.cpp

[下载 astar_demo.cpp](astar_demo.cpp) 后，可以先[编译并运行断言](#编译与基本验证)，再读 `clear_step` 和 `astar`。前者决定一条边是否存在，后者才在这些边上寻找最短路。

```cpp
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
```

## 编译与基本验证

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic astar_demo.cpp -o astar_demo
./astar_demo
```

成功时输出 `A* checks passed; path length = 6.97469`。这个长度属于 5 × 5 × 3 地图，障碍在 (2, 2, 1)。下面几组断言使用另一些小地图，便于手算。保留断言时不要加 `-DNDEBUG`。

| 输入 | 预期结果 | 能查出什么 |
| --- | --- | --- |
| 起点等于空闲终点 | 1 个点，长度 0 | 能否区分原地到达和搜索失败 |
| 2 × 2 × 1，两条出口都封住 | 空路径 | 是否错误地允许斜穿夹角 |
| 2 × 2 × 2，封住起点旁一格 | 3 个点，长度约 2.414 | 禁用一条边后能否继续绕行 |
| 终点被占，再改成越界终点 | 先返回空路径，再抛异常 | 是否区分不可达和非法输入 |

改完邻接规则，先比较路径是否为空，再比较长度。`path_length` 对空路径和单点路径都返回 0，单看数字会把一次失败误判为原地到达。A* 和这里的 Dijkstra 共用 `clear_step`，两者算出一样的长度仍可能一起放过非法对角线，所以还要保留这些能独立推算的用例。

## 为什么这些处理重要

- 优先队列没有 decrease-key 时，可推入新条目，在弹出时跳过旧代价；不能只改数组里的 g 而不修复队列顺序。
- 目标弹出才结束，而不是目标第一次被发现就结束。
- 三维展开索引使用 `size_t`，并在分配前限制网格总量；不是把每个坐标都改成无符号类型。
- 26 邻接的体对角长度不等于轴向长度，曼哈顿距离也不是允许对角移动时的合适下界。
- 本例禁止穿角的规则较保守；换用其他碰撞语义时，必须连同测试一起调整。

## 工程扩展边界

机器人有体积时，应使用配置空间障碍膨胀或实际几何的碰撞检查。此实现不包含动态障碍、姿态搜索、关节限位或时间参数化。

大地图可评估稀疏节点存储、堆索引与缓存布局，但先保持与 Dijkstra 的结果一致，再比较扩展节点数、峰值内存与总耗时。路径平滑后也必须重新检查整段碰撞。


## 一条体对角线能省多少路？ {#worked-case}

在空的 2 × 2 × 2 栅格里，从 (0, 0, 0) 走到 (1, 1, 1)。只许沿轴走，三步共 3 个栅格单位。允许 26 邻接，体对角线一步就到，代价约为 1.732。若每格边长 5 cm，两条路分别长 15 cm 和约 8.66 cm。

现在占住 (1, 0, 0)。按本文的保守穿角规则，体对角线被禁用，仍可先走到 (0, 1, 1) 再沿 x 轴走一步，代价约为 2.414。**只检查终点能否落脚，会漏掉这次绕行。**

<div class="blog-experiment" id="try-grid" tabindex="-1">

{{< path-lab "cube" >}}

</div>

固定 26 邻接，先[只封住 100 和 010](?lab=grid&neighbors=26&blocked=100-010#try-grid)。第一步只能沿 z 轴走到 001。第二步在上层沿面对角线到达 111，两段合计约 12.07 cm。

现在[再封住 001](?lab=grid&neighbors=26&blocked=100-010-001#try-grid)。虽然还有 4 个格子空闲可作目的地，起点却走不出第一步。允许 26 邻接只会增加候选边，能否实际使用，还要看[线段与占用体素的接触]({{< relref "/posts/ai/algorithms/Astar/Astar-introduction" >}}#三维碰撞检查的常见漏项)。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 把启发函数改成零后，搜索绕到了障碍物的另一侧。怎样判断改动是否引入了错误？</summary>

先固定邻接、边权和碰撞规则。零启发对应 Dijkstra，两条合法最短路可以经过不同的格子。逐段相加得到的代价应在数值容差内一致。若代价不同，再查较短路径入队后是否更新了父节点，以及旧队列项有没有被跳过。

[回看优先队列与邻接代价](#为什么这些处理重要)

</details>

<details class="blog-question">
<summary>2. 封住一个对角中间格后，搜索仍返回了路径。这个结果足以证明程序允许穿角吗？</summary>

先检查返回路径是否真的用了那条对角边。直接穿过被封的角不合法，绕路到达却可能合法。要测无路可走，可封住起点、终点或所有出口，在本文实现中应得到空数组。

[回看编译命令和断言](#编译与基本验证)

</details>

**动手验收** 用相同随机种子生成一组地图，对照 Dijkstra 复算每条路径的代价。增大机器人半径后重新膨胀障碍，再跑一遍窄通道用例。
