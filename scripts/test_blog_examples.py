#!/usr/bin/env python3
"""Regression checks extracted from the articles; no hardware or GPU access.

Requires Python 3.10+. C++/CMake checks need g++/CMake; only the Python group
requires NumPy, Matplotlib and Pinocchio. Use --only to select portable groups.
Network tests bind only loopback, using ephemeral ports in the demonstrations.
All compiled output lives in a TemporaryDirectory, never in the repository.
"""
import argparse
import ast
import contextlib
import io
import json
import os
import selectors
import socket
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from validate_blog import ROOT, code_blocks


def blocks(post, language):
    text = (ROOT / "content/posts" / post).read_text(encoding="utf-8")
    return [code for lang, code, _ in code_blocks(text) if lang == language]


def namespace(code):
    result = {"__name__": "blog_example"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code, "<blog-example>", "exec"), result)
    return result


def run(command, **kwargs):
    result = subprocess.run(command, text=True, capture_output=True,
                            timeout=40, **kwargs)
    if result.returncode:
        raise AssertionError(f"{command}: {result.stdout}\n{result.stderr}")
    return result.stdout.strip()


def compile_cpp(directory, name, source):
    target = directory / name
    run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic",
         "-pthread", "-x", "c++", "-", "-o", str(target)], input=source)
    return str(target)


def test_cpp(directory):
    results = {}
    for name, post in [
        ("astar", "ai/algorithms/Astar/Astar-cpp/index.md"),
        ("spsc", "queue/index.md"),
        ("ownership", "cpp/smart-pointer/index.md"),
    ]:
        source = blocks(post, "cpp")[0]
        binary = compile_cpp(directory, name, source)
        results[name] = run([binary])
        if name == "astar":
            extra = source.replace("int main()", "int article_main()")
            # The published main has an explicit return so it can be called under another name.
            assert "return 0;" in extra.split("int article_main()", 1)[1]
            extra += """
#include <random>
// In a 2x2x2 cube, a diagonal between two centers touches all cells in
// their bounding box at the midpoint. Use that fact and Floyd-Warshall
// instead of sharing the demo's clear_step, heap or heuristic.
void compare_cube() {
    const Cell cells[8] = {{0,0,0},{1,0,0},{0,1,0},{1,1,0},
                           {0,0,1},{1,0,1},{0,1,1},{1,1,1}};
    for (int mask=0; mask<256; ++mask) for (bool diagonal : {false,true}) {
        Grid grid({2,2,2});
        for (int i=0; i<8; ++i)
            if (mask & (1<<i)) grid.block(cells[i]);
        double cost[8][8];
        for (int i=0; i<8; ++i) for (int j=0; j<8; ++j) {
            const int changed = i ^ j;
            const int axes = (changed&1) + ((changed>>1)&1) + ((changed>>2)&1);
            bool allowed = diagonal || axes <= 1;
            for (int k=0; k<8; ++k)
                if ((mask & (1<<k)) && ((k^i) & ~changed) == 0) allowed = false;
            cost[i][j] = allowed ? std::sqrt(axes) : std::numeric_limits<double>::infinity();
        }
        for (int k=0; k<8; ++k) for (auto& row : cost) for (int j=0; j<8; ++j)
            row[j] = std::min(row[j], row[k] + cost[k][j]);
        for (int i=0; i<8; ++i) for (int j=0; j<8; ++j) {
            const auto path = astar(grid, cells[i], cells[j], diagonal);
            assert(path.empty() == !std::isfinite(cost[i][j]));
            if (path.empty()) continue;
            assert(path.front() == cells[i] && path.back() == cells[j]);
            assert(std::abs(path_length(path)-cost[i][j]) < 1e-10);
        }
    }
}
int main() {
    article_main();
    compare_cube();
    std::mt19937 rng(42);
    for (int trial=0; trial<200; ++trial) {
        Grid grid({6,6,3});
        for (auto& cell : grid.occupied) cell = (rng() % 100 < 25);
        Cell start{0,0,0}, goal{5,5,2};
        grid.occupied[grid.id(start)] = grid.occupied[grid.id(goal)] = 0;
        for (bool diagonal : {false, true}) {
            auto a = astar(grid, start, goal, diagonal);
            auto d = astar(grid, start, goal, diagonal, false);
            assert(a.empty() == d.empty());
            assert(std::abs(path_length(a)-path_length(d)) < 1e-9);
            for (std::size_t i=1; i<a.size(); ++i) {
                Cell delta{};
                for (int j=0; j<3; ++j) delta[j] = a[i][j]-a[i-1][j];
                assert(clear_step(grid, a[i-1], delta));
            }
        }
    }
}
"""
            run([compile_cpp(directory, "astar_random", extra)])
            results["astar_random_cases"] = 400
            results["astar_cube_cases"] = 256 * 2 * 8 * 8
    source = blocks("queue/index.md", "cpp")[0].split("int main()", 1)[0]
    source += r"""
template <std::size_t Slots>
void stress_spsc() {
    SpscQueue<int, Slots> queue;
    constexpr int count = 20000;
    std::thread producer([&] {
        for (int i = 0; i < count; ++i) {
            while (!queue.try_push(i)) std::this_thread::yield();
            if (i % 17 == 0) std::this_thread::yield();
        }
    });
    std::thread consumer([&] {
        for (int i = 0; i < count; ++i) {
            int value = -1;
            while (!queue.try_pop(value)) std::this_thread::yield();
            assert(value == i);
            if (i % 31 == 0) std::this_thread::yield();
        }
    });
    producer.join(); consumer.join();
    int untouched = -7;
    assert(!queue.try_pop(untouched) && untouched == -7);
}
int main() {
    SpscQueue<int, 4> queue;
    int value = -7;
    assert(!queue.try_pop(value) && value == -7);
    for (int item : {10, 20, 30}) assert(queue.try_push(item));
    assert(!queue.try_push(40));
    assert(queue.try_pop(value) && value == 10);
    assert(queue.try_push(40));
    for (int expected : {20, 30, 40}) {
        assert(queue.try_pop(value) && value == expected);
    }
    assert(!queue.try_pop(value) && value == 40);
    for (int trial = 0; trial < 3; ++trial) {
        stress_spsc<2>(); stress_spsc<3>(); stress_spsc<4>(); stress_spsc<64>();
    }
    std::cout << "capacity/wraparound/output preservation and 12 threaded runs passed";
}
"""
    results["spsc_small_capacity"] = run([compile_cpp(directory, "spsc_boundaries", source)])
    std_programs = [code for code in blocks("cpp/std/index.md", "cpp")
                    if "int main(" in code]
    for index, source in enumerate(std_programs):
        run([compile_cpp(directory, f"std_{index}", source)])
    results["std_programs"] = len(std_programs)
    return results


def unpack(directory, path):
    bundle = ROOT / "content/posts" / path
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(directory)
    return Path(directory) / bundle.stem


def check_compiler_pair(directory):
    # A second installed GCC version is optional. After a real configure, give
    # the existing build directory unusable environment defaults as a control.
    root = unpack(directory, "cpp/gccs/compiler-pair.zip")
    build = root / "build"
    command = ["cmake", "-S", str(root), "-B", str(build)]
    run(command, env=dict(os.environ, CC="gcc", CXX="g++"))
    cache = build / "CMakeCache.txt"

    def compilers():
        return [line for line in cache.read_text().splitlines()
                if line.startswith(("CMAKE_C_COMPILER:", "CMAKE_CXX_COMPILER:"))]

    selected = compilers()
    run(command, env=dict(os.environ, CC="missing-cc", CXX="missing-cxx"))
    assert len(selected) == 2 and compilers() == selected
    run(["cmake", "--build", str(build), "--parallel", "2"])
    c, cpp = (run([name, "-dumpfullversion"]).split(".")[0] for name in ("gcc", "g++"))
    assert run([str(build / "probe")]) == f"C={c} C++={cpp} total=140"


def test_cmake(directory):
    check_compiler_pair(directory)
    root = directory / "cmake_example"
    external = root / "external/hello"
    external.mkdir(parents=True)
    cmake = blocks("cmake/ExternalProject_Add/index.md", "cmake")
    cpp = blocks("cmake/ExternalProject_Add/index.md", "cpp")
    for path, source in [(root / "CMakeLists.txt", cmake[0]),
                         (external / "CMakeLists.txt", cmake[1]),
                         (external / "hello.cpp", cpp[0]),
                         (root / "main.cpp", cpp[1])]:
        path.write_text(source, encoding="utf-8")
    build = root / "build"
    run(["cmake", "-S", str(root), "-B", str(build)])
    for _ in range(2):
        run(["cmake", "--build", str(build), "--parallel", "2"])
        assert run([str(build / "app")]) == "42"
    library = build / "hello-build/libhello.a"
    unchanged = {p: p.stat().st_mtime_ns for p in (library, build / "app")}
    run(["cmake", "--build", str(build), "--parallel", "2"])
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in unchanged.items())
    source = external / "hello.cpp"
    assert "return 42;" in source.read_text()
    source.write_text(source.read_text().replace("return 42;", "return 43;"))
    run(["cmake", "--build", str(build), "--parallel", "2"])
    assert run([str(build / "app")]) == "43", "Edited dependency was not rebuilt"
    library.unlink()
    run(["cmake", "--build", str(build), "--parallel", "2"])
    assert run([str(build / "app")]) == "43", "Missing byproduct was not restored"
    return "cached C/C++ compilers, fresh/no-op/source-edit/deleted-library rebuilds passed"


def test_markov():
    """Compare history-table propagation with its matrix representation."""
    import numpy as np

    rl = blocks("rl/index.md", "python")
    first = namespace(next(code for code in rl if 'transitions[current]' in code))
    dense = namespace(next(code for code in rl if "two_steps = P @ P" in code))
    rows = np.array([first["transitions"][state] for state in "SMC"])
    np.testing.assert_allclose(rows, dense["P"])
    # Enumerate the intermediate state in the three paths from S to C.
    chances = [rows[0, i] * rows[i, 2] for i in range(3)]
    np.testing.assert_allclose(chances, [.05, .08, .01])
    np.testing.assert_allclose(dense["two_steps"][0, 2], sum(chances))
    ns = namespace(next(code for code in rl if "def convert_to_first_order" in code))
    histories, matrix, table = ns["histories"], ns["transition"], ns["second_order_probs"]
    rng = np.random.default_rng(31)
    distribution = rng.random(len(histories))
    distribution /= distribution.sum()
    # An independent dictionary path checks state ordering and history overlap.
    propagated = dict.fromkeys(histories, 0.)
    for history, mass in zip(histories, distribution):
        for next_state, probability in table[history].items():
            propagated[(history[-1], next_state)] += mass*probability
    np.testing.assert_allclose(distribution @ matrix,
                               [propagated[h] for h in histories], atol=1e-14)
    bad_tables = [dict(list(table.items())[1:])]
    for row in ({"S": .2}, {"S": 1.1, "M": -.1},
                {"S": float("nan")}, {"unknown": 1.}):
        bad_tables.append(dict(table) | {histories[0]: row})
    for bad in bad_tables:
        try:
            ns["convert_to_first_order"](ns["states"], bad, 2)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid transition table accepted")

    sampled = namespace(next(code for code in rl if "def sample_next" in code))
    sample = sampled["sample_next"]
    row = {("only",): {"next": 1.}}
    assert sample(("only",), row, sampled["random"].Random(0)) == "next"
    for history, candidate in [((), row), (("missing",), row),
                               (("only",), {("only",): {"next": .3}})]:
        try:
            sample(history, candidate, sampled["random"].Random(0))
        except ValueError:
            pass
        else:
            raise AssertionError("Missing history or invalid probabilities accepted")
    return {"idle_to_charging_two_steps": round(float(sum(chances)), 2),
            "composite_states": len(histories), "propagation": "matches explicit history sum",
            "invalid_tables_rejected": len(bad_tables), "sampler_cases": 4}


def test_python():
    import numpy as np
    import pinocchio as pin

    result = {}
    pid = namespace((ROOT / "content/posts/pid/pid_controller.py").read_text())["PID"]
    controller = pid(2.0, 1.0, 0.1, 3.0)
    for _ in range(1000):
        assert controller.update(100.0, 0.0, 0.01) == 3.0
    assert controller.integral == 0.0
    for bad_dt in (0, -1, float("nan")):
        try:
            controller.update(1, 0, bad_dt)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid PID dt accepted")
    result["pid"] = "saturation, anti-windup, invalid dt passed"
    result["markov"] = test_markov()

    rl = blocks("rl/index.md", "python")
    cliff = namespace(next(code for code in rl if "def train(method" in code))
    assert cliff["step"](36, 1) == (36, -100.0, False)
    assert cliff["step"](35, 2) == (47, -1.0, True)
    result["cliff_last_100_mean"] = {
        method: float(cliff["train"](method)[1][-100:].mean())
        for method in ("sarsa", "q_learning")
    }
    comparison_source = (ROOT / "content/posts/rl/cliff_comparison.py").read_text()
    comparison = namespace(comparison_source)
    # Keep the downloadable experiment and inline training example in sync.
    article_source = next(code for code in rl if "def train(method" in code)
    def functions(source):
        return {node.name: ast.dump(node) for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef)}
    for name, definition in functions(article_source).items():
        assert functions(comparison_source)[name] == definition
    # An always-left policy never leaves the start; preserve its capped return.
    stuck = np.zeros((48, 4)); stuck[:, 3] = 1
    assert comparison["evaluate"](stuck, 0., 4, episodes=2, max_steps=20) == (-20., 0., 0.)
    # Independent hand-built path: up, eleven right moves, then down = 13 steps.
    shortest = np.zeros((48, 4)); shortest[36, 0] = 1
    shortest[24:35, 1] = 1; shortest[35, 2] = 1
    before = shortest.copy()
    assert comparison["evaluate"](shortest, 0., 4, episodes=2) == (-13., 0., 1.)
    np.testing.assert_array_equal(shortest, before)
    result["cliff_evaluation"] = "source parity, capped failures, 13-step path, frozen Q passed"
    advantage = namespace(next(code for code in rl
                               if "def n_step_advantage" in code))["n_step_advantage"]
    assert abs(advantage([1, 2], [0, 0, 3], [False, False], 0, 5, .9)
               - (1 + .9*2 + .9**2*3)) < 1e-12
    assert abs(advantage([1, 2], [0, 0, 3], [False, True], 0, 5, .9)
               - (1 + .9*2)) < 1e-12
    result["n_step_advantage"] = "termination and truncation passed"

    srs = namespace(blocks(
        "robotics/kinematics/seven-dof-kinematics/index.md", "python")[0])["SRSKinSolver"]()
    rng = np.random.default_rng(42)
    largest = 0.0
    for _ in range(100):
        known = rng.uniform(-2, 2, 7)
        target, _ = srs.compute_total_transform(known)
        for branch in range(8):
            solution, _, _ = srs.inverse_kinematics(target, rng.uniform(-np.pi, np.pi), branch)
            actual, _ = srs.compute_total_transform(solution)
            largest = max(largest, float(np.abs(actual-target).max()))
            assert np.allclose(actual, target, atol=1e-8)
    result["srs"] = {"cases": 800, "max_transform_error": largest}

    solve = namespace(blocks("robotics/kinematics/pinocchio/index.md", "python")[0])["solve_ik"]
    model = pin.buildSampleModelManipulator()
    model.lowerPositionLimit[:] = -np.pi
    model.upperPositionLimit[:] = np.pi
    frame = model.frames[-1].name
    fid = model.getFrameId(frame)
    data = model.createData()
    largest = 0.0
    for _ in range(30):
        known = rng.uniform(-.7, .7, model.nq)
        pin.forwardKinematics(model, data, known)
        pin.updateFramePlacements(model, data)
        target = data.oMf[fid].copy()
        seed = known + rng.uniform(-.05, .05, model.nq)
        solved = solve(model, frame, target, seed)
        assert solved["success"], solved
        largest = max(largest, solved["position_error"], solved["rotation_error"])
    failed = solve(model, frame, pin.SE3(np.eye(3), np.array([100., 0., 0.])),
                   pin.neutral(model), max_iter=5)
    assert not failed["success"]
    result["pinocchio"] = {"reachable_cases": 30, "unreachable_reported": True,
                          "max_residual": largest, "version": pin.__version__}
    return result


def test_modbus():
    with tempfile.TemporaryDirectory(prefix="modbus-replay-") as directory:
        root = unpack(directory, "dialout/dh/modbus-replay.zip")
        assert run([sys.executable, "-B", "crc_check.py"], cwd=root) == "CRC test passed"
        events = run([sys.executable, "-B", "serial_replay.py"], cwd=root)
        assert "B waiting for lock" in events and "last byte at 10 ms, faulted=True" in events
    ns = namespace(blocks("dialout/dh/index.md", "python")[0])
    crc, with_crc, bus_type = ns["crc16"], ns["with_crc"], ns["ModbusRegisterBus"]
    assert crc(bytes.fromhex("01 03 00 00 00 0a")) == 0xCDC5

    class Port:
        def __init__(self, response=None):
            self.response, self.pending, self.writes = response, b"", []

        def write(self, data):
            assert not self.pending, "Overlapping transactions"
            self.writes.append(data)
            self.pending = self.response if self.response is not None else data
            return len(data)

        def read(self, length):
            result, self.pending = self.pending[:1], self.pending[1:]
            return result

        def close(self):
            pass

    response = with_crc(bytes.fromhex("01 03 02 12 34"))
    port = Port(response)
    bus = bus_type(port, frame_gap=.0001)
    assert bus.read_register(0) == 0x1234
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(bus.read_register, [0, 1])) == [0x1234, 0x1234]
    bus_type(Port()).write_register(0x100, 42)
    bad = [response[:-1] + bytes([response[-1] ^ 1]),
           with_crc(bytes.fromhex("02 03 02 12 34")),
           with_crc(bytes.fromhex("01 83 02")), b"\x01"]
    for response in bad:
        failed_bus = bus_type(Port(response), timeout=.002, frame_gap=.0001)
        try:
            failed_bus.read_register(0)
        except (ValueError, RuntimeError, TimeoutError):
            assert failed_bus.failed
        else:
            raise AssertionError("Invalid response accepted")
    return "CRC, byte-wise reads, write echo, concurrency, stale frames, deadlines and cancellation passed"


def free_port(kind):
    with socket.socket(socket.AF_INET, kind) as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@contextlib.contextmanager
def server(binary):
    child = subprocess.Popen([binary, "server"], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
    try:
        with selectors.DefaultSelector() as ready:
            ready.register(child.stdout, selectors.EVENT_READ)
            assert ready.select(timeout=5), 'Server did not become ready'
        assert "Listening" in child.stdout.readline(), child.stderr.read()
        yield child
    finally:
        if child.poll() is None:
            child.terminate()
        child.communicate(timeout=5)


def test_network(directory):
    tcp_port, udp_port = free_port(socket.SOCK_STREAM), free_port(socket.SOCK_DGRAM)
    tcp = compile_cpp(directory, "tcp",
                      blocks("network-protocol/c++_tcp/index.md", "cpp")[0]
                      .replace("htons(8888)", f"htons({tcp_port})"))
    udp = compile_cpp(directory, "udp",
                      blocks("network-protocol/c++_udp.md", "cpp")[0]
                      .replace("htons(5001)", f"htons({udp_port})"))
    with server(tcp) as child:
        assert "Hello, framed TCP!" in run([tcp, "client"])
        assert child.wait(timeout=5) == 0
    with server(tcp) as child, socket.create_connection(("127.0.0.1", tcp_port)) as peer:
        peer.settimeout(3)
        body = b"fragmented\0payload"
        packet = struct.pack("!I", len(body)) + body
        for value in packet:
            peer.sendall(bytes([value]))
        received = b""
        while len(received) < len(packet):
            received += peer.recv(len(packet)-len(received))
        assert received == packet
        assert child.wait(timeout=5) == 0
    with server(udp) as child:
        assert "Hello, UDP!" in run([udp, "client"])
        assert child.wait(timeout=5) == 0
    with server(udp) as child, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer:
        peer.settimeout(3)
        peer.sendto(b"", ("127.0.0.1", udp_port))
        assert peer.recvfrom(1500)[0] == b""
        assert child.wait(timeout=5) == 0
    with server(udp) as child, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer:
        peer.sendto(b"x" * 1600, ("127.0.0.1", udp_port))
        assert child.wait(timeout=5) == 1
    deadline_source = (ROOT / "content/posts/network-protocol/c++_tcp/tcp_deadline.cpp").read_text()
    deadline = compile_cpp(directory, "tcp_deadline", deadline_source)
    assert "PASS:" in run([deadline])
    return "TCP echo/fragmentation/frame deadlines; UDP echo/empty/truncated datagrams passed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=("cpp", "cmake", "python", "modbus", "network"),
                        help="run selected groups without importing unrelated optional dependencies")
    parser.add_argument("--network", action="store_true",
                        help="also run loopback-only socket tests")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="chase-blog-tests-") as name:
        directory = Path(name)
        checks = {"cpp": lambda: test_cpp(directory), "cmake": lambda: test_cmake(directory),
                  "python": test_python, "modbus": test_modbus, "network": lambda: test_network(directory)}
        selected = list(dict.fromkeys(args.only or ("cpp", "cmake", "python", "modbus")))
        if args.network and "network" not in selected:
            selected.append("network")
        results = {name: checks[name]() for name in selected}
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
