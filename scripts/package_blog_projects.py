#!/usr/bin/env python3
"""Build downloadable examples directly from the published code blocks."""
import argparse
import io
import json
import shlex
import zipfile

from test_blog_examples import blocks
from validate_blog import ROOT


def projects():
    route = ROOT / "content/posts/rl"
    guide = ROOT / "docs/site-reviews/2026-12-29-journey/fork-examples"
    yield "rl/index.md", "fork-examples", {
        path.name: path.read_text(encoding="utf-8")
        for path in (guide / "README.txt", route / "delivery_value.py", route / "policy_baseline.py",
                     route / "ppo_clip.py", route / "route_change.py", guide / "reference.txt")
    }

    std = "cpp/std/index.md"
    functions, refs, macro, adl, magnitude = blocks(std, "cpp")
    yield std, "std-examples", {
        "functions.cpp": functions,
        "references.cpp": refs,
        "magnitude.cpp": magnitude,
        "swap_and_macro.cpp": macro + "\n" + adl + """
#include <cassert>

int main() {
    geometry::Point left{1}, right{2};
    exchange_values(left, right);
    assert(left.x == 2 && right.x == 1);
    int a = 3, b = 4;
    exchange_values(a, b);
    assert(a == 4 && b == 3 && larger(a, b) == 4);
}
""",
        "README.md": """# 分别运行四个 C++17 小程序

解压后在本目录执行。每个源文件都有自己的 main，避免把四个文件链接到同一程序。
保留断言，成功时各程序退出码为 0。

```bash
for example in functions references magnitude swap_and_macro
do
    g++ -std=c++17 -Wall -Wextra -Wpedantic "$example.cpp" -o "$example" || exit 1
    "./$example" || exit 1
    echo "$example passed"
done
```

- functions.cpp 检查重载的返回类型和显式截断。
- references.cpp 改动底层对象后比较引用和值拷贝。
- magnitude.cpp 在无符号类型里求最小整数的幅值。
- swap_and_macro.cpp 给正文的两个片段补上入口，测试自定义类型与普通整数的交换。

最后一个程序没有加载 Windows 头文件，也没有模拟系统宏。
把 references.cpp 中的 b = 5 改成 b = 6，先预测哪条断言会失败。

[对照正文](https://chase6305.github.io/posts/cpp/std/)
""",
    }
    compiler = "cpp/gccs/index.md"
    project, = blocks(compiler, "cmake")
    square, = blocks(compiler, "c")
    main, = blocks(compiler, "cpp")
    compare = blocks(compiler, "bash")[-1]
    yield compiler, "compiler-pair", {
        "CMakeLists.txt": project,
        "square.c": square,
        "main.cpp": main,
        "README.md": f"""# 比较两套 C 与 C++ 编译器

从本目录运行。需要 Linux、Bash、GNU Make、CMake 3.16 以上版本，
以及两套 GCC。请按本机安装情况调整 11 和 12 两组版本号。

```bash
{compare.rstrip()}
```

查看生成目录中的 CMakeCache.txt。A 应保留最初的选择，B 应使用第二套。
两次运行都应得到 total=140。试试在 B 首次配置时只换 CXX，
保留 CC=gcc-11，再对照输出中两门语言的版本。

[文章与缓存说明](https://chase6305.github.io/posts/cpp/gccs/#dual-build)
""",
    }

    cuda = "cuda/gcc/index.md"
    host, = blocks(cuda, "cpp")
    torch, mesh = blocks(cuda, "python")
    build = blocks(cuda, "bash")[-1]
    yield cuda, "cuda-layers", {
        "host_probe.cu": host,
        "tensor_probe.py": torch,
        "mesh_probe.py": mesh,
        "README.md": f"""# 分开验证主机编译与 Python 环境

从本目录运行。第一步需要 Linux、CUDA Toolkit、匹配的 GNU C++
编译器和 readelf。可以预先导出 NVCC 和 HOST_CXX 指向具体程序。

```bash
{build.rstrip()}
```

主机应输出 total=140。可在装有 PyTorch 的 Python 环境里运行
以下命令，观察隐藏设备时的构建版本和可用性。

```bash
CUDA_VISIBLE_DEVICES="" python tensor_probe.py
```

在需要且允许用 GPU 时，去掉行首的环境变量赋值再运行。只有设备
可用时才会分配张量，计算值应为 140。最后在装有 Open3D 的环境里
执行 python mesh_probe.py，检查球面网格的顶点和三角形数量。
脚本不会创建窗口。这三步可以在不同的环境里独立完成。

[文章与检查范围](https://chase6305.github.io/posts/cuda/gcc/#host-check)
""",
    }

    cmake = "cmake/ExternalProject_Add/index.md"
    outer, inner = blocks(cmake, "cmake")
    hello, main = blocks(cmake, "cpp")
    build = blocks(cmake, "bash")[0]
    yield cmake, "external-project-demo", {
        "CMakeLists.txt": outer,
        "main.cpp": main,
        "external/hello/CMakeLists.txt": inner,
        "external/hello/hello.cpp": hello,
        "README.md": f"""# ExternalProject 本地构建练习

使用 Linux、CMake 3.20 以上版本、C++ 编译器和单配置 Makefiles 或 Ninja。
从本文件所在目录运行，示例无需联网下载外部项目。

```bash
{build.rstrip()}
```

首次运行应打印 42。把 external/hello/hello.cpp 里的 42 改成 43，
再次构建并运行，检查输出是否变成 43。切换工具链请使用另一构建目录。

[文章与依赖关系说明](https://chase6305.github.io/posts/cmake/externalproject_add/)
""",
    }

    qt = "xcb/post_2.md"
    example, = blocks("gui/qt/jetson/index.md", "python")
    collect = blocks(qt, "bash")[-1]
    yield qt, "qt-startup", {
        "example.py": example,
        "qt_paths.py": (ROOT / "content/posts/gui/qt/qt5/qt_paths.py").read_text(encoding="utf-8"),
        "README.md": f"""# 查找被选中的 Qt 平台插件

在装有 PyQt5 的 Linux 桌面环境里，从本目录运行。第一步只导入绑定。
第二步在有效的 X11 会话中分别测试 xcb 与 offscreen。
如果平时使用 python3，请把以下命令的 python 一起换掉。

```bash
python qt_paths.py
{collect.rstrip()}
```

每次比较都会创建一个新的日志目录。第一条命令的 binding 记录包含编译和运行版本。
后面的 app 记录包含平台选择和路径。留意实际加载的库，日志可能含有私人路径。
example.py 在 --check 模式下自动退出，不会操作设备。颜色正确只说明控件内容通过。
要在桌面上手动检查，可运行 python example.py 并自行关闭窗口。

- [加载日志](https://chase6305.github.io/posts/xcb/post_2/#selected-plugin)
- [进程映射](https://chase6305.github.io/posts/gui/qt/qt5/#mapped-qt)
- [窗口程序](https://chase6305.github.io/posts/gui/qt/jetson/)
""",
    }

    ui = "gui/qt/pyside6/index.md"
    business, = blocks(ui, "python")
    yield ui, "robot-dialog", {
        "main.py": business,
        "UI/__init__.py": "",
        "UI/robot-dialog.ui": (ROOT / "content/posts/gui/qt/pyside6/robot-dialog.ui").read_text(encoding="utf-8"),
        "README.md": """# 两控件对话框

在安装了 PySide6 的 Python 环境中，从本目录执行。
转换与运行请使用同一环境，第二步需要可用的桌面显示。

```bash
pyside6-uic UI/robot-dialog.ui -o UI/robot_dialog.py
python main.py
```

点击按钮两次，检查状态文字。关闭窗口，改动 UI 文件里的窗口标题，
重新转换再运行。新标题应该生效，计数从头开始。
保留 main.py 里的逻辑，每次转换都会重写 UI/robot_dialog.py。

[界面类与业务类说明](https://chase6305.github.io/posts/gui/qt/pyside6/)
""",
    }

    monitor = "linux/watch/index.md"
    source, = [block for block in blocks(monitor, "bash") if "monitor_session=blog-monitor" in block]
    yield monitor, "watch-panes", {
        "monitor_tmux.sh": source,
        "README.md": """# 三个监控窗格

在 Linux 本地终端里先检查脚本内容。需要 Bash、tmux、watch、free、df 和 cat。
脚本创建一个名为 blog-monitor 的独立会话。首次运行前先确认没有同名会话。

```bash
bash -n monitor_tmux.sh
bash monitor_tmux.sh
tmux list-panes -t 'blog-monitor:metrics' -F '#{pane_id} #{pane_current_command}'
tmux attach-session -t blog-monitor
```

示例查看内存、磁盘和系统负载。若有慢速挂载点，先评估 df 的查询成本。
默认按 Ctrl+B 再按 D 只会分离，后台会继续运行。要结束监控，
回到自己启动的各个窗格，按 Ctrl+C 让 watch 退出。
遇到同名会话或中途失败，先核对窗格，避免误操作已有任务。

[命令与采样说明](https://chase6305.github.io/posts/linux/watch/)
""",
    }

    serial = "dialout/dh/index.md"
    bus, crc = blocks(serial, "python")
    yield serial, "modbus-replay", {
        "gripper_bus.py": bus,
        "crc_check.py": crc,
        "serial_replay.py": (ROOT / "scripts/serial_replay.py").read_text(encoding="utf-8"),
        "README.md": """# 只用内存重放串口事务

需要 Python 3.9+ 标准库。在解压目录中执行，不需要串口和 pySerial。

```bash
python crc_check.py
python serial_replay.py
python serial_replay.py Transactions.test_cancel
```

先看 CRC，再看 6 组检查。最后一条命令只显示并发取消的日志。
虚拟时钟控制读取时限，线程事件控制等待和取消的先后。
示例帧全部由测试程序提供，不对应具体设备的寄存器表。
不要把它们发送给实际设备。

[迟到应答和判断依据](https://chase6305.github.io/posts/dialout/dh/#offline-replay)
""",
    }

    environment = "vscode/two-env/index.md"
    debugger = {
        "name": "记录 F5 环境", "type": "debugpy", "request": "launch",
        "program": "${workspaceFolder}/env_report.py", "cwd": "${workspaceFolder}",
        "args": ["snapshot", "numpy", "--save", "debug.json"], "console": "integratedTerminal",
    }
    yield environment, "environment-check", {
        "env_report.py": (ROOT / "content/posts/python/version/env_report.py").read_text(encoding="utf-8"),
        ".vscode/launch.json": json.dumps({"version": "0.2.0", "configurations": [debugger]},
                                          indent=2, ensure_ascii=False) + "\n",
        ".gitignore": "/old.json\n/new.json\n/debug.json\n",
        "README.md": """# 比较两个终端和 F5

用 VS Code 打开此目录。脚本只使用标准库，可先在 Linux 下运行
python env_report.py demo 观察两个临时环境和同名文件遮蔽。
要记录自己的环境，请在此目录使用相同模块名执行以下步骤。

1. 旧终端运行 python env_report.py snapshot numpy --save old.json
2. 选择解释器，新终端运行 python env_report.py snapshot numpy --save new.json
3. 选择“记录 F5 环境”并按 F5，生成 debug.json。此步需要 Python Debugger 扩展。
4. 运行下面的比较命令，输出只列不同字段。

```bash
python env_report.py compare old.json new.json
python env_report.py compare new.json debug.json
```

这三个文件含本机路径，不要直接公开。脚本拒绝覆盖已有文件。
改查其他模块时，记得同时修改 .vscode/launch.json 里的模块名。

[三个程序入口](https://chase6305.github.io/posts/vscode/two-env/#three-runs)
""",
    }

    debug = "vscode/debug/index.md"
    demo, = blocks(debug, "python")
    launch, module, attach = map(json.loads, blocks(debug, "jsonc"))
    if (shlex.split(blocks(debug, "bash")[0]) != ["python", "-m", module["module"], *module["args"]]
            or module["module"] != "my_package.train" or module["args"][1] != "configs/debug.json"
            or attach["connect"] != {"host": "127.0.0.1", "port": 5678}):
        raise ValueError("Check the Python debug bundle against the terminal examples")
    launch["configurations"].extend((module, attach))
    yield debug, "python-breakpoints", {
        "debug_demo.py": demo,
        ".vscode/launch.json": json.dumps(launch, indent=2, ensure_ascii=False) + "\n",
        "my_package/__init__.py": "",
        "configs/debug.json": '[2, 4, 6]\n',
        "my_package/train.py": """import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    values = json.loads(args.config.read_text(encoding="utf-8"))
    if not isinstance(values, list) or not values or not all(type(n) is int for n in values):
        parser.error("Expected a non-empty JSON array of integers")
    if args.steps <= 0:
        parser.error("Expected a positive step count")
    print("Python", sys.executable)
    print("Module", Path(__file__).resolve())
    print("Directory", Path.cwd())
    print("Config", args.config.resolve())
    print("PYTHONUNBUFFERED", os.environ.get("PYTHONUNBUFFERED"))
    total = 0
    for step in range(1, args.steps + 1):
        value = values[(step - 1) % len(values)]
        total += value
        print(f"{step=} {value=} {total=}")


if __name__ == "__main__":
    main()
""",
        "README.md": """# Python 断点练习

解压后在本目录打开终端。两个入口仅用 Python 3.10+ 标准库。
VS Code 图形调试还需要 Python 和 Python Debugger 扩展。

```bash
python debug_demo.py
python -m my_package.train --config configs/debug.json --steps 10
```

1. 选择 Python 解释器，打开 debug_demo.py 并选择“Python: 当前文件”。
   在 updated = raw + offset 这一行设条件 raw == 20，单步后应得到 22。
2. 打开 my_package/train.py，选择“Python: 模块入口”。
   在 total += value 这一行设条件 total + value > 5。首次命中在第 2 步，
   单步后总和从 2 变到 6。改为 total > 5 后重启，首次命中在第 3 步。
   完整运行到第 10 步，观察 total=38。
3. 可选的“Python: Attach”只连接你自己按文章说明在本机启动的 debugpy。
   使用 debug_demo.py 替换命令中的 your_script.py，选择与终端一致的解释器。

[断点和调用栈说明](https://chase6305.github.io/posts/vscode/debug/)
""",
    }

    glut = "opengl/index.md"
    source, = blocks(glut, "cpp")
    launch, tasks = blocks(glut, "jsonc")
    _, build_glut, check_viewport = blocks(glut, "bash")
    command = build_glut.strip()
    config, = json.loads(launch)["configurations"]
    task, = json.loads(tasks)["tasks"]
    if (config["preLaunchTask"] != task["label"] or
            config["cwd"] != task["options"]["cwd"] or
            config["program"] != config["cwd"] + "/main" or
            shlex.split(command) != [task["command"], *task["args"], "&&", "./main"]):
        raise ValueError("Terminal, build task and debugger disagree on the executable")
    yield glut, "glut-teapot", {
        "main.cpp": source,
        "viewport_check.cpp": (ROOT / "content/posts/opengl/viewport_check.cpp").read_text(encoding="utf-8"),
        ".vscode/launch.json": launch,
        ".vscode/tasks.json": tasks,
        "README.md": f"""# GLUT 线框茶壶

在可用的 Linux 图形会话中准备 g++、OpenGL、GLU 和 GLUT 开发库。
示例使用固定功能管线，需要兼容上下文。从本文件所在目录运行。

```bash
{command}
```

拉宽窗口，观察茶壶的形状。关闭窗口后再用 VS Code 打开本目录。
.vscode 是隐藏目录。调试前核对 GDB 位置和 C++ 扩展，在 display 函数首行设置断点。

## 可选的视口和深度检查

需要 Linux X11/GLX、X11 开发库和能容下 800 × 400 窗口的显示区域。
第一步改名 main 以复用文章中的绘制函数，不会修改源文件。

```bash
{check_viewport.rstrip()}
```

两个投影下模型像素宽高应基本相同，左边界向右移动约 100 像素。
两次重叠三角形测试的中心像素应先红后蓝。窗口会自动关闭。

[文章与视口验证方法](https://chase6305.github.io/posts/opengl/)
""",
    }


def project_zip(name, files):
    # These tiny sources use stored entries for identical archives across zlib versions.
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for path, data in files.items():
            entry = zipfile.ZipInfo(f"{name}/{path}", (2026, 12, 15, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data.encode("utf-8"))
    return output.getvalue()


def article_sources():
    """Each filename receives one block unless the article groups consecutive examples."""
    examples = [
        ("ai/algorithms/overview.md", "python", ["path_choice.py"]),
        ("network-protocol/tcp-udp-introduction.md", "python", ["frame_splits.py"]),
        ("ai/algorithms/Astar/Astar-cpp/index.md", "cpp", ["astar_demo.cpp"]),
        ("network-protocol/c++_udp.md", "cpp", ["udp_demo.cpp"]),
        ("network-protocol/fixed_IP.md", "python", ["prefix_check.py"]),
        ("dialout/udev/index.md", "python", ["serial_roles.py"]),
        ("gui/qt/jetson/index.md", "python", ["example.py"]),
        ("isaaclab/UsdContext/index.md", "python", ["usd_startup.py"]),
        ("python/f_string/index.md", "python", ["format_check.py"] * 5),
        ("python/py39/index.md", "cpp", ["runtime_probe.cpp"]),
        ("python/tqdm/index.md", "python", ["progress_examples.py"] * 2),
        ("robotics/kinematics/kinematics-introduction.md", "python", ["planar_ik.py"]),
        ("robotics/kinematics/seven-dof-kinematics/index.md", "python", ["srs_ik.py"]),
        ("unicode/index.md", "python", ["unicode_check.py"] * 3),
        ("unicode/index.md", "cpp", ["utf8_types.cpp"]),
        ("ai/vision-transformers/index.md", "python", ["patch_tokens.py", "tiny_vit.py"]),
        ("ai/gymnasium/1/index.md", "python", ["rollout.py", "record_episode.py"]),
        ("coacd/index.md", "python", ["decompose.py", "view_parts.py"]),
        ("qt/pyside6_matplotlib/index.md", "python", ["save_plot.py", "plot_window.py"]),
        ("cuda/warp/index.md", "python",
         [None, *(["warp_examples.py"] * 5), "mandelbrot.py", None, None]),
    ]
    for post, language, names in examples:
        source = blocks(post, language)
        if len(source) != len(names):
            raise ValueError(f"Review block order for {post} ({language})")
        for name in dict.fromkeys(names):
            if name is None:  # version probes and fragments meant for discussion only
                continue
            parts = [code.rstrip() for file, code in zip(names, source) if file == name]
            text = "\n\n\n".join(parts) + "\n"
            if language == "python":
                compile(text, name, "exec")
            yield post, name, text.encode("utf-8")


def downloads():
    for post, name, files in projects():
        yield post, name + ".zip", project_zip(name, files)
    yield from article_sources()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify bundled files without writing")
    args = parser.parse_args()
    for post, name, data in downloads():
        page = ROOT / "content/posts" / post
        directory = page.parent if page.name == "index.md" else page.with_suffix("")
        path = directory / name
        if f"]({path.name})" not in page.read_text(encoding="utf-8"):
            raise SystemExit(f"Missing article link to {path.name}")
        if args.check:
            if not path.is_file() or path.read_bytes() != data:
                raise SystemExit(f"Missing or stale {path.name}. Run python3 -B scripts/package_blog_projects.py")
        else:
            directory.mkdir(exist_ok=True)
            path.write_bytes(data)
        print(f"{path.name}: {len(data)} bytes")


if __name__ == "__main__":
    main()
