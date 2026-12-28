---
title: 在 Ubuntu 上安装和切换多个 GCC 版本
date: 2025-03-07
lastmod: 2026-12-15
draft: false
tags: ["C++", "GCC"]
categories: ["编程开发"]
authors: ["chase"]
summary: "用项目级 CMake 与 CC/CXX 管理多套 GCC，解释 PATH、编译缓存和 alternatives 的边界，避免改坏系统工具链。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "用项目级 CMake 与 CC/CXX 管理多套 GCC，解释 PATH、编译缓存和 alternatives 的边界，避免改坏系统工具链。"
contentLanguage: "zh-CN"
reading_prerequisites: "Linux shell 与 C/C++ 构建"
reading_focus: "分目录构建同一份源码，核对 C 和 C++ 各自使用的编译器。"
related_posts:
  - "/posts/cmake/ExternalProject_Add"
  - "/posts/cpp/gcc"
---

同一份源码想分别用两套 GCC 编译，给每套工具链建一个构建目录。第一次配置时分别指定 C 和 C++ 编译器，再核对缓存里的实际路径。这样就能分清是编译器版本改变了结果，还是旧目录沿用了上一次的选择。

<!-- reading-guide -->

## 1. 查看发行版提供的版本

以下以 GCC 11 为例，不代表所有 Ubuntu 版本都提供同一组软件包：

```bash
apt-cache policy gcc-11 g++-11
sudo apt update
sudo apt install gcc-11 g++-11
gcc-11 --version
g++-11 --version
```

GCC 与 G++ 应选择同一套工具链。编译器版本和程序运行时加载的 `libstdc++.so.6` 还需分别验证。

## 2. 为一个项目指定编译器

使用新的构建目录，让 CMake 从首次配置时就记录正确的编译器：

```bash
cmake -S . -B build-gcc11 \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11
cmake --build build-gcc11
```

也可以在首次配置时传入环境变量：

```bash
CC=gcc-11 CXX=g++-11 cmake -S . -B build-gcc11-env
```

`CC` 和 `CXX` 不会覆盖已经写入 `CMakeCache.txt` 的编译器选择。对应行为见 [CMake CXX 环境变量文档](https://cmake.org/cmake/help/latest/envvar/CXX.html)。

### 一次配置包含两次选择

第一次运行 CMake 时，要选择“用哪个编译器生成程序”；运行编译产物时，动态加载器还要选择“到哪里找运行库”。这两次选择不完全由同一个开关控制。`CMAKE_CXX_COMPILER` 记录的是前者，运行时的 `libstdc++.so.6` 需要另查依赖路径。

例如已有 `build/` 用 GCC 11 配置，后来把 shell 中的 `CXX` 改成 `g++-12`，再对同一个目录执行 CMake，缓存通常仍保留 GCC 11。新建 `build-gcc12/` 并显式指定编译器，可以把两套产物分开比较。相比同时修改系统链接和删除所有构建目录，这样更容易知道哪个配置产生了哪个程序。

## 3. 系统默认命令与 alternatives

确实需要维护全局默认工具链时，先查看已有配置：

```bash
update-alternatives --query gcc
update-alternatives --query g++
```

在尚未独立管理 `g++` 的系统上，可以把它作为 `gcc` 的从属链接，让两者成套切换：

```bash
sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-11 110 \
  --slave /usr/bin/g++ g++ /usr/bin/g++-11
sudo update-alternatives --config gcc
```

如果 `g++` 已经作为独立链接组注册，这条命令会发生冲突。先查明现有管理方式；已有两个独立组的系统应分别选择相同版本，或继续采用项目级配置。

## 4. 不要把可执行文件写进 PATH

`PATH` 包含目录，而不是 `/usr/bin/gcc-11` 这样的文件名。下面两种方式各有明确用途：

- 直接执行 `gcc-11` / `g++-11`，选择一次编译所用的命令。
- 设置 `CC` / `CXX`，让支持这些变量的构建系统选择工具链。

在 `PATH` 中追加编译器文件本身不会切换 `gcc` 命令。

## 5. 验证最终结果

```bash
command -v gcc
command -v g++
gcc -dumpfullversion
g++ -dumpfullversion
rg 'CMAKE_(C|CXX)_COMPILER:' build-gcc11/CMakeCache.txt
```

如果错误是 `GLIBCXX_* not found`，还要检查程序实际加载的运行时库；仅切换编译器并不会自动修复已有二进制的依赖。


## 同一份源码如何比较两套编译器？ {#worked-case}

把构建目录分成 A 和 B。两边使用同一份源码、相同优化级别和同一组测试输入，只在首次配置时分别选定两套 C 与 C++ 编译器。各保留一条真实的 C 编译命令和 C++ 编译命令。

若 B 的 C++ 命令已经切换，C 命令却仍指向 A 的编译器，比较中就混入了另一项变量。先修正配置，再看警告、测试与耗时差异。终端里默认命令的输出无法替代这些记录。

### 一次换掉两门语言的编译器 {#dual-build}

下载 [双工具链练习工程](compiler-pair.zip)，解压后进入 `compiler-pair`。下面三个文件也可以手工保存。示例需要 Linux、CMake 3.16 以上版本，以及可用的 GCC 11 和 12 两套 C、C++ 编译器。缺少其中一套时，先把命令中的版本号换成已安装的组合。

`CMakeLists.txt` 同时启用 C 和 C++，把两种源码编成一个程序。

```cmake
cmake_minimum_required(VERSION 3.16)
project(compiler_pair LANGUAGES C CXX)
add_executable(probe main.cpp square.c)
target_compile_features(probe PRIVATE c_std_11 cxx_std_17)
```

将下面的 C 函数保存为 `square.c`。版本号随该文件一起编译，能回答这个目标文件来自哪套 GCC。

```c
int c_major(void) { return __GNUC__; }
int square(int x) { return x * x; }
```

将入口保存为 `main.cpp`。`extern "C"` 让 C++ 端按 C 链接约定引用上面的函数。八个输入固定为 0 到 7，平方和应为 140。

```cpp
#include <iostream>

extern "C" int c_major(void);
extern "C" int square(int);

int main() {
    int total = 0;
    for (int i = 0; i < 8; ++i) total += square(i);
    std::cout << "C=" << c_major() << " C++=" << __GNUC__
              << " total=" << total << '\n';
    return total == 140 ? 0 : 1;
}
```

先配置 A，再把两个环境变量都改成版本 12，留在 A 中重新配置一次。最后用相同的版本 12 环境创建 B。以下命令在当前目录创建独立的临时目录，使用单配置 Makefiles 生成器。

```bash
(
    set -e
    root=$(mktemp -d ./compiler-run.XXXXXX)
    echo "$root"
    CC=gcc-11 CXX=g++-11 cmake -G "Unix Makefiles" -S . -B "$root/A"
    CC=gcc-12 CXX=g++-12 cmake -G "Unix Makefiles" -S . -B "$root/A"
    CC=gcc-12 CXX=g++-12 cmake -G "Unix Makefiles" -S . -B "$root/B"
    for dir in "$root/A" "$root/B"; do
        grep -E '^CMAKE_(C|CXX)_COMPILER:' "$dir/CMakeCache.txt"
        cmake --build "$dir" --parallel 2 --verbose
        "$dir/probe"
        ldd "$dir/probe" | grep -F libstdc++
    done
)
```

两次配置 A 都发生在第一次编译之前。这一点很重要，A 输出旧版本号时，可以排除沿用了旧目标文件的解释。`ldd` 只对自己从可信源码构建的程序使用。

在 Ubuntu 22.04、CMake 3.22.1 上，使用 GCC 11.4.0 与 12.3.0 得到下表。第三行另开一个全新目录，首次配置时传 `CC=gcc-11 CXX=g++-12`。

| 构建目录 | C 源文件 | C++ 源文件 | 平方和 |
| --- | --- | --- | --- |
| A，第二次配置时改为 12 | 11 | 11 | 140 |
| B，首次配置就选 12 | 12 | 12 | 140 |
| 对照，只换 C++ 编译器 | 11 | 12 | 140 |

三个总和完全相同，单看计算结果会漏掉混用的那一组。A 和 B 的 `ldd` 还都指向同一个 `/lib/x86_64-linux-gnu/libstdc++.so.6`。工具链换了，运行库路径仍可相同。要查程序究竟要求哪些版本符号，接着看 [GLIBCXX 检查](../../cuda/gcc/#3-glibcxx_3430定位实际加载的库)。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 命令行已经指向新版 GCC，项目重新构建时仍调用旧版。应该先看哪个文件？</summary>

查看构建目录的 `CMakeCache.txt` 里保存的 `CMAKE_CXX_COMPILER`，再与详细构建日志中的命令对照。首次配置已经选定编译器，后来修改搜索路径未必会改写缓存。换一个独立目录重新配置可以隔离这一因素。

[回看项目级编译器选择](#2-为一个项目指定编译器)

</details>

<details class="blog-question">
<summary>2. 两套编译器都能把源码编成目标文件，可以宣布切换成功了吗？</summary>

目标文件只验证了编译阶段。还要分别链接最小程序，从实际入口运行，检查程序输出和运行库路径。若链接成功却启动失败，继续核对动态库来源和 ABI。保留原工具链，便于复测。

[回看编译、链接和运行的验证](#5-验证最终结果)

</details>

**动手验收** 让两个独立构建目录使用同一份最小源码，分别保存编译器路径、链接命令、运行库位置和程序输出。
