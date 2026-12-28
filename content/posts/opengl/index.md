---
title: "在 Ubuntu 18.04 上用 VS Code 调试 OpenGL 与 GLUT"
date: 2020-10-06
lastmod: 2026-12-15
draft: false
tags: ["OpenGL", "VS Code", "Linux"]
categories: ["三维视觉"]
authors: ["chase"]
summary: "用 GLUT 茶壶实验区分编译、链接、上下文和绘制，补全颜色材质、窗口缩放与 VS Code 构建调试配置。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "用 GLUT 茶壶实验区分编译、链接、上下文和绘制，补全颜色材质、窗口缩放与 VS Code 构建调试配置。"
contentLanguage: "zh-CN"
reading_prerequisites: "C++、链接选项与 OpenGL 基础"
reading_focus: "对齐终端和调试器的编译参数，再检查旧版 OpenGL 的可见范围。"
related_posts:
  - "/posts/vscode/debug"
  - "/posts/egl/x11_warnning"
---

程序能编译，运行时却只剩一个空窗口。先在终端运行这只茶壶的最小示例。若终端也画不出来，检查图形上下文和物体是否落在可见范围内。若终端能画出来，换到 VS Code 才出错，就对照编译参数、启动路径和运行环境。

<!-- reading-guide -->

本文保留的是 Ubuntu 18.04 上的历史示例。它使用 GLUT 和 OpenGL 固定功能管线，需要兼容这些接口的图形上下文。只提供现代核心模式的项目需要自行配置顶点数据和着色器。

[下载茶壶示例工程](glut-teapot.zip)。解压后进入 `glut-teapot`，里面有 `main.cpp`、两份 VS Code 配置、视口检查程序和运行说明。先核对编译命令，再按本机环境调整调试器路径。

## 从报错定位到构建或绘制 {#pipeline}

| 卡在哪一步 | 可观察到的现象 | 先核对什么 |
| --- | --- | --- |
| 编译 | 找不到 `GL/glut.h` | 开发头文件与包含路径 |
| 链接 | `undefined reference` 指向 GL、GLU 或 GLUT 函数 | 链接库是否齐全，是否放在引用它们的源文件或目标文件之后 |
| 创建窗口 | 无法打开显示设备 | 程序启动时的图形会话与访问权限 |
| 绘制 | 窗口出现，但只有背景或模型变形 | 上下文、视口、投影与绘制状态 |
{.table-readable}

## 安装

以下包名对应当时的 Ubuntu 环境。先确认所用发行版提供的开发包，只在需要调试时安装 GDB。

```bash
sudo apt-get install build-essential libgl1-mesa-dev libglu1-mesa-dev freeglut3-dev
# 使用后文的调试配置时再执行
sudo apt-get install gdb
```

## 用茶壶检查视口、光照和深度 {#teapot}

将下面的程序保存为 `main.cpp`。从 `main` 往上读，先看窗口请求了哪种缓冲区，再分别找出初始化、窗口缩放和重绘三个函数。

```cpp
#include <GL/glut.h>

void init() {
    const GLfloat specular[] = {1.0f, 1.0f, 1.0f, 1.0f};
    const GLfloat light[] = {1.0f, 1.0f, 1.0f, 0.0f};
    glClearColor(0.3f, 0.2f, 0.2f, 1.0f);
    glShadeModel(GL_SMOOTH);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    gluLookAt(0, 0, 10, 0, 0, 0, 0, 1, 0);

    glMaterialfv(GL_FRONT, GL_SPECULAR, specular);
    glMaterialf(GL_FRONT, GL_SHININESS, 50.0f);
    glLightfv(GL_LIGHT0, GL_POSITION, light);
    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);
    glEnable(GL_COLOR_MATERIAL);
    glEnable(GL_DEPTH_TEST);
}

void reshape(int width, int height) {
    if (width < 1) width = 1;
    if (height < 1) height = 1;
    const double aspect = static_cast<double>(width) / height;
    glViewport(0, 0, width, height);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(-5 * aspect, 5 * aspect, -5, 5, 5, 15);
    glMatrixMode(GL_MODELVIEW);
}

void display() {
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glColor3f(0.6f, 1.0f, 0.7f);
    glutWireTeapot(3.0);
    glFlush();
}

int main(int argc, char* argv[]) {
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_RGB | GLUT_SINGLE | GLUT_DEPTH);
    glutInitWindowSize(600, 400);
    glutCreateWindow("OpenGL 3D View");
    init();
    glutDisplayFunc(display);
    glutReshapeFunc(reshape);
    glutMainLoop();
    return 0;
}
```

在 `main.cpp` 所在目录运行以下命令。链接参数放在源文件之后。若编译没有成功，先看第一条错误，避免运行上次留下的同名程序。

```bash
g++ -std=c++17 -Wall -Wextra -g -O0 main.cpp -o main -lGL -lGLU -lglut && ./main
```

<figure class="article-figure" id="fig-teapot">
{{< post-image src="assets/teapot-llvmpipe.png" alt="棕色背景上的浅绿色线框茶壶，壶柄朝左、壶嘴朝右，模型在加宽的视口中仍保持原比例" >}}
<figcaption><span class="article-figure__number">图 1</span><span class="article-figure__text">用本文的初始化和绘制函数在 800 × 400 的视口中读回的画面。颜色材质已启用，可对照<a href="teapot.png">早期版本的截图</a>观察壶身颜色。</span></figcaption>
</figure>

可以用三次小改动检查理解。

- **横向拉宽窗口。** 高度为 400 像素时，投影纵向覆盖 10 个单位，每单位 40 像素。宽度从 600 增到 800 时，横向范围从 15 个单位增到 20 个单位，比例保持不变。窗口过窄可能会裁掉壶嘴。
- **修改茶壶颜色。** 光照开启时，`GL_COLOR_MATERIAL` 让 `glColor3f` 影响材质的环境光和漫反射分量。可临时关掉这个选项，再比较同一次颜色修改的效果。
- **把线框换成实心茶壶。** 将 `glutWireTeapot` 改为 `glutSolidTeapot`。线框内部原本没有填充，不能仅凭看到背面的线就判定深度测试失效。检查窗口请求、深度测试开关和每帧的清屏掩码是否配套。

### 怎样量化窗口缩放的结果 {#viewport-check}

一次独立复查使用 Ubuntu 22.04、GCC 11.4、Xvfb 虚拟显示与 Mesa 23.2.1 的 llvmpipe 软件渲染。保持高度 400 像素，分别调用两次 `reshape` 和 `display`，用 `glReadPixels` 读取颜色。以左下角的背景色为参照，找出颜色不同的像素并计算轴对齐包围盒。

| 视口 | 包围盒左边界 | 宽 × 高 | 非背景像素 |
| --- | ---: | ---: | ---: |
| 600 × 400 | 120 | 386 × 189 | 13,478 |
| 800 × 400 | 220 | 386 × 189 | 13,478 |

视口多出的 200 像素分到了两侧，左边界向右移动 100 像素，模型宽高保持不变。不同 GLUT 实现或光栅化设置可能改变边缘像素。复测时主要比较同一环境中两次的尺寸和位置变化。

深度测试另做对照。在相同投影下关闭光照，先画近处的红色三角形，再画覆盖同一位置的远处蓝色三角形。开启深度测试时，中心像素为红色。关闭后清屏重画，中心变成后绘制的蓝色。这两个结果分别验证了距离与提交顺序的作用。

示例包中的 [viewport_check.cpp](viewport_check.cpp) 可在 Linux 的 X11/GLX 会话中复查这两组结果，额外需要 X11 开发库。第一条命令仅在编译这份测试对象时改名入口函数，保留原来的三个绘制函数。第二条命令把它们链接到检查程序。无桌面的机器可在具备 GLX 的 Xvfb 虚拟显示中运行。

```bash
g++ -std=c++17 -Dmain=teapot_main -c main.cpp -o teapot.o
g++ -std=c++17 viewport_check.cpp teapot.o -o viewport_check -lGL -lGLU -lglut -lX11
./viewport_check
```

要确认检查程序能抓住错误，可在一份副本里把 `glOrtho` 的左右边界暂时改为固定的 `-5, 5`，再执行上面三条命令。同一次复查中，模型宽度从 570 像素变成了 760 像素，高度仍是 189 像素。程序报告失败，正好对应横向拉伸。

## VS Code 配置文件 {#vscode-配置文件}

用 VS Code 打开包含 `main.cpp` 的文件夹。以下配置假设已经安装支持 `cppdbg` 的 C++ 调试扩展，且 GDB 位于 `/usr/bin/gdb`。在项目里的 `.vscode` 目录保存两份文件。

先写 `launch.json`。它启动工作区里的 `main`，并在启动前调用名称为 `build` 的任务。

```jsonc
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "调试 GLUT 茶壶",
      "type": "cppdbg",
      "request": "launch",
      "program": "${workspaceFolder}/main",
      "cwd": "${workspaceFolder}",
      "MIMode": "gdb",
      "miDebuggerPath": "/usr/bin/gdb",
      "preLaunchTask": "build"
    }
  ]
}
```

再写 `tasks.json`。任务名要与 `preLaunchTask` 一致，编译选项沿用刚才在终端验证过的那一组。

```jsonc
{
  "version": "2.0.0",
  "tasks": [
    {
      "label": "build",
      "type": "process",
      "command": "g++",
      "options": {"cwd": "${workspaceFolder}"},
      "args": [
        "-std=c++17", "-Wall", "-Wextra", "-g", "-O0",
        "main.cpp", "-o", "main", "-lGL", "-lGLU", "-lglut"
      ],
      "group": {"kind": "build", "isDefault": true},
      "problemMatcher": ["$gcc"]
    }
  ]
}
```

先执行一次构建任务，确认输出文件位置与 `program` 一致。接着在 `display` 函数的 `glClear` 一行打断点，启动调试。第一次停住时尚未画出茶壶，继续运行后再观察窗口。若终端能运行而调试失败，比较两边的编译器路径、工作目录、可执行文件和图形会话。

## 窗口能打开，为什么只看见背景色？ {#worked-case}

在这个旧式绘制示例里，先把清屏颜色换成容易识别的颜色，暂时去掉模型变换，在可见范围内画一个简单三角形。每次只改一个条件，记录背景和图元分别有没有变化。

背景随修改更新，说明至少有新的清屏结果送到了窗口。若三角形能出现而原模型消失，就逐个恢复投影、观察变换和模型变换。若最小三角形也不可见，再核对上下文是否支持代码所用的固定功能接口。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 茶壶程序已经编译并链接成功，为什么在只支持核心模式的上下文里仍可能画不出来？</summary>

链接器能找到符号，不代表当前 OpenGL 上下文提供固定功能管线。先核对实际版本与 profile。示例使用固定矩阵、灯光和材质，需要兼容支持。迁移到核心模式时，要重新安排顶点缓冲、属性与着色器。

[回看从编译到绘制的四个环节](#pipeline)

</details>

<details class="blog-question">
<summary>2. 已经启用深度测试，为什么不能仅凭这一行就确认前后遮挡正确？</summary>

窗口创建时要请求深度缓冲，绘制每帧前还要清理深度。本文的 `GLUT_DEPTH`、`glEnable(GL_DEPTH_TEST)` 和清屏掩码分别负责申请、启用和清理。线框茶壶只画边线，检验实心表面的遮挡时应改用有重叠的填充图元。

[回看深度缓冲与重叠三角形实验](#viewport-check)

</details>

**动手验收** 分别记录编译、链接、上下文创建和首帧绘制的结果。比较终端与编辑器启动的程序路径，缩放窗口检查比例，用重叠图元验证深度测试。
