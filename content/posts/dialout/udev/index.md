---
title: "用 udev 为 Linux 串口设备设置稳定别名"
date: 2025-03-07
lastmod: 2026-12-15
draft: false
tags: ["Linux", "udev", "Serial Communication"]
categories: ["系统与工具"]
authors: ["chase"]
summary: "通过 udev 属性创建稳定串口别名，区分适配器序列号、USB 接口与物理端口，说明匹配层级、权限和插拔验收。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "通过 udev 属性创建稳定串口别名，区分适配器序列号、USB 接口与物理端口，说明匹配层级、权限和插拔验收。"
contentLanguage: "zh-CN"
reading_prerequisites: "Linux 设备节点与用户组"
reading_focus: "对照设备序列号和 by-id 路径，验证换插口后设备名是否稳定。"
related_posts:
  - "/posts/dialout/dh"
  - "/posts/process/pid"
---

昨天的左侧采集器在 `/dev/ttyUSB0`，今天却出现在 `/dev/ttyUSB1`。要想重连后仍然读到左侧数据，先说清楚“左侧”指哪台设备，还是机架上的哪个插口。这个选择决定了规则里应匹配的属性。

<!-- reading-guide -->

## 1. 检查当前用户是否在 `dialout` 组中

先查看当前会话已有的用户组，并对照[设备节点权限](#2-检查设备权限)。

```sh
groups
```

如果设备实际归 `dialout` 组、当前用户没有所需权限，且管理员确认允许访问这个组的设备，可由管理员执行以下操作。示例中的 `$USER` 应指向获授权的用户名。

```sh
sudo usermod -aG dialout "$USER"
```

重新登录后运行 `id` 检查新会话的组列表。已有终端和已启动的应用可能还持有旧的组信息。

## 2. 检查设备权限

查看串口设备的权限：

```sh
ls -l /dev/ttyUSB0
```

输出类似于：

```text
crw-rw---- 1 root dialout 188, 0 日期 时间 /dev/ttyUSB0
```

本例中设备属于 `dialout` 组，组成员有读写权限。其他系统请以实际节点的权限和本机授权方式为准。

## 3. 使用最小权限

优先通过所属组授权，并在重新登录后用 `id` 检查组成员关系。不建议 `chmod 666`：它会允许本机所有用户访问设备，且重新插拔后可能失效。需要短期跨用户诊断时，应明确授权对象和撤销方式。

## 4. 确保设备存在

先列出已连接的 USB 串口，再确认本文后续使用的 `/dev/ttyUSB0` 确实是目标设备：

```sh
ls /dev/ttyUSB*
```

如果设备不存在，检查设备连接或驱动程序是否正确安装。

## 5. 查找设备信息

插入设备并使用以下命令查找设备信息（此处统一假设目标设备路径为 `/dev/ttyUSB0`；实际是 ACM 设备时需整体替换路径）：

```sh
udevadm info --attribute-walk --name=/dev/ttyUSB0
```

![通过 udevadm 查询 USB 串口属性](found.png)

这将显示设备的详细信息，包括供应商 ID、产品 ID 和序列号等。

![在同一父节点中核对供应商、产品和序列号](info.png)


## 6. 创建 udev 规则文件

在 `rules.d` 目录下创建一个新的规则文件，例如 `99-usb-serial.rules`：

```sh
sudo vim /etc/udev/rules.d/99-usb-serial.rules
```

## 7. 添加规则

根据查找到的设备信息，添加 udev 规则。例如，如果设备的供应商 ID 是 `0403`，产品 ID 是 `6001`，可以添加以下规则：

```text
SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6001", ATTRS{serial}=="BG00V3PJ", SYMLINK+="ttyLeftGripper", GROUP="dialout", MODE="0660"
SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6001", ATTRS{serial}=="BG00WO1G", SYMLINK+="ttyRightGripper", GROUP="dialout", MODE="0660"
```

上述内容是 `.rules` 文件内容，不是 shell 命令。

![为左右夹爪分别配置序列号匹配规则](add_udev.png)

示例序列号必须替换为实际设备值。多个 `ATTRS` 匹配需要来自同一个父设备节点；不要把 attribute-walk 中不同父层的属性任意拼接。若适配器没有唯一序列号，考虑按物理端口路径绑定，并明确换 USB 口会改变身份。先查看 `/dev/serial/by-id/` 与 `/dev/serial/by-path/`，已有稳定路径时可能无需自定义规则。

规则正确匹配后，预期出现 `/dev/ttyLeftGripper` 和 `/dev/ttyRightGripper` 两个符号链接。

### 7.1 一台多口适配器，可能共享同一个序列号 {#multi-interface-serial}

设备序列号通常识别 USB 适配器，并不一定唯一识别它暴露的每个串口。例如一个双口适配器产生两个 `ttyUSB` 节点，两个接口可能拥有相同的 vendor、product 和 serial。如果规则只匹配这三项，两者就可能同时请求 `ttyLeftGripper`，造成链接归属随设备事件变化。

先逐个查看 **tty 节点的属性**：

```sh
udevadm info --query=property --name=/dev/ttyUSB0
udevadm info --query=property --name=/dev/ttyUSB1
```

重点对照 `ID_SERIAL_SHORT`、`ID_USB_INTERFACE_NUM`、`ID_PATH` 和 `DEVLINKS`。下表是字段关系示例，不是任何设备都会返回的固定值：

| 属性 | 第一个接口 | 第二个接口 | 识别层级 |
| --- | --- | --- | --- |
| `ID_SERIAL_SHORT` | 同一个序列号 | 同一个序列号 | 整台 USB 适配器 |
| `ID_USB_INTERFACE_NUM` | `00` | `01` | 适配器内部接口 |
| `ID_PATH` | 对应接口的拓扑路径 | 另一接口的拓扑路径 | 主机端口与接口位置 |
{.table-readable}

如果实际属性确认能这样区分，可使用下面的 `.rules` 内容。这里的 `0403/6010` 只是示例 VID/PID，序列号占位符必须替换，接口号也须按实测填写：

```text
SUBSYSTEM=="tty", ENV{ID_VENDOR_ID}=="0403", ENV{ID_MODEL_ID}=="6010", ENV{ID_SERIAL_SHORT}=="REPLACE_WITH_SERIAL", ENV{ID_USB_INTERFACE_NUM}=="00", SYMLINK+="ttyLeftGripper", GROUP="dialout", MODE="0660"
SUBSYSTEM=="tty", ENV{ID_VENDOR_ID}=="0403", ENV{ID_MODEL_ID}=="6010", ENV{ID_SERIAL_SHORT}=="REPLACE_WITH_SERIAL", ENV{ID_USB_INTERFACE_NUM}=="01", SYMLINK+="ttyRightGripper", GROUP="dialout", MODE="0660"
```

这些 `ENV` 属性通常由前面的系统规则导入，因此自定义规则放在 `99-...rules`，并核对本机实际规则顺序。以 [systemd v249 的串口规则](https://github.com/systemd/systemd/blob/v249/rules.d/60-serial.rules)为例，默认 `by-id` 名称包含接口号，部分驱动还附带端口号；若一个接口内部仍有多个串口，仅添加接口号也可能不够。

不要为凑出同样的效果，把 USB 设备层的 `ATTRS{serial}` 与另一父层的 `ATTRS{bInterfaceNumber}` 直接拼在同一条规则里。多个父设备匹配必须在同一父节点同时成立；`ENV` 匹配的是当前设备已导入的属性，两者的匹配机制不同。[udev 规则匹配说明](https://github.com/systemd/systemd/blob/v249/man/udev.xml)

若属性不存在、设备序列号重复，或驱动布局不同，应回到 `by-id`／`by-path` 和 attribute-walk 的实际输出。`by-path` 绑定的是连接位置，换主机端口或 USB 拓扑可能改变它；`by-id` 也需要设备提供足够独特且稳定的身份信息。

## 8. 重载 udev 规则

保存文件后，重载 udev 规则：

```sh
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=tty --sysname-match=ttyUSB0
```

## 9. 验证

在设备停止运动、通信程序退出后重新插拔，检查新链接。重载规则不会自动修正所有已存在节点；上面的 trigger 只针对已确认的 ttyUSB0，不对全系统广播重触发。

检查是否创建了新的符号链接：

```sh
ls -l /dev/tty*
```

![列出串口设备并检查别名链接](ls.png)

查看情况如下：

```text
[root@linux ~]# ls -l /dev/ttyLeftGripper
lrwxrwxrwx 1 root root         3月 11 16:41 /dev/ttyLeftGripper -> ttyUSB1
[root@linux ~]# ls -l /dev/ttyRightGripper
lrwxrwxrwx 1 root root         3月 11 16:41 /dev/ttyRightGripper -> ttyUSB0
```

![确认两个夹爪别名分别指向对应串口设备](ls_1.png)

### 别名存在之后，还要核对它指向谁

在两台设备都已连接时，分别检查最终节点与属性，而不只是看到符号链接名称：

```sh
readlink -e /dev/ttyLeftGripper
readlink -e /dev/ttyRightGripper
udevadm info --query=property --name=/dev/ttyLeftGripper
udevadm info --query=property --name=/dev/ttyRightGripper
```

如果左右角色应对应不同串口，两个别名不应解析到同一个设备节点。按先左后右、先右后左、同时插入及交换主机端口几种顺序检查；记录预期 serial、接口号和实际结果。采用 `by-path` 绑定时，交换端口会改变角色，验收标准应与选择的身份规则一致。

USB 串口别名最终识别的是适配器及端口，**不会自动证明线缆另一端仍连接原来的执行器**。应用建立连接后，还应通过设备协议能够提供的型号、固件或唯一身份进行核对，再进入正常控制。只靠“成功打开一个串口”无法发现接线角色交换；断连后也需要重新打开并重新确认，已有文件描述符不会因同名链接重新出现就自动连接到新设备。

本文的规则用于说明匹配方法，具体设备仍需完成上述插拔和身份验收。


## 两台同型号设备互换 USB 口后，名字应跟谁走？ {#worked-case}

假设左、右两个采集器的型号相同，序列号分别为 A 和 B。先记录当前符号链接的目标及目标设备的序列号，再在停用采集后互换接口复查。系统分配的串口编号可能变化。

若名称代表某台采集器，原来指向 A 的链接应继续指向 A。若名称代表工位插口，链接应跟随插口，此时读到 B 反而正确。先写下这条验收规则，才能决定按设备身份还是按物理路径匹配。

### 用三份快照拆开两个变化 {#role-snapshots}

先假定适配器都只有一个接口。P1、P2 是主机上的插口，表中的 0 和 1 是 `ttyUSB` 后面的数字。

| 快照 | P1 上的序列号与节点 | P2 上的序列号与节点 | 找 A | 找 P1 |
| --- | --- | --- | --- | --- |
| ① 初次连接 | A，0 | B，1 | 0 | 0 |
| ② 只改变枚举顺序 | A，1 | B，0 | 1 | 1 |
| ③ 在②的基础上交换插口 | B，0 | A，1 | 1 | 0 |
{.table-readable}

① 到 ② 检查是否误用了节点编号。② 到 ③ 才能检验规则跟着序列号还是插口。只拿第一行做验收，三种写法都可能通过。

可用 [离线别名练习](serial_roles.py) 重放三张表。下列代码只读内存中的属性，最后插入两条共享序列号、接口号不同的记录。若一条规则匹配零个或多个节点，程序会拒绝选择，保留调查线索。

```python
def resolve(rows, **wanted):
    if not wanted or any(not value for value in wanted.values()):
        raise ValueError("empty identity")
    hits = [row["node"] for row in rows
            if all(row.get(key) == value for key, value in wanted.items())]
    if len(hits) != 1:
        raise ValueError(f"expected one port, got {hits}")
    return hits[0]


def snapshot(first, second):
    return [dict(path=path, serial=serial, node=node)
            for path, (serial, node) in zip(("P1", "P2"), (first, second))]


for rows in (snapshot(("A", 0), ("B", 1)),
             snapshot(("A", 1), ("B", 0)),
             snapshot(("B", 0), ("A", 1))):
    print("A", resolve(rows, serial="A"), "P1", resolve(rows, path="P1"))

ports = [dict(serial="D", interface="00", node=0),
         dict(serial="D", interface="01", node=1)]
for rule in (dict(serial="D"), dict(serial="E")):
    try:
        resolve(ports, **rule)
    except ValueError as error:
        print(error)
    else:
        raise AssertionError("ambiguous or absent port accepted")
print("D/01", resolve(ports, serial="D", interface="01"))
```

最后一行应得到 `D/01 1`。这里故意把接口号保留为字符串 `"01"`。这段练习展示属性选择的结果，不会执行 udev 规则，也没有检查操作系统中已有的链接。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 两台同型号适配器都命中了同一个别名。改用序列号后还有什么情况需要继续区分？</summary>

供应商与产品编号只能区分型号。若两台设备各有稳定且唯一的序列号，可分别匹配。若同一台适配器的多个串口共享序列号，还需要接口号等信息区分，检查每条规则究竟命中了几个节点。

[回看多口适配器的区分方法](#multi-interface-serial)

</details>

<details class="blog-question">
<summary>2. 管理员能打开串口，应用却报权限不足。给登录用户加了组，为什么服务仍可能失败？</summary>

先确认服务实际以谁的身份运行，再查目标节点的属组和权限。已有进程还可能沿用旧的组列表。核对新会话中实际生效的组，不能用管理员的测试结果替代服务账户的结果。

[回看设备节点与访问权限](#2-检查设备权限)

</details>

**动手验收** 在交换 USB 端口前后分别对照别名、节点、序列号与接口号。再由实际运行身份验证访问权限，确保两个设备不会竞争一个别名。
