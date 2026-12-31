---
title: "在 Linux 上为机器人直连网卡设置固定 IP"
date: 2025-02-21
lastmod: 2026-12-15
draft: false
tags: ["Linux Networking", "IP Configuration"]
categories: ["系统与工具"]
authors: ["chase"]
summary: "配置 Ubuntu 静态 IP 时核对网络接口、renderer、路由与 DNS，使用 Netplan 检查和回滚机制降低断连风险。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "配置 Ubuntu 静态 IP 时核对网络接口、renderer、路由与 DNS，使用 Netplan 检查和回滚机制降低断连风险。"
contentLanguage: "zh-CN"
reading_prerequisites: "Linux 网络接口与路由"
reading_focus: "查到机器人地址的实际出口网卡，远程改配置前保留回退通道。"
related_posts:
  - "/posts/network-protocol/c++_udp"
  - "/posts/network-protocol/c++_tcp"
---

Ubuntu 固定 IP 配置应先确认网卡名称与当前网络管理方式。下面使用 Netplan；IP、网关和 DNS 均为示例，实际值需要与局域网规划一致，避免与 DHCP 地址池或其他设备冲突。

<!-- reading-guide -->

## 1. 查看当前网络

```bash
ip -br address
ip route
ls /etc/netplan
sudo netplan get
```

编辑当前实际生效的 YAML，避免新增多个文件重复配置同一接口。桌面系统可能由 NetworkManager 管理；只连接机器人设备的网口通常不需要默认网关。

## 2. 配置示例

### 机器人直连：配置地址即可，不添加默认网关

假设电脑的 Wi-Fi 已负责上网，机器人使用固定地址 `192.168.50.10/24`，有线接口 `enp3s0` 连接机器人。可将该有线接口设为 `192.168.50.2/24`：

```yaml
network:
  version: 2
  renderer: networkd
  ethernets:
    enp3s0:
      dhcp4: false
      addresses:
        - 192.168.50.2/24
```

这个示例只描述机器人网口，不应覆盖现有 Wi-Fi 或其他接口的配置。`renderer` 仍以现有管理方式为准。两端都在 `192.168.50.0/24`，同网段通信不需要经过路由器，也不需要为了连接这个 IP 配置 DNS。

| 接口职责 | 地址示例 | 默认路由 |
| --- | --- | --- |
| 电脑机器人网口 | `192.168.50.2/24` | 不添加 |
| 机器人 | `192.168.50.10/24` | 此直连通信不依赖网关 |
| 电脑联网网口或 Wi-Fi | 保留当前网络分配 | 保留联网网络提供的路由 |
{.table-readable}

机器人子网应避开 Wi-Fi、VPN 和容器网络使用的网段。两块网卡都配置到同一个 `192.168.1.0/24`，往往比“没设 DNS”更容易造成机器人流量走错接口；先核对实际路由，不要只改网关优先级。

### 该有线接口需要经路由器上网时

假设接口为 `enp3s0`，使用 systemd-networkd 管理。保留现有 renderer，只有明确要切换网络管理方式时才修改它：

```yaml
network:
  version: 2
  renderer: networkd
  ethernets:
    enp3s0:
      dhcp4: false
      addresses:
        - 192.168.1.100/24
      routes:
        - to: default
          via: 192.168.1.1
      nameservers:
        addresses:
          - 192.168.1.1
```

这里使用 `routes` 表达默认路由。它与上面的机器人直连配置是两种用途，不要在不同 YAML 文件里同时给同一接口套用两份示例。

## 3. 检查并试用配置

```bash
sudo netplan generate
sudo netplan try
```

`generate` 检查并生成配置；`try` 提供限时确认与回退机制，但回退仍需复核。通过 SSH 修改网络时，应保留备用访问手段，确认远程连接可用后再接受配置。[Netplan 官方示例](https://netplan.readthedocs.io/en/stable/examples/)

## 4. 分层验证

```bash
ip -br address
ip route
ping -c 3 192.168.1.1
resolvectl status
```

接口地址正确、能到达网关、DNS 正常是三个不同检查。目标设备不响应 ping 时，也应结合其 ICMP 设置和实际服务端口判断。

对前述机器人直连场景，更有用的是先询问内核将如何访问机器人：

```bash
ip route get 192.168.50.10
ip neigh show dev enp3s0
```

第一条输出应包含预期的 `dev enp3s0` 和 `src 192.168.50.2`。它执行的是路由查询，不会证明网线和目标设备已经连通。[`ip route get` 的定义](https://github.com/iproute2/iproute2/blob/main/man/man8/ip-route.8.in)与简单列出主路由表不同，存在 VPN 或策略路由时尤其值得检查。

若访问过目标后，邻居表仍是 `INCOMPLETE` 或 `FAILED`，优先排查网线、接口、地址冲突、子网和设备供电；若邻居已解析、应用仍连接失败，再核对服务监听地址、端口与防火墙。没有发起过通信时邻居表为空是正常现象。

使用 Netplan 的系统不需要把 `systemctl restart networking` 当作通用收尾步骤；服务名称和管理方式取决于实际后端。


## 网线接对了，为什么流量仍走错网卡？ {#worked-case}

假设办公网卡和设备直连网卡都配置了 192.168.10.0/24，目标是 192.168.10.20。两条直连路由的前缀长度相同，仅凭地址看不出系统会选哪个出口。

先用只读查询 `ip route get 192.168.10.20` 查看当前选中的设备和源地址。若出口是办公网卡，先处理网段重叠或选路问题。即使出口正确，这条查询也没有发起应用层连接，不能据此认定设备服务正常。

### 只改最后一个数字，为什么还要看两边的前缀？ {#prefix-test}

把电脑固定在 `192.168.50.2/24`。机器人从 `192.168.50.10/25` 换到 `192.168.50.130/25`，前面三个数字没变。电脑按自己的前缀仍把对方划在本地，但机器人按自己的前缀看到的网段已是 `192.168.50.128/25`，不包含电脑地址。

[离线前缀练习](prefix_check.py) 只用 Python 标准库对地址做集合运算，不查询本机网络，也不会发送数据包。

```python
from ipaddress import IPv4Interface


def same_link_candidates(computer, robot, other):
    pc, peer, extra = map(IPv4Interface, (computer, robot, other))
    return (peer.ip in pc.network, pc.ip in peer.network,
            peer.ip in extra.network)


pc = "192.168.50.2/24"
cases = [
    ("192.168.50.10/25",  "192.168.1.5/24"),
    ("192.168.50.130/25", "192.168.1.5/24"),
    ("192.168.50.130/24", "192.168.1.5/24"),
    ("192.168.50.130/24", "192.168.50.5/24"),
]
for robot, wifi in cases:
    print(robot, wifi, same_link_candidates(pc, robot, wifi))
```

| 行 | 电脑网口的前缀包含机器人 | 机器人的前缀包含电脑 | 另一网卡的前缀也包含机器人 |
| --- | --- | --- | --- |
| 1 | 是 | 是 | 否 |
| 2 | 是 | 否 | 否 |
| 3 | 是 | 是 | 否 |
| 4 | 是 | 是 | 是 |
{.table-readable .table-compact}

第 2 行提示要查回程。第 4 行的两个候选接口有相同的前缀长度，仍要看实际选路。表中没有模拟网关、策略路由或防火墙，不能从第一行推断应用一定能通信。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 能访问直连设备的 IP 地址，域名却解析失败。哪几项验证仍然缺失？</summary>

直连通信只覆盖到该设备的路径。还要核对接口与前缀、其他目标选择的出口、需要时的网关、DNS 服务器和应用实际使用的服务。单个目标是否响应 ICMP 无法代替这些检查。

[回看按层验证连接的方法](#4-分层验证)

</details>

<details class="blog-question">
<summary>2. 配置文件通过语法检查，为什么仍可能让远程管理会话中断？</summary>

语法检查无法判断地址是否已被占用，也不能保证新路由仍会把回复送回原管理端。先保留旧配置和独立可用的回退通道，分开验证设备网络与管理网络。

[回看配置试用与回退准备](#3-检查并试用配置)

</details>

**动手验收** 对照修改前后的接口、地址、路由与 DNS 记录。分别核对直连目标、实际服务和管理入口，在具备回退条件的测试环境里验证配置能否持久生效。
