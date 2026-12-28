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
