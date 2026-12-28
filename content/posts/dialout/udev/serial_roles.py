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
