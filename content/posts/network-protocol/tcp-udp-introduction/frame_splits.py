def decode_chunks(chunks, max_length=1024):
    if type(max_length) is not int or max_length < 0:
        raise ValueError("invalid maximum length")
    buffer = bytearray()
    messages = []
    for chunk in chunks:
        buffer.extend(chunk)
        while len(buffer) >= 4:
            length = int.from_bytes(buffer[:4], "big")
            if length > max_length:
                raise ValueError("message exceeds the configured limit")
            if len(buffer) < 4 + length:
                break
            messages.append(bytes(buffer[4:4 + length]))
            del buffer[:4 + length]
    if buffer:
        raise ValueError("stream ended in the middle of a message")
    return messages


expected = [b"HELLO", "机械臂".encode("utf-8"), b""]
wire = b"".join(len(body).to_bytes(4, "big") + body for body in expected)
def check():
    if decode_chunks(bytes([b]) for b in wire) != expected:
        raise AssertionError("one-byte reads failed")

    count = 0
    for i in range(len(wire) + 1):
        for j in range(i, len(wire) + 1):
            if decode_chunks((wire[:i], wire[i:j], wire[j:])) != expected:
                raise AssertionError((i, j))
            count += 1

    # 0, 4+5, 9+4+9, 22+4
    boundaries = {0: [], 9: expected[:1], 22: expected[:2], 26: expected}
    for end in range(len(wire) + 1):
        try:
            actual = decode_chunks([wire[:end]])
        except ValueError:
            if end in boundaries:
                raise
        else:
            if actual != boundaries.get(end):
                raise AssertionError(("unexpected end", end, actual))

    try:
        decode_chunks([(1025).to_bytes(4, "big")])
    except ValueError as error:
        if "exceeds" not in str(error):
            raise
    else:
        raise AssertionError("oversized frame accepted")
    print(count, "split pairs,", len(wire) + 1, "end positions")


if __name__ == "__main__":
    check()
