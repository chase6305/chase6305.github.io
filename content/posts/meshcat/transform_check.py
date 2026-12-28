"""Inspect MeshCat 0.3.2 client messages in memory. Does not start a server."""
import meshcat
import meshcat.geometry as g
import meshcat.transformations as tf
import numpy as np
import umsgpack


class Capture:
    web_url = "recording://offline"

    def __init__(self):
        self.matrices = {}
        self.messages = []

    def send(self, command):
        # The payload carries the 16 entries in column-major order.
        data = umsgpack.unpackb(umsgpack.packb(command.lower()))
        self.messages.append((data["type"], data["path"]))
        if data["type"] == "set_transform":
            self.matrices[data["path"]] = np.reshape(data["matrix"], (4, 4), order="F")


def main():
    capture = Capture()
    vis = meshcat.Visualizer(window=capture)
    cylinder = vis["demo/cylinder"]
    cylinder.set_object(g.Cylinder(0.6, 0.15))
    move = tf.translation_matrix([0, .5, .3])
    turn = tf.rotation_matrix(np.pi / 2, [1, 0, 0])
    cylinder.set_transform(move @ turn)
    matrix = capture.matrices["/meshcat/demo/cylinder"]
    endpoints = [matrix @ [0, y, 0, 1] for y in (-.3, .3)]
    np.testing.assert_allclose(endpoints, [[0, .5, 0, 1], [0, .5, .6, 1]], atol=1e-12)
    print("Cylinder endpoints (m):", np.round(endpoints, 6)[:, :3].tolist())
    np.testing.assert_allclose((turn @ move)[:3, 3], [0, -.3, .5], atol=1e-12)

    vis["base/tool"].set_transform(tf.translation_matrix([.2, 0, 0]))
    child = capture.matrices["/meshcat/base/tool"]
    for degrees, expected in [(0, [1.2, 0, 0]), (90, [1, .2, 0]), (180, [.8, 0, 0])]:
        vis["base"].set_transform(tf.translation_matrix([1, 0, 0]) @
                                  tf.rotation_matrix(np.deg2rad(degrees), [0, 0, 1]))
        parent = capture.matrices["/meshcat/base"]
        position = (parent @ child)[:3, 3]
        np.testing.assert_allclose(position, expected, atol=1e-12)
        print(f"{degrees:3d} deg ->", np.round(position, 6).tolist())
    if capture.messages.count(("set_transform", "/meshcat/base/tool")) != 1:
        raise AssertionError("Only the parent should change across the three poses")


if __name__ == "__main__":
    main()
