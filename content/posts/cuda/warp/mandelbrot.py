import argparse
import numpy as np
import warp as wp


@wp.func
def shade(c: wp.vec2):
    z = wp.vec2(0.0, 0.0)
    steps = int(0)
    while wp.length(z) <= 2.0 and steps < 200:
        z = wp.vec2(z[0] * z[0] - z[1] * z[1] + c[0],
                    2.0 * z[0] * z[1] + c[1])
        steps += 1
    if wp.length(z) > 2.0:
        smooth = float(steps) + 1.0 - wp.log2(wp.log2(wp.length(z)))
        return wp.clamp(smooth / 200.0, 0.0, 1.0)
    return 1.0


@wp.kernel
def paint(p: wp.array2d(dtype=wp.float32), t: float):
    i, j = wp.tid()
    zoom = 2.8 + wp.sin(t * 0.2) * 0.5
    center_x = -0.5 + wp.cos(t * 0.1) * 0.1
    center_y = wp.sin(t * 0.15) * 0.1
    x = ((float(j) + 0.5) / float(p.shape[1]) - 0.5) * zoom + center_x
    y = ((float(i) + 0.5) / float(p.shape[0]) - 0.5) * zoom + center_y
    p[i, j] = shade(wp.vec2(x, y))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.preview:
        import cv2
    pixels = wp.zeros((256, 256), dtype=wp.float32, device="cpu")
    try:
        for frame in range(120 if args.preview else 1):
            wp.launch(paint, dim=pixels.shape, inputs=[pixels, frame * 0.05],
                      device=pixels.device)
            values = pixels.numpy()
            if not np.isfinite(values).all() or not 0 <= values.min() < values.max() <= 1:
                raise ValueError("Check kernel output before converting to bytes")
            if frame == 0:
                print(values.shape, float(values.min()), float(values.max()))
            if args.preview:
                image = np.rint(values * 255).astype(np.uint8)
                cv2.imshow("Mandelbrot", cv2.applyColorMap(image, cv2.COLORMAP_MAGMA))
                if cv2.waitKey(10) & 0xFF == ord("q"):
                    break
    finally:
        if args.preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
