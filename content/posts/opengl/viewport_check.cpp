// Linux/GLX check for the GLUT article. Link this file with the example's
// init, reshape and display functions (see README.md in glut-teapot.zip).
#include <GL/glut.h>
#include <GL/glx.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

void init();
void reshape(int width, int height);
void display();

struct Bounds {
    int left;
    int bottom;
    int width;
    int height;
    int pixels;
};

Bounds measure(int width, int height) {
    reshape(width, height);
    display();
    glFinish();
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    std::vector<unsigned char> rgb(3 * width * height);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());
    // In this scene the lower left pixel is always in the background.
    int left = width, right = -1, bottom = height, top = -1, pixels = 0;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            auto pixel = rgb.data() + 3 * (y * width + x);
            if (std::memcmp(rgb.data(), pixel, 3) == 0) continue;
            ++pixels;
            left = std::min(left, x);
            right = std::max(right, x);
            bottom = std::min(bottom, y);
            top = std::max(top, y);
        }
    }
    const Bounds b{left, bottom, right - left + 1, top - bottom + 1, pixels};
    std::printf("%dx%d viewport, origin (%d,%d), bounds %dx%d, %d pixels\n",
                width, height, b.left, b.bottom, b.width, b.height, b.pixels);
    return b;
}

void triangle(double z, unsigned char red, unsigned char blue) {
    glColor3ub(red, 0, blue);
    glBegin(GL_TRIANGLES);
    glVertex3d(-1, -1, z);
    glVertex3d(1, -1, z);
    glVertex3d(0, 1, z);
    glEnd();
}

bool check_depth(bool enabled) {
    if (enabled) glEnable(GL_DEPTH_TEST);
    else glDisable(GL_DEPTH_TEST);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    triangle(1, 255, 0);    // red, nearer to the eye at z = 10
    triangle(-1, 0, 255);   // blue, drawn last
    unsigned char pixel[3] = {};
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(400, 200, 1, 1, GL_RGB, GL_UNSIGNED_BYTE, pixel);
    std::printf("depth %s, RGB (%d,%d,%d)\n",
                enabled ? "on" : "off", pixel[0], pixel[1], pixel[2]);
    return enabled ? pixel[0] > pixel[2] : pixel[2] > pixel[0];
}

int main(int argc, char** argv) {
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_RGB | GLUT_SINGLE | GLUT_DEPTH);
    glutInitWindowSize(800, 400);
    const int window = glutCreateWindow("Viewport check");
    init();
    GLint bits = 0;
    glGetIntegerv(GL_DEPTH_BITS, &bits);
    const bool ready = bits > 0 && glIsEnabled(GL_DEPTH_TEST)
        && glutGet(GLUT_WINDOW_WIDTH) >= 800 && glutGet(GLUT_WINDOW_HEIGHT) >= 400;
    std::printf("Renderer %s, depth bits %d\n", glGetString(GL_RENDERER), bits);
    const auto a = measure(600, 400);
    const auto b = measure(800, 400);
    // Different drivers may round raster edges differently.
    const bool geometry = a.pixels > 0 && b.pixels > 0
        && std::abs(a.width - b.width) <= 1 && std::abs(a.height - b.height) <= 1
        && std::abs(b.left - a.left - 100) <= 1 && std::abs(b.bottom - a.bottom) <= 1;
    glDisable(GL_LIGHTING);
    const bool nearer = check_depth(true);
    const bool last = check_depth(false);
    glFinish();
    const bool clean = glGetError() == GL_NO_ERROR;
    // Release the GLX drawable before destroying its X11 window.
    auto* connection = glXGetCurrentDisplay();
    glXWaitGL();
    XSync(connection, False);
    const bool released = glXMakeCurrent(connection, None, nullptr);
    glutDestroyWindow(window);
    const bool passed = ready && geometry && nearer && last && clean && released;
    std::puts(passed ? "Checks passed" : "Check the viewport, context and depth buffer");
    return passed ? 0 : 1;
}
