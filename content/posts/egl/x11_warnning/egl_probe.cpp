// A single offscreen OpenGL ES 2 frame. No window, swap or front-buffer access.
#include <EGL/egl.h>
#include <GLES2/gl2.h>
#include <array>
#include <iomanip>
#include <iostream>
#include <string_view>

struct Session {
    EGLDisplay display = EGL_NO_DISPLAY;
    EGLSurface buffer = EGL_NO_SURFACE;
    EGLContext context = EGL_NO_CONTEXT;
    ~Session() {
        if (display == EGL_NO_DISPLAY) return;
        eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (context != EGL_NO_CONTEXT) eglDestroyContext(display, context);
        if (buffer != EGL_NO_SURFACE) eglDestroySurface(display, buffer);
        eglTerminate(display);
    }
};

int fail(const char* stage) {
    const auto error = eglGetError();
    std::cerr << stage << " failed, EGL status 0x" << std::hex << error << '\n';
    return 1;
}

int main(int argc, char** argv) {
    const bool skip = argc == 2 && std::string_view(argv[1]) == "--skip-patch";
    if (argc > 1 && !skip) {
        std::cerr << "Usage: egl_probe [--skip-patch]\n";
        return 64;
    }

    constexpr int width = 64, height = 48;
    Session s;
    s.display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (s.display == EGL_NO_DISPLAY) return fail("eglGetDisplay");
    EGLint major, minor;
    if (!eglInitialize(s.display, &major, &minor)) return fail("eglInitialize");
    std::cout << "EGL " << major << '.' << minor << "  "
              << eglQueryString(s.display, EGL_VENDOR) << '\n';
    if (!eglBindAPI(EGL_OPENGL_ES_API)) return fail("eglBindAPI");

    const EGLint requirements[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE
    };
    EGLConfig config;
    EGLint matches = 0;
    if (!eglChooseConfig(s.display, requirements, &config, 1, &matches))
        return fail("eglChooseConfig");
    if (matches != 1) {
        std::cerr << "No RGBA8 pbuffer config for OpenGL ES 2\n";
        return 1;
    }
    const EGLint dimensions[] = {EGL_WIDTH, width, EGL_HEIGHT, height, EGL_NONE};
    s.buffer = eglCreatePbufferSurface(s.display, config, dimensions);
    if (s.buffer == EGL_NO_SURFACE) return fail("eglCreatePbufferSurface");
    const EGLint options[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
    s.context = eglCreateContext(s.display, config, EGL_NO_CONTEXT, options);
    if (s.context == EGL_NO_CONTEXT) return fail("eglCreateContext");
    if (!eglMakeCurrent(s.display, s.buffer, s.buffer, s.context))
        return fail("eglMakeCurrent");
    std::cout << "renderer " << glGetString(GL_RENDERER) << '\n';

    glDisable(GL_DITHER);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    if (!skip) {
        glEnable(GL_SCISSOR_TEST);
        glScissor(16, 12, 32, 24);
        glClearColor(1, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glDisable(GL_SCISSOR_TEST);
    }
    std::array<GLubyte, width * height * 4> image{};
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, image.data());
    if (auto e = glGetError(); e != GL_NO_ERROR) {
        std::cerr << "OpenGL ES error 0x" << std::hex << e << '\n';
        return 1;
    }

    int red = 0, blue = 0, errors = 0;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int i = 4 * (y * width + x);
            const bool inside = x >= 16 && x < 48 && y >= 12 && y < 36;
            const bool exact = image[i+1] == 0 && image[i+3] == 255;
            const bool r = exact && image[i] == 255 && image[i+2] == 0;
            const bool b = exact && image[i] == 0 && image[i+2] == 255;
            red += r;
            blue += b;
            errors += !(inside ? r : b);
        }
    }
    std::cout << "red=" << red << " blue=" << blue << " wrong=" << errors << '\n';
    return errors == 0 ? 0 : 2;
}
