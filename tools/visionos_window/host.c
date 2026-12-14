// The visionOS presentation check (tools/visionos_window.py): a stand-in for Perry's game loop on
// UIKit (perry-runtime's ios_game_loop.rs: the same main, app delegate and scene contract), enough
// for the visionOS crate to open its flat window and draw a known frame: cleared to (26, 77, 153),
// with a red rectangle in the middle third (Bloom's colours are 0 to 255), for 600 frames. With
// WINDOW_TEST_CAPTURE=<png> it reads Bloom's swapchain back at frame 300 (bloom_take_screenshot).
// It prints "[window-test] done" after the last frame and then idles, so the window stays up.
#include <objc/runtime.h>
#include <objc/message.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdbool.h>
#include <unistd.h>
#include <stdlib.h>
#include <CoreFoundation/CoreFoundation.h>

extern int UIApplicationMain(int, char **, CFStringRef, CFStringRef);
extern void perry_register_native_classes(void);
extern void perry_scene_will_connect(const void *scene);
extern void bloom_init_window(double w, double h, const unsigned char *title, double fullscreen);
extern void bloom_begin_drawing(void);
extern void bloom_end_drawing(void);
extern void bloom_clear_background(double r, double g, double b, double a);
extern void bloom_draw_rect(double x, double y, double w, double h, double r, double g, double b, double a);
extern double bloom_get_screen_width(void);
extern double bloom_get_screen_height(void);
extern void bloom_take_screenshot(const unsigned char *path);
#include <string.h>
#include <stdint.h>

// A Perry string: five u32 (utf16 length, byte length, capacity, refcount, flags), then the bytes.
static const unsigned char *perry_string(const char *s) {
    static _Alignas(8) unsigned char buf[1024];
    uint32_t n = (uint32_t)strlen(s), h[5] = {n, n, n, 0, 0};
    memcpy(buf, h, sizeof h);
    memcpy(buf + sizeof h, s, n);
    return buf;
}

static atomic_ullong connected_scene;
static atomic_bool classes_registered;

unsigned long long perry_ios_get_connected_scene(void) { return atomic_load(&connected_scene); }
void perry_ios_classes_registered(void) { atomic_store(&classes_registered, true); }

static BOOL did_finish_launching(id self, SEL cmd, id app, id opts) {
    perry_scene_will_connect(NULL);
    return YES;
}

static void fallback_will_connect(id self, SEL cmd, id scene, id session, id opts) {
    if (!scene) return;
    atomic_store(&connected_scene, (unsigned long long)scene);
    perry_scene_will_connect(scene);
}

static void register_classes(void) {
    if (!objc_getClass("PerryGameLoopAppDelegate")) {
        Class c = objc_allocateClassPair(objc_getClass("UIResponder"), "PerryGameLoopAppDelegate", 0);
        class_addMethod(c, sel_registerName("application:didFinishLaunchingWithOptions:"),
                        (IMP)did_finish_launching, "B32@0:8@16@24");
        Protocol *p = objc_getProtocol("UIApplicationDelegate");
        if (p) class_addProtocol(c, p);
        objc_registerClassPair(c);
    }
}

static void register_fallback_scene_delegate(void) {
    if (objc_getClass("PerrySceneDelegate")) return;
    Class c = objc_allocateClassPair(objc_getClass("UIResponder"), "PerrySceneDelegate", 0);
    class_addMethod(c, sel_registerName("scene:willConnectToSession:connectionOptions:"),
                    (IMP)fallback_will_connect, "v48@0:8@16@24@32");
    Protocol *p = objc_getProtocol("UIWindowSceneDelegate");
    if (p) class_addProtocol(c, p);
    objc_registerClassPair(c);
}

static void *game(void *arg) {
    // No title: the crate reads a null one as empty.
    bloom_init_window(1280, 720, NULL, 0);
    fprintf(stderr, "[window-test] window up\n");
    for (int frame = 0; frame < 600; frame++) {
        double w = bloom_get_screen_width(), h = bloom_get_screen_height();
        bloom_begin_drawing();
        bloom_clear_background(26, 77, 153, 255);
        bloom_draw_rect(w / 3, h / 3, w / 3, h / 3, 255, 0, 0, 255);
        bloom_end_drawing();
        if (frame == 300 && getenv("WINDOW_TEST_CAPTURE")) bloom_take_screenshot(perry_string(getenv("WINDOW_TEST_CAPTURE")));
        if (frame == 0 || frame == 120) fprintf(stderr, "[window-test] frame %d drawn at %.0fx%.0f\n", frame, w, h);
    }
    fprintf(stderr, "[window-test] done\n");
    for (;;) sleep(60);
    return NULL;
}

int main(int argc, char **argv) {
    register_classes();
    pthread_t t;
    pthread_create(&t, NULL, game, NULL);
    perry_register_native_classes();
    register_fallback_scene_delegate();
    return UIApplicationMain(argc, argv, NULL, CFSTR("PerryGameLoopAppDelegate"));
}

// Perry's runtime makes its strings; nothing in this test reads one back.
void *js_string_from_bytes(const unsigned char *data, unsigned int len) { return NULL; }
