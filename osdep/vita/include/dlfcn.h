#ifndef _MPV_VITA_DLFCN_H_
#define _MPV_VITA_DLFCN_H_

/*
 * PS Vita has no dynamic loader for shared objects in the usual sense, and
 * mpv builds libmpv as a static library on this platform. Provide the minimal
 * declarations so that <dlfcn.h> consumers compile; any actual use will fail
 * at link time, which is intentional.
 */

#define RTLD_LAZY   0x0001
#define RTLD_NOW    0x0002
#define RTLD_GLOBAL 0x0100
#define RTLD_LOCAL  0x0000
#define RTLD_DEFAULT ((void *)0)

#ifdef __cplusplus
extern "C" {
#endif

void *dlopen(const char *file, int mode);
int dlclose(void *handle);
void *dlsym(void *handle, const char *name);
char *dlerror(void);

#ifdef __cplusplus
}
#endif

#endif
