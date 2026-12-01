/* Optional host memory observer, on every host: the host's own writes into
 * guest memory that no page fault reports (a read(2) or Win32 ReadFile into a
 * guest buffer: the kernel writes it, the process takes no fault), bracketed
 * for a write tracker. Install/remove only while guest callers are stopped.
 * Descriptor/context must outlive every matching write lease. This is host
 * bookkeeping; no Xbox renderer or memory policy is imposed here. */
#ifndef XBOXRECOMP_MEMORY_OBSERVER_H
#define XBOXRECOMP_MEMORY_OBSERVER_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct W32MemoryObserver {
    void *context;
    void (*begin_write)(void *,void *,size_t);
    void (*end_write)(void *,void *,size_t);
    void (*invalidate)(void *,void *,size_t);
} W32MemoryObserver;
void w32_set_memory_observer(const W32MemoryObserver *);
const W32MemoryObserver *w32_memory_write_begin(void *,size_t);
void w32_memory_write_end(const W32MemoryObserver *,void *,size_t);
void w32_memory_invalidate(void *,size_t);
#ifdef __cplusplus
}
#endif
#endif
