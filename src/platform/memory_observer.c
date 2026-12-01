/* memory_observer.h: one observer pointer, read with acquire. */
#include "memory_observer.h"
#include <stdatomic.h>

static _Atomic(const W32MemoryObserver *) s_memory_observer;
void w32_set_memory_observer(const W32MemoryObserver *observer)
{
    atomic_store_explicit(&s_memory_observer,observer,memory_order_release);
}
const W32MemoryObserver *w32_memory_write_begin(void *memory,size_t bytes)
{
    const W32MemoryObserver *observer=atomic_load_explicit(&s_memory_observer,memory_order_acquire);
    if(observer && observer->begin_write) observer->begin_write(observer->context,memory,bytes);
    return observer;
}
void w32_memory_write_end(const W32MemoryObserver *observer,void *memory,size_t bytes)
{
    if(observer && observer->end_write) observer->end_write(observer->context,memory,bytes);
}
void w32_memory_invalidate(void *memory,size_t bytes)
{
    const W32MemoryObserver *observer=atomic_load_explicit(&s_memory_observer,memory_order_acquire);
    if(observer && observer->invalidate) observer->invalidate(observer->context,memory,bytes);
}
