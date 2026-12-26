#pragma once
#include <stdlib.h>

// Android Bionic added aligned_alloc() in API 28; map it to posix_memalign()
// (available since API 17 and freeable via free()) for minSdk 24 builds.
#if defined(__ANDROID__) && defined(__ANDROID_API__) && (__ANDROID_API__ < 28)
static inline void *pl_aligned_alloc_compat(size_t alignment, size_t size) {
    void *ptr = NULL;
    size_t align = alignment < sizeof(void *) ? sizeof(void *) : alignment;
    if (posix_memalign(&ptr, align, size) != 0) {
        return NULL;
    }
    return ptr;
}
#define aligned_alloc(alignment, size) pl_aligned_alloc_compat((alignment), (size))
#endif
