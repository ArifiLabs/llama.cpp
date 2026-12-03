#pragma once

// lane-308 S1 (port onto base-v6): the NVMe disk-tensor registry subset of the fork header (b61ddcec32 / 6b52a579d2).
// The fork's moe-cache PROVIDER API (ggml_moe_cache_api, sched_set_moe_cache) is not ported: the expert pool calls none of it,
// and the base keeps upstream's own llama_moe_cache (llama-moe-cache.h) untouched.

#include "ggml-backend.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_moe_cache_tensor_desc {
    const char * name;
    const void * data;
    size_t expert_size;
    int64_t n_in;
    int64_t n_out;
    int64_t n_expert;
    int32_t type;
    size_t resident_limit;
};

typedef int (*ggml_moe_disk_read_fn)(void *, uint64_t, void *, size_t, uint64_t *);
typedef void (*ggml_moe_disk_free_fn)(void *);
struct ggml_moe_disk_range { uint64_t offset; void * dst; size_t bytes; };
typedef int (*ggml_moe_disk_batch_fn)(void *, const struct ggml_moe_disk_range *, size_t, uint64_t *);

GGML_API int ggml_moe_disk_set_batch(const void *, ggml_moe_disk_batch_fn);
GGML_API int ggml_moe_disk_read_batch(const void *, const struct ggml_moe_disk_range *, size_t, uint64_t *);
// the batch reader registered for a tensor and its reader object (null when none, or batched reads are off), so a caller
// that knows the reader type can read several tensors of one source in one batch
GGML_API ggml_moe_disk_batch_fn ggml_moe_disk_batch_of(const void *, void **);
GGML_API int ggml_moe_disk_register(const struct ggml_moe_cache_tensor_desc *, void *, ggml_moe_disk_read_fn, ggml_moe_disk_free_fn);
GGML_API void ggml_moe_disk_unregister_range(const void *, size_t);
GGML_API int ggml_moe_disk_contains(const void *);
GGML_API int ggml_moe_disk_read(const void *, size_t, void *, size_t, uint64_t *);
GGML_API size_t ggml_moe_disk_descriptors(struct ggml_moe_cache_tensor_desc *, size_t);

#ifdef __cplusplus
}
#endif
