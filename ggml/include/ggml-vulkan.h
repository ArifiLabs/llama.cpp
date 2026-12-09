#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define GGML_VK_NAME "Vulkan"
#define GGML_VK_MAX_DEVICES 16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_vk_init(size_t dev_num);

GGML_BACKEND_API bool ggml_backend_is_vk(ggml_backend_t backend);
GGML_BACKEND_API int  ggml_backend_vk_get_device_count(void);
GGML_BACKEND_API void ggml_backend_vk_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_vk_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_vk_buffer_type(size_t dev_num);
// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_vk_host_buffer_type(void);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_vk_reg(void);

// Cold-reclaimable Vulkan weight buffers (Track 2: Hot Core / Cold MoE Experts idle reclaim).
// fill_cb writes the bytes for [buf_offset, buf_offset + len) of the buffer into dst.
typedef bool (*ggml_vk_cold_fill_fn)(void * dst, size_t buf_offset, size_t len, void * user_data);

GGML_BACKEND_API bool ggml_backend_vk_buffer_make_reclaimable(ggml_backend_buffer_t buffer);
GGML_BACKEND_API bool ggml_backend_vk_buffer_sleep(ggml_backend_buffer_t buffer, size_t * freed_bytes);
GGML_BACKEND_API bool ggml_backend_vk_buffer_wake(ggml_backend_buffer_t buffer, ggml_vk_cold_fill_fn fill_cb, void * user_data, size_t * reloaded_bytes);

#ifdef  __cplusplus
}
#endif
