#include "ggml-vulkan-common.h"
#ifdef __linux__
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

static void * portable_aligned_malloc(size_t align, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, align);
#else
    void * ptr = nullptr;
    if (posix_memalign(&ptr, align, size) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

static void portable_aligned_free(void * ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

ggml_backend_buffer_type_i ggml_backend_vk_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_vk_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_vk_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_vk_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_vk_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_vk_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

static std::vector<uint32_t> ggml_vk_find_memory_properties(const vk::PhysicalDeviceMemoryProperties* mem_props, vk::MemoryRequirements* mem_req, vk::MemoryPropertyFlags flags) {
    std::vector<uint32_t> indices;

    for (uint32_t i = 0; i < mem_props->memoryTypeCount; ++i) {
        vk::MemoryType memory_type = mem_props->memoryTypes[i];
        if ((mem_req->memoryTypeBits & ((uint64_t)1 << i)) &&
            (flags & memory_type.propertyFlags) == flags &&
            mem_props->memoryHeaps[memory_type.heapIndex].size >= mem_req->size) {
            indices.push_back(i);
        }
    }
    return indices;
}

static vk_buffer ggml_vk_create_buffer(vk_device& device, size_t size, const std::vector<vk::MemoryPropertyFlags> & req_flags_list,
                                       void *import_ptr = nullptr) {
    VK_LOG_DEBUG("ggml_vk_create_buffer(" << device->name << ", " << size << ", " << to_string(req_flags_list.begin()[0]) << ", " << to_string(req_flags_list.begin()[req_flags_list.size()-1]) << ")");
    if (size > device->max_buffer_size) {
        throw vk::OutOfDeviceMemoryError("Requested buffer size exceeds device buffer size limit");
    }

    vk_buffer buf = std::make_shared<vk_buffer_struct>();

    if (size == 0) {
        buf->size = 0;
        return buf;
    }

    vk::BufferUsageFlags usage_flags = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eIndirectBuffer;
    vk::MemoryAllocateFlags mem_flags {};
    if (device->buffer_device_address) {
        usage_flags |= vk::BufferUsageFlagBits::eShaderDeviceAddress;
        mem_flags |= vk::MemoryAllocateFlagBits::eDeviceAddress;
    }

    vk::BufferCreateInfo buffer_create_info{
        vk::BufferCreateFlags(),
        size,
        usage_flags,
        vk::SharingMode::eExclusive,
        0,
        nullptr,
    };

    vk::ExternalMemoryBufferCreateInfo external_memory_bci;
    if (import_ptr) {
        external_memory_bci.handleTypes = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
        buffer_create_info.setPNext(&external_memory_bci);
    }

    buf->buffer = device->device.createBuffer(buffer_create_info);

    vk::MemoryRequirements mem_req = device->device.getBufferMemoryRequirements(buf->buffer);

    vk::PhysicalDeviceMemoryProperties mem_props = device->physical_device.getMemoryProperties();

    const vk::MemoryPriorityAllocateInfoEXT mem_priority_info { 1.0f };

    vk::MemoryAllocateFlagsInfo mem_flags_info { mem_flags };

    if (device->memory_priority) {
        mem_flags_info.setPNext(&mem_priority_info);
    }

    if (import_ptr) {
        vk::MemoryHostPointerPropertiesEXT host_pointer_props;
        try {
            host_pointer_props = device->device.getMemoryHostPointerPropertiesEXT(vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT, import_ptr);
        } catch (vk::SystemError& e) {
            GGML_LOG_WARN("ggml_vulkan: Failed getMemoryHostPointerPropertiesEXT (%s)\n", e.what());
            device->device.destroyBuffer(buf->buffer);
            return {};
        }
        vk::PhysicalDeviceMemoryProperties mem_props = device->physical_device.getMemoryProperties();

        uint32_t memory_type_idx;
        vk::MemoryPropertyFlags property_flags = *req_flags_list.begin();
        for (memory_type_idx = 0; memory_type_idx < 32; ++memory_type_idx) {
            if (!(host_pointer_props.memoryTypeBits & (1u << memory_type_idx))) {
                continue;
            }
            if (!(mem_req.memoryTypeBits & (1u << memory_type_idx))) {
                continue;
            }

            vk::MemoryType memory_type = mem_props.memoryTypes[memory_type_idx];
            // check for visible+coherent+cached. Other flags (e.g. devicelocal) are allowed
            if ((memory_type.propertyFlags & property_flags) == property_flags) {
                property_flags = memory_type.propertyFlags;
                break;
            }
        }
        if (memory_type_idx == 32) {
            GGML_LOG_WARN("ggml_vulkan: Memory type for host allocation not found\n");
            device->device.destroyBuffer(buf->buffer);
            return {};
        }

        buf->memory_property_flags = mem_props.memoryTypes[memory_type_idx].propertyFlags;
        try {
            vk::ImportMemoryHostPointerInfoEXT import_info;
            import_info.handleType = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
            import_info.pHostPointer = import_ptr;
            import_info.setPNext(&mem_flags_info);
            buf->device_memory = device->device.allocateMemory({ size, memory_type_idx, &import_info });
        } catch (const vk::SystemError& e) {
        }
    } else {
        for (auto it = req_flags_list.begin(); it != req_flags_list.end(); it++) {
            const auto & req_flags = *it;

            const std::vector<uint32_t> memory_type_indices = ggml_vk_find_memory_properties(&mem_props, &mem_req, req_flags);

            if (memory_type_indices.empty()) {
                continue;
            }

            bool done = false;

            for (auto mtype_it = memory_type_indices.begin(); mtype_it != memory_type_indices.end(); mtype_it++) {
                try {
                    buf->device_memory = device->device.allocateMemory({ mem_req.size, *mtype_it, &mem_flags_info });
                    buf->memory_property_flags = mem_props.memoryTypes[*mtype_it].propertyFlags;
                    done = true;
                    break;
                } catch (const vk::SystemError& e) {
                    // loop and retry
                    // during last attempt throw the exception
                    if (it + 1 == req_flags_list.end() && mtype_it + 1 == memory_type_indices.end()) {
                        device->device.destroyBuffer(buf->buffer);
                        throw e;
                    }
                }
            }

            if (done) {
                break;
            }
        }
    }

    if (!buf->device_memory) {
        device->device.destroyBuffer(buf->buffer);
        throw vk::OutOfDeviceMemoryError("No suitable memory type found");
    }

    buf->ptr = nullptr;

    if (import_ptr) {
        buf->ptr = import_ptr;
    } else {
        if (buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible) {
            buf->ptr = device->device.mapMemory(buf->device_memory, 0, VK_WHOLE_SIZE);
        }
    }

    device->device.bindBufferMemory(buf->buffer, buf->device_memory, 0);

    buf->device = device;
    buf->size = size;

    if (device->buffer_device_address) {
        const vk::BufferDeviceAddressInfo addressInfo(buf->buffer);
        buf->bda_addr = device->device.getBufferAddress(addressInfo);
    }

    device->memory_logger->log_allocation(buf, size);

    return buf;
}

vk_buffer ggml_vk_create_buffer_check(vk_device& device, size_t size, vk::MemoryPropertyFlags req_flags, vk::MemoryPropertyFlags fallback_flags) {
    try {
        return ggml_vk_create_buffer(device, size, {req_flags, fallback_flags});
    } catch (const vk::SystemError& e) {
        std::cerr << "ggml_vulkan: Memory allocation of size " << size << " failed." << std::endl;
        std::cerr << "ggml_vulkan: " << e.what() << std::endl;
        throw e;
    }
}

// lane-304 D234 (HQ122 22:0x + 22:1x, PL-LI-287 fix A): the device placement chain is a pure function of
// what the device reports at runtime (its memory types and their flags) plus whether it is integrated.
// No vendor id and no device id anywhere in placement: the old 0x150e gate left the 780M (0x15bf, RADV)
// on the legacy chain although its memory table has the same shape as the 890M's. Order = the fastest
// GPU-readable type first, then the next GPU-readable type (the GPU computes from every tier; CPU
// compute is never the overflow). "Fastest" is read from the flags (plain DEVICE_LOCAL = carve or VRAM
// first): ASSUMED-fastest until the per-type GB/s probe (test-backend-ops memtype) says otherwise.
struct vk_placement_inputs {
    bool uma               = false;
    bool prefer_host       = false;   // GGML_VK_PREFER_HOST_MEMORY
    bool no_hv_vidmem      = false;   // GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM
    bool rebar             = true;    // official b12679: DL|HV|HC first on a discrete card only with ReBAR
    bool sysmem_fallback   = true;    // GGML_VK_ALLOW_SYSMEM_FALLBACK=0 turns the host overflow off (default ON)
    int  uma_mode          = 1;       // GGML_VK_UMA_PLACEMENT: 1 legacy (default, HQ138 +3.3-4.3% faster on X1), 0 table/auto, 2 device-local
};

// HQ145 (2026-11-30): default on Windows UMA with plain DL carve = plain DL first with capped DL|HV|HC overflow
// ({DL, DL|HV|HC, HV|HC}, mode 3): gives +2.1% on Q27 (4.689 vs 4.594), +2.7% on GLM (6.37 vs 6.28),
// and +8.4% on Nemotron-4B while keeping -fa off overflow on fast capped DL|HV|HC (<=50% shared heap).
// HQ146 SER7 Linux RADV P1 fix (2026-12-03): on Linux RADV, DL|HV|HC maps directly onto the full
// DEVICE_LOCAL TTM heap (e.g. 31.28 GiB heap[1]) without Windows WDDM's shared-segment ceiling; using
// legacy ({DL|HV|HC, DL, HV|HC}, mode 1) by default recovers +200 t/s pp2k (685 -> 888+) and Jarvis latency.
static int ggml_vk_uma_placement_mode() {
    static const int mode = [] {
        const char * s = getenv("GGML_VK_UMA_PLACEMENT");
#ifdef __linux__
        const int def_mode = 1;
#else
        const int def_mode = 3;
#endif
        if (s == nullptr)                                return def_mode;
        if (strcmp(s, "dl-first") == 0)                  return 3;
        if (strcmp(s, "legacy") == 0)                    return 1;
        if (strcmp(s, "table") == 0 || strcmp(s, "auto") == 0) return 0;
        if (strcmp(s, "device-local") == 0)              return 2;
        fprintf(stderr, "ggml_vulkan: GGML_VK_UMA_PLACEMENT='%s' is not dl-first|legacy|table|auto|device-local; using default\n", s);
        return def_mode;
    }();
    return mode;
}

static vk_placement_inputs ggml_vk_placement_inputs_of(const vk_device & device) {
    vk_placement_inputs in;
    in.uma             = device->uma;
    in.prefer_host     = device->prefer_host_memory;
    in.no_hv_vidmem    = device->disable_host_visible_vidmem;
    in.rebar           = device->rebar;
    in.sysmem_fallback = device->allow_sysmem_fallback;
    in.uma_mode        = ggml_vk_uma_placement_mode();
    return in;
}

static std::vector<vk::MemoryPropertyFlags> ggml_vk_placement_chain(const vk::PhysicalDeviceMemoryProperties & mp,
                                                                     const vk_placement_inputs & in) {
    const auto DL = vk::MemoryPropertyFlagBits::eDeviceLocal;
    const auto HV = vk::MemoryPropertyFlagBits::eHostVisible;
    const auto HC = vk::MemoryPropertyFlagBits::eHostCoherent;

    if (in.prefer_host) {
        return { HV | HC, DL };
    }
    bool plain_dl = false;   // a DEVICE_LOCAL type the host cannot map: the carve on a UMA box, VRAM on a card
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const vk::MemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        plain_dl = plain_dl || ((f & DL) && !(f & HV));
    }
    if (in.uma) {
        if (in.uma_mode == 3 && plain_dl) {
            return { DL, DL | HV | HC, HV | HC };
        }
        const bool carve = in.uma_mode == 2 || (in.uma_mode == 0 && plain_dl);
        // x1-first-contact: on the carve shape DL|HV|HC is left out ON PURPOSE. The ledger charges it to the
        // DEVICE_LOCAL heap while the WDDM driver bills the shared segment, so as a fallback it re-opened the
        // first-submit death with bytes the host-split bound never sees. Overflow goes to HV|HC.
        return carve ? std::vector<vk::MemoryPropertyFlags>{ DL, HV | HC }
                     : std::vector<vk::MemoryPropertyFlags>{ DL | HV | HC, DL, HV | HC };
    }
    // Discrete: VRAM first; past it the GPU reads host-visible system RAM over the bus (sysmem fallback is
    // the default now: the overflow tier is GPU compute from RAM, never a failed load or CPU layers).
    if (in.no_hv_vidmem || !in.rebar) {
        return in.sysmem_fallback ? std::vector<vk::MemoryPropertyFlags>{ DL, HV | HC }
                                  : std::vector<vk::MemoryPropertyFlags>{ DL };
    }
    return in.sysmem_fallback ? std::vector<vk::MemoryPropertyFlags>{ DL | HV | HC, DL, HV | HC }
                              : std::vector<vk::MemoryPropertyFlags>{ DL | HV | HC, DL };
}

static std::string ggml_vk_flags_str(vk::MemoryPropertyFlags f) {
    std::string s;
    if (f & vk::MemoryPropertyFlagBits::eDeviceLocal)  s += s.empty() ? "DL" : "|DL";
    if (f & vk::MemoryPropertyFlagBits::eHostVisible)  s += s.empty() ? "HV" : "|HV";
    if (f & vk::MemoryPropertyFlagBits::eHostCoherent) s += s.empty() ? "HC" : "|HC";
    return s;
}

// One stderr line per device at init: the chain is visible on every device, never silent.
std::string ggml_vk_placement_describe(const vk_device & device) {
    const vk_placement_inputs in = ggml_vk_placement_inputs_of(device);
    std::string s = "{";
    for (const auto & f : ggml_vk_placement_chain(device->physical_device.getMemoryProperties(), in)) {
        s += (s.size() > 1 ? ", " : "") + ggml_vk_flags_str(f);
    }
    return s + "}";
}

// Synthetic memory tables (test-backend-ops placement): the three shapes HQ122 22:1x named, plus the two
// boxes' real tables (CHECKED vulkaninfo 2026-10-27: X1 890M heap1 72.00 GiB DL / heap0 11.82 GiB host,
// SER7 780M heap1 16.97 GiB DL / heap0 8.49 GiB host). Returns the number of failed cases.
extern "C" { GGML_BACKEND_API int ggml_vk_placement_selftest(void); }   // GGML_BACKEND_API already carries 'extern'
int ggml_vk_placement_selftest(void) {
    const auto DL = vk::MemoryPropertyFlagBits::eDeviceLocal;
    const auto HV = vk::MemoryPropertyFlagBits::eHostVisible;
    const auto HC = vk::MemoryPropertyFlagBits::eHostCoherent;
    const auto CA = vk::MemoryPropertyFlagBits::eHostCached;
    auto table = [](std::initializer_list<std::pair<uint32_t, vk::MemoryPropertyFlags>> types, std::initializer_list<uint64_t> heaps) {
        vk::PhysicalDeviceMemoryProperties mp{};
        for (const auto & t : types) { mp.memoryTypes[mp.memoryTypeCount++] = vk::MemoryType(t.second, t.first); }
        for (uint64_t h : heaps)     { mp.memoryHeaps[mp.memoryHeapCount++] = vk::MemoryHeap(h); }
        return mp;
    };
    const uint64_t G = 1ull << 30;
    // AMD UMA, RADV 780M shape (SER7): type 0 DL on heap1, DL|HV|HC on heap1, HV|HC(+cached) on heap0
    const auto ser7 = table({ {1, DL}, {0, HV | HC}, {0, HV | HC}, {1, DL | HV | HC}, {0, HV | HC | CA} }, { 9111494656ull, 18222989312ull });
    // AMD UMA, Windows 890M shape (X1): the same shape on a 72 GiB carve
    const auto x1   = table({ {1, DL}, {0, HV | HC}, {1, DL | HV | HC}, {0, HV | HC | CA} }, { 12688162816ull, 72 * G });
    // Intel UMA shape: one heap, every type host-visible, no plain DEVICE_LOCAL type
    const auto intel = table({ {0, DL | HV | HC}, {0, DL | HV | HC | CA} }, { 30 * G });
    // Discrete card with a small DEVICE_LOCAL heap and a big host heap (8 GiB VRAM, ReBAR type present)
    const auto card = table({ {1, DL}, {0, HV | HC}, {0, HV | HC | CA}, {1, DL | HV | HC} }, { 64 * G, 8 * G });

    using C = std::vector<vk::MemoryPropertyFlags>;
    struct tc { const char * name; const vk::PhysicalDeviceMemoryProperties * mp; vk_placement_inputs in; C want; };
    vk_placement_inputs uma;   uma.uma = true; uma.uma_mode = 0; // GGML_VK_UMA_PLACEMENT=table (memory-table carve rule)
    vk_placement_inputs legacy = uma; legacy.uma_mode = 1;       // GGML_VK_UMA_PLACEMENT=legacy (default on X1)
    vk_placement_inputs dgpu;  // discrete defaults: sysmem fallback ON
    vk_placement_inputs dgpu_off = dgpu; dgpu_off.sysmem_fallback = false;
    vk_placement_inputs dgpu_nobar = dgpu; dgpu_nobar.rebar = false;
    const tc cases[] = {
        { "ser7 780M UMA table (was legacy under the 0x150e gate)", &ser7,  uma,      { DL, HV | HC } },
        { "x1 890M UMA table",                                      &x1,    uma,      { DL, HV | HC } },
        { "intel UMA table, no plain DL type",                      &intel, uma,      { DL | HV | HC, DL, HV | HC } },
        { "ser7 with GGML_VK_UMA_PLACEMENT=legacy (default)",       &ser7,  legacy,   { DL | HV | HC, DL, HV | HC } },
        { "x1 890M with GGML_VK_UMA_PLACEMENT=legacy (default)",    &x1,    legacy,   { DL | HV | HC, DL, HV | HC } },
        { "discrete 8 GiB card spills to host RAM",                 &card,  dgpu,     { DL | HV | HC, DL, HV | HC } },
        { "discrete, GGML_VK_ALLOW_SYSMEM_FALLBACK=0",              &card,  dgpu_off, { DL | HV | HC, DL } },
        { "discrete without ReBAR: VRAM, then host RAM",            &card,  dgpu_nobar, { DL, HV | HC } },
    };
    // RED half of this selfcheck: GGML_VK_PLACEMENT_PLANT=1 reverses the first case's want, so exactly 1 must FAIL
    const bool plant = getenv("GGML_VK_PLACEMENT_PLANT") != nullptr;
    int fails = 0;
    for (const tc & c : cases) {
        const C got = ggml_vk_placement_chain(*c.mp, c.in);
        C want = c.want;
        if (plant && &c == &cases[0]) { std::reverse(want.begin(), want.end()); }
        std::string gs, ws;
        for (auto f : got)  { gs += ggml_vk_flags_str(f) + " "; }
        for (auto f : want) { ws += ggml_vk_flags_str(f) + " "; }
        const bool ok = got == want;
        fails += ok ? 0 : 1;
        printf("placement %s: %s got { %s} want { %s}\n", ok ? "OK  " : "FAIL", c.name, gs.c_str(), ws.c_str());
    }
    return fails;
}

#ifdef __linux__
#include <algorithm>
#include <atomic>
#include <fstream>
#include <mutex>
// lane-304 D246 (PL-LI-287): on a host with more than one memory node, the kernel's GPU page pool takes the node of the
// CPU that asks (GPU numa_node -1), whatever the process policy says. On the SER7 (32 + 16 GB) the CPUs sit on the
// single-channel node: GPU read 37 GB/s there vs 72.8 GB/s from the dual-channel node (c79-hnode). So bulk host-visible
// weight memory is mapped by us, bound to a node, and imported (VK_EXT_external_memory_host). Ranking = largest node
// first, read from the device's host (/sys), no probe; a node is skipped when its free memory is short. One line per node.
struct vk_numa_node { int id; uint64_t total_kb; };

static uint64_t ggml_vk_numa_meminfo_kb(int id, const char * key) {
    char path[96]; snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", id);
    FILE * f = fopen(path, "r");
    if (f == nullptr) { return 0; }
    char line[256]; uint64_t v = 0;
    while (fgets(line, sizeof(line), f)) {
        const char * p = strstr(line, key);
        if (p != nullptr && p[strlen(key)] == ':') { v = strtoull(p + strlen(key) + 1, nullptr, 10); break; }
    }
    fclose(f);
    return v;
}

static const std::vector<vk_numa_node> & ggml_vk_numa_nodes() {
    static const std::vector<vk_numa_node> nodes = [] {
        std::vector<vk_numa_node> out;
        for (int id = 0; id < 64; ++id) {
            const uint64_t t = ggml_vk_numa_meminfo_kb(id, "MemTotal");
            if (t > 0) { out.push_back({ id, t }); }
        }
        std::stable_sort(out.begin(), out.end(), [](const vk_numa_node & a, const vk_numa_node & b) { return a.total_kb > b.total_kb; });
        // lane-branch test seam only (planted RED / A-B): GGML_L304_NUMA_FIRST=<id> moves that node to the front.
        if (const char * s = getenv("GGML_L304_NUMA_FIRST")) {
            const int want = atoi(s);
            std::stable_partition(out.begin(), out.end(), [want](const vk_numa_node & n) { return n.id == want; });
        }
        return out;
    }();
    return nodes;
}

static uint64_t ggml_vk_anon_huge_kb() {
    uint64_t ah = 0;
    if (FILE * f = fopen("/proc/self/smaps_rollup", "r")) {
        char line[256];
        while (fgets(line, sizeof(line), f)) { if (strncmp(line, "AnonHugePages:", 14) == 0) { ah = strtoull(line + 14, nullptr, 10); } }
        fclose(f);
    }
    return ah;
}

// lane-304 D300: host-import ranges waiting for their weights; collapsed to huge pages once, at the first graph compute.
// ponytail: a range freed before that is still collapsed (MADV_COLLAPSE keeps contents; a reused address is only hinted).
static std::mutex ggml_vk_collapse_mtx;
static std::vector<std::pair<void *, size_t>> ggml_vk_collapse_queue;

void ggml_vk_numa_collapse_pending() {
    std::vector<std::pair<void *, size_t>> q;
    {
        std::lock_guard<std::mutex> lk(ggml_vk_collapse_mtx);
        if (ggml_vk_collapse_queue.empty()) { return; }
        q.swap(ggml_vk_collapse_queue);
    }
    const int64_t t0 = ggml_time_us();
    size_t bytes = 0; int fails = 0;
    for (const auto & r : q) { bytes += r.second; fails += madvise(r.first, r.second, 25 /* MADV_COLLAPSE */) != 0; }
    if (getenv("GGML_VK_ALLOC_TRACE") != nullptr) {
        fprintf(stderr, "ggml_vulkan: host import collapse %zu ranges %zu MiB, %d not fully huge, %lld ms, process AnonHugePages %llu MiB\n",
                q.size(), bytes >> 20, fails, (long long) ((ggml_time_us() - t0) / 1000), (unsigned long long) (ggml_vk_anon_huge_kb() >> 10));
    }
}

static bool ggml_vk_numa_host_applies(const vk_device & device) {
    if (!device->uma || !device->external_memory_host || ggml_vk_numa_nodes().size() <= 1) {
        return false;
    }
    // HQ146 SER7 Linux RADV P0 fix (2026-12-03):
    // Multi-GiB userptr imports collapse to 4 KB pages (5.6x decode cliff on asymmetric Flex-Mode DDR5)
    // when RLIMIT_MEMLOCK cannot lock weights (e.g. CachyOS/Arch default 8 MiB ulimit -l) and buddyinfo
    // fragments THP. Require >= 2 GiB memlock (or explicit GGML_L304_ALLOW_UNLOCKED_USERPTR=1) before
    // enabling NUMA userptr bulk placement; otherwise fall cleanly to RADV's native {DL|HV|HC} TTM heap.
    if (getenv("GGML_L304_ALLOW_UNLOCKED_USERPTR") == nullptr) {
        struct rlimit rl = {};
        if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0 ||
            (rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < (2ull << 30))) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true) && getenv("GGML_VK_ALLOC_TRACE") != nullptr) {
                fprintf(stderr, "ggml_vulkan: skipping NUMA userptr bulk placement (RLIMIT_MEMLOCK=%llu MiB < 2048 MiB; set GGML_L304_ALLOW_UNLOCKED_USERPTR=1 to force)\n",
                        (unsigned long long) (rl.rlim_cur >> 20));
            }
            return false;
        }
    }
    return true;
}

static vk_buffer ggml_vk_numa_host_buffer(vk_device & device, size_t size, int only_node = -1, bool quiet = false) {
    const size_t align = std::max<size_t>(device->min_imported_host_pointer_alignment, (size_t) sysconf(_SC_PAGESIZE));
    const size_t mapped = (size + align - 1) / align * align;
    for (const vk_numa_node & n : ggml_vk_numa_nodes()) {
        if (only_node >= 0 && n.id != only_node) {
            continue;
        }
        const uint64_t free_b = ggml_vk_numa_meminfo_kb(n.id, "MemFree") * 1024ull;
        if (free_b < (uint64_t) mapped + (1ull << 30)) {
            continue;   // binding past a node's free memory would OOM-kill instead of falling to the next node
        }
        // lane-304 D291/D300: the GPU imports these pages as a userptr object; 780M decode tracks the range's huge-page
        // coverage (0.3 GB -> 0.82 t/s, 15.9 GB -> 1.57). The range is 2 MB aligned and MADV_HUGEPAGE. Until the weights
        // are written it is all zeros, and a kernel that splits 'underused' THPs (max_ptes_none < 511, CachyOS 409)
        // splits it under memory pressure (SER7: 251764 of 252783 splits were thp_underused). So the range is queued and
        // collapsed again at the first graph compute, when the weights are in (ggml_vk_numa_collapse_pending). Locked
        // when the memlock limit allows. Every call is a hint: on failure the 4 KB layout stays. No numerics change.
        const size_t huge = 2ull << 20;
        uint8_t * raw = (uint8_t *) mmap(nullptr, mapped + huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == (uint8_t *) MAP_FAILED) { return {}; }
        uint8_t * p = (uint8_t *) (((uintptr_t) raw + huge - 1) & ~(uintptr_t) (huge - 1));
        if (p > raw) { munmap(raw, p - raw); }
        if (raw + mapped + huge > p + mapped) { munmap(p + mapped, raw + mapped + huge - (p + mapped)); }
        unsigned long mask = 1ul << n.id;
        if (syscall(SYS_mbind, p, (unsigned long) mapped, 2 /* MPOL_BIND */, &mask, sizeof(mask) * 8, 0) != 0) {
            munmap(p, mapped);
            continue;
        }
        madvise(p, mapped, 14 /* MADV_HUGEPAGE */);
        const int lck = mlock(p, mapped);
        if (getenv("GGML_VK_ALLOC_TRACE") != nullptr) {
            fprintf(stderr, "ggml_vulkan: host import %zu MiB node %d: mlock %d, process AnonHugePages %llu MiB\n",
                    mapped >> 20, n.id, lck, (unsigned long long) (ggml_vk_anon_huge_kb() >> 10));
        }
        vk_buffer buf = ggml_vk_buffer_from_host_ptr(device, p, mapped);
        if (!buf) {
            munmap(p, mapped);
            return {};   // the import itself is refused: the device chain takes over
        }
        buf->owned_map = p;
        buf->owned_map_size = mapped;
        {
            std::lock_guard<std::mutex> lk(ggml_vk_collapse_mtx);
            ggml_vk_collapse_queue.emplace_back(p, mapped);
        }
        static std::atomic<uint64_t> logged{0};
        if (!quiet && !(logged.fetch_or(1ull << n.id) & (1ull << n.id))) {
            int page_node = -1;
            syscall(SYS_get_mempolicy, &page_node, nullptr, 0, p, 3 /* MPOL_F_NODE | MPOL_F_ADDR */);
            std::string order;
            for (const auto & m : ggml_vk_numa_nodes()) { order += (order.empty() ? "" : ", ") + std::to_string(m.id) + ":" + std::to_string(m.total_kb >> 20) + " GiB"; }
            fprintf(stderr, "ggml_vulkan: NUMA host placement: nodes {%s}, weights imported from node %d (first page on node %d)\n",
                    order.c_str(), n.id, page_node);
        }
        return buf;
    }
    return {};
}

// Tier ids for the measured order: >= 0 = host memory imported from that NUMA node.
enum { VK_TIER_CARVE = -1, VK_TIER_KPOOL = -2 };

static vk_buffer ggml_vk_tier_buffer(vk_device & device, size_t size, int tier, bool quiet) {
    const auto DL = vk::MemoryPropertyFlagBits::eDeviceLocal;
    const auto HV = vk::MemoryPropertyFlagBits::eHostVisible;
    const auto HC = vk::MemoryPropertyFlagBits::eHostCoherent;
    if (tier >= 0) {
        return ggml_vk_numa_host_buffer(device, size, tier, quiet);
    }
    try {
        return ggml_vk_create_buffer(device, size, { tier == VK_TIER_CARVE ? vk::MemoryPropertyFlags(DL) : (HV | HC) });
    } catch (const vk::SystemError &) {
        return {};
    }
}

// HQ122 10:5x ruling (PL-LI-288): every weight buffer goes in the fastest GPU-readable memory, measured at runtime. Probe =
// read 64 MiB of each candidate tier with the GPU (one compute-queue copy of 1 MiB regions into one 1 MiB buffer, so the
// reads dominate), best of 3; the result is cached for the process. Only on hosts where the import candidates exist
// (UMA + external_memory_host + more than one memory node); every other device keeps the table chain.
static double ggml_vk_tier_read_gbs(vk_device & device, vk_buffer & src, vk_buffer & dst, size_t span) {
    std::vector<vk::BufferCopy> regions;
    for (size_t off = 0; off + dst->size <= span; off += dst->size) { regions.push_back(vk::BufferCopy{ off, 0, dst->size }); }
    double best = 0.0;
    for (int rep = 0; rep < 4; ++rep) {
        std::lock_guard<std::recursive_mutex> guard(device->mutex);
        const int64_t t0 = ggml_time_us();
        vk_context subctx = ggml_vk_create_temporary_context(device->compute_queue->cmd_pool);
        ggml_vk_ctx_begin(device, subctx);
        subctx->s->buffer->buf.copyBuffer(src->buffer, dst->buffer, regions);
        ggml_vk_ctx_end(subctx);
        ggml_vk_submit(subctx, device->fence);
        VK_CHECK(device->device.waitForFences({ device->fence }, true, UINT64_MAX), "tier probe waitForFences", device);
        device->device.resetFences({ device->fence });
        ggml_vk_queue_command_pools_cleanup(device);
        const int64_t t1 = ggml_time_us();
        if (rep > 0) { best = std::max(best, (double) (regions.size() * dst->size) / ((double) (t1 - t0) * 1e-6) / 1e9); }
    }
    return best;
}

// HQ122 10:5x: the measured order is cached per device + driver. File = the device's pipeline-cache path + ".tiers"
// (device UUID + driverVersion); one line "tiers v1 span=<MiB> nodes=<id:kB,...> order=<t,...>". A different span or
// node table re-probes; no pipeline-cache path (disabled) = probe once per process, as before.
static std::string ggml_vk_tier_key(size_t span) {
    std::string k = "tiers v1 span=" + std::to_string(span >> 20) + " nodes=";
    for (const auto & n : ggml_vk_numa_nodes()) { k += std::to_string(n.id) + ":" + std::to_string(n.total_kb) + ","; }
    return k;
}

static bool ggml_vk_tier_cache_load(const std::string & file, const std::string & key, std::vector<int> & order) {
    std::ifstream in(file);
    std::string line;
    if (file.empty() || !in || !std::getline(in, line) || line.rfind(key + " order=", 0) != 0) { return false; }
    std::stringstream ss(line.substr(key.size() + 7));
    for (std::string t; std::getline(ss, t, ',');) { if (!t.empty()) { order.push_back(atoi(t.c_str())); } }
    return !order.empty();
}

static void ggml_vk_tier_cache_save(const std::string & file, const std::string & key, const std::vector<int> & order) {
    if (file.empty() || order.empty()) { return; }
    std::string line = key + " order=";
    for (int t : order) { line += std::to_string(t) + ","; }
    const std::string tmp = file + ".tmp" + std::to_string(getpid());
    { std::ofstream out(tmp, std::ios::trunc); if (!out) { return; } out << line << "\n"; }
    std::rename(tmp.c_str(), file.c_str());   // atomic on POSIX; a lost race leaves the other process's identical order
}

static const std::vector<int> & ggml_vk_tier_order(vk_device & device) {
    static std::mutex mu;
    static std::map<size_t, std::vector<int>> orders;   // per device (idx)
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = orders.find(device->idx); it != orders.end()) { return it->second; }
    std::vector<int> & order = orders[device->idx];
    const int64_t t0 = ggml_time_us();
    // D249/D251: 1 GiB read the same as 64 MiB (node 1 ~20, rest ~16 GB/s vs 72.8/~37.5 from a mul_mat read) at 1.4 s per
    // load: copy time = read + a ~28 GB/s write of the 1 MiB target, so the order holds but the contrast shrinks (method,
    // not size). Default stays 64 MiB; lane seam GGML_L304_TIER_PROBE_MIB compares sizes in one binary (never cached).
    const char * pm = getenv("GGML_L304_TIER_PROBE_MIB");
    const size_t span = (size_t) (pm ? std::max(1, atoi(pm)) : 64) << 20;
    // shortcut: official b12679 has no pipeline-cache path, so the order is probed once per process; key the file on lane 310 P1's cache path when it lands on base-v7.
    const std::string cfile;
    const std::string key = ggml_vk_tier_key(span);
    if (ggml_vk_tier_cache_load(cfile, key, order)) {
        if (const char * s = getenv("GGML_L304_TIER_FIRST")) {
            const int want = strcmp(s, "carve") == 0 ? VK_TIER_CARVE : strcmp(s, "kpool") == 0 ? VK_TIER_KPOOL : atoi(s);
            std::stable_partition(order.begin(), order.end(), [want](int t) { return t == want; });
        }
        fprintf(stderr, "ggml_vulkan: weight placement measured (cached %s): order {", cfile.c_str());
        for (size_t i = 0; i < order.size(); ++i) {
            const int t = order[i];
            fprintf(stderr, "%s%s", i ? ", " : "", t == VK_TIER_CARVE ? "device-local" : t == VK_TIER_KPOOL ? "kernel host pool" : ("node " + std::to_string(t)).c_str());
        }
        fprintf(stderr, "}, %.1f ms\n", (ggml_time_us() - t0) / 1000.0);
        return order;
    }
    std::vector<int> cands;
    const auto mp = device->physical_device.getMemoryProperties();
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const auto f = mp.memoryTypes[i].propertyFlags;
        if ((f & vk::MemoryPropertyFlagBits::eDeviceLocal) && !(f & vk::MemoryPropertyFlagBits::eHostVisible)) { cands.push_back(VK_TIER_CARVE); break; }
    }
    for (const auto & n : ggml_vk_numa_nodes()) { cands.push_back(n.id); }
    cands.push_back(VK_TIER_KPOOL);
    std::vector<std::pair<double, int>> rated;
    vk_buffer dst;
    try { dst = ggml_vk_create_buffer(device, 1ull << 20, { vk::MemoryPropertyFlagBits::eDeviceLocal, vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent }); } catch (const vk::SystemError &) {}
    std::string line;
    for (int t : cands) {
        vk_buffer src = dst ? ggml_vk_tier_buffer(device, span, t, true) : vk_buffer{};
        const double gbs = src ? ggml_vk_tier_read_gbs(device, src, dst, span) : 0.0;
        rated.push_back({ gbs, t });
        line += (line.empty() ? "" : ", ") + std::string(t == VK_TIER_CARVE ? "device-local" : t == VK_TIER_KPOOL ? "kernel host pool" : "node " + std::to_string(t) + " import")
              + " " + (src ? std::to_string((int) (gbs * 10 + 0.5) / 10) + "." + std::to_string((int) (gbs * 10 + 0.5) % 10) + " GB/s" : "n/a");
    }
    std::stable_sort(rated.begin(), rated.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    for (const auto & r : rated) { if (r.first > 0.0) { order.push_back(r.second); } }
    ggml_vk_tier_cache_save(cfile, key, order);   // the measured order, before any test seam
    // lane-branch test seam only (planted RED): GGML_L304_TIER_FIRST=carve|kpool|<node> moves that tier to the front.
    if (const char * s = getenv("GGML_L304_TIER_FIRST")) {
        const int want = strcmp(s, "carve") == 0 ? VK_TIER_CARVE : strcmp(s, "kpool") == 0 ? VK_TIER_KPOOL : atoi(s);
        std::stable_partition(order.begin(), order.end(), [want](int t) { return t == want; });
    }
    fprintf(stderr, "ggml_vulkan: weight placement measured (GPU read, %zu MiB): %s -> order {", span >> 20, line.c_str());
    for (size_t i = 0; i < order.size(); ++i) {
        const int t = order[i];
        fprintf(stderr, "%s%s", i ? ", " : "", t == VK_TIER_CARVE ? "device-local" : t == VK_TIER_KPOOL ? "kernel host pool" : ("node " + std::to_string(t)).c_str());
    }
    fprintf(stderr, "}, probe %.1f ms\n", (ggml_time_us() - t0) / 1000.0);
    return order;
}

// lane-304 D259 (zbig, 780M Linux, carve 4 GB): node imports and the kernel host pool all count against the kernel's one
// GPU page limit (GTT), so the measured order filled GTT to its limit before the device-local carve took any overflow. A
// host tier is skipped when the free budget of the host-visible, non-device-local heap would fall under the reserve; the
// buffer then goes to the next tier. Free = VK_EXT_memory_budget heapBudget - heapUsage (driver view, every vendor).
// Reserve = max(1 GiB, heap / 16); lane seam GGML_L304_GTT_RESERVE_MIB overrides it (planted test: a huge reserve sends
// every weight buffer to the carve first).
static bool ggml_vk_host_tier_fits(vk_device & device, size_t size) {
    if (device->idx >= vk_instance.device_supports_membudget.size() || !vk_instance.device_supports_membudget[device->idx]) {
        return true;
    }
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT bp;
    vk::PhysicalDeviceMemoryProperties2 mp2 = {};
    mp2.pNext = &bp;
    device->physical_device.getMemoryProperties2(&mp2);
    // D259b (zbud SB1, RADV 780M): the driver splits ONE kernel page pool into a host heap (budget 9.1 GB) and a device-local
    // heap (18.2 GB). The host heap alone stopped imports at 15.8 of 23.04 GB used and pushed the rest onto node 0; the sum
    // of free over all heaps (1.69 + 5.58 GB) equalled the kernel's free (23.04 - 15.77). This path runs on UMA hosts only.
    const auto & mp = mp2.memoryProperties;
    uint64_t freeb = 0, total = 0;
    for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
        freeb += bp.heapBudget[h] > bp.heapUsage[h] ? bp.heapBudget[h] - bp.heapUsage[h] : 0;
        total += mp.memoryHeaps[h].size;
    }
    const char * rs = getenv("GGML_L304_GTT_RESERVE_MIB");
    const uint64_t reserve = rs ? (uint64_t) std::max(0, atoi(rs)) << 20 : std::max<uint64_t>(1ull << 30, total / 16);
    if (freeb >= size + reserve) {
        return true;
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        fprintf(stderr, "ggml_vulkan: host tiers full: free %.2f GB over %u heaps < %.2f GB buffer + %.2f GB reserve; next tier takes it\n",
                freeb / 1e9, mp.memoryHeapCount, size / 1e9, reserve / 1e9);
    }
    return false;
}

// lane-304 D246: a bulk (weight) buffer on a host with more than one memory node goes to the tier the GPU reads fastest;
// an empty result = no tier took it, the table chain takes over.
static vk_buffer ggml_vk_create_buffer_bulk(vk_device & device, size_t size) {
    if (!ggml_vk_numa_host_applies(device)) {
        return {};
    }
    for (int t : ggml_vk_tier_order(device)) {
        if (t != VK_TIER_CARVE && !ggml_vk_host_tier_fits(device, size)) {
            continue;
        }
        vk_buffer b = ggml_vk_tier_buffer(device, size, t, false);
        if (b) {
            return b;
        }
    }
    return {};
}
#endif

// HQ145 WDDM shared-segment cap (pure memory-table rule, zero device-ID gating):
// On UMA devices with BOTH a plain DEVICE_LOCAL carve (e.g. 72 GiB) and a smaller host-visible
// non-DL shared heap (e.g. 11.82 GiB WDDM shared segment), allocating > ~50% of the shared heap
// as DL|HV|HC triggers vk::Queue::submit ErrorUnknown on large models (e.g. 51 GiB Flash-Next),
// while small models (<= 50% of shared heap, e.g. 4B Nemotron/Qwen3.5) keep the +3-4% legacy path.
static std::mutex s_uma_dl_hv_mutex;
static std::unordered_map<const vk_device_struct *, size_t> s_uma_dl_hv_bytes;

static size_t ggml_vk_uma_shared_cap(const vk::PhysicalDeviceMemoryProperties & mp) {
#ifndef _WIN32
    // Linux RADV/TTM maps DL|HV|HC directly onto the full DEVICE_LOCAL heap (no Windows WDDM shared-segment ceiling).
    GGML_UNUSED(mp);
    return 0;
#else
    const auto DL = vk::MemoryPropertyFlagBits::eDeviceLocal;
    const auto HV = vk::MemoryPropertyFlagBits::eHostVisible;
    const auto HC = vk::MemoryPropertyFlagBits::eHostCoherent;
    bool plain_dl = false;
    size_t host_heap_max = 0;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const auto f = mp.memoryTypes[i].propertyFlags;
        if ((f & DL) && !(f & HV)) {
            plain_dl = true;
        }
        if (!(f & DL) && (f & HV) && (f & HC)) {
            const uint32_t hi = mp.memoryTypes[i].heapIndex;
            if (hi < mp.memoryHeapCount) {
                host_heap_max = std::max<size_t>(host_heap_max, (size_t) mp.memoryHeaps[hi].size);
            }
        }
    }
    return (plain_dl && host_heap_max > 0) ? (host_heap_max / 2) : 0;
#endif
}

vk_buffer ggml_vk_create_buffer_device(vk_device& device, size_t size, bool bulk) {
    vk_buffer buf;
    try {
#ifdef __linux__
        if (bulk) {
            buf = ggml_vk_create_buffer_bulk(device, size);
            if (buf) {
                return buf;
            }
        }
#else
        GGML_UNUSED(bulk);
#endif
        // lane-304 D234: one chain, read from the device memory table (ggml_vk_placement_chain); no device id.
        const auto mp = device->physical_device.getMemoryProperties();
        vk_placement_inputs in = ggml_vk_placement_inputs_of(device);
        static const bool placement_explicit = getenv("GGML_VK_UMA_PLACEMENT") != nullptr;
        if (device->uma && !placement_explicit && (in.uma_mode == 1 || in.uma_mode == 3)) {
            const size_t cap = ggml_vk_uma_shared_cap(mp);
            if (cap > 0) {
                std::lock_guard<std::mutex> lock(s_uma_dl_hv_mutex);
                const size_t cur = s_uma_dl_hv_bytes[device.get()];
                if (cur + size > cap) {
                    in.uma_mode = 0; // cap DL|HV|HC at 50% of shared heap -> spill cleanly into {DL, HV|HC}
                }
            }
        }
        buf = ggml_vk_create_buffer(device, size, ggml_vk_placement_chain(mp, in));
        if (buf && device->uma) {
            const auto DL_HV = vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible;
            if ((buf->memory_property_flags & DL_HV) == DL_HV) {
                std::lock_guard<std::mutex> lock(s_uma_dl_hv_mutex);
                s_uma_dl_hv_bytes[device.get()] += buf->size;
            }
        }
    } catch (const vk::SystemError& e) {
        std::cerr << "ggml_vulkan: Device memory allocation of size " << size << " failed." << std::endl;
        std::cerr << "ggml_vulkan: " << e.what() << std::endl;
        throw e;
    }

    return buf;
}

void ggml_vk_destroy_buffer(vk_buffer& buf) {
    if (buf == nullptr) {
        return;
    }

    if (buf->device != nullptr) {
        if (buf->device->uma) {
            const auto DL_HV = vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible;
            if ((buf->memory_property_flags & DL_HV) == DL_HV) {
                std::lock_guard<std::mutex> lock(s_uma_dl_hv_mutex);
                auto it = s_uma_dl_hv_bytes.find(buf->device.get());
                if (it != s_uma_dl_hv_bytes.end()) {
                    it->second = it->second >= buf->size ? (it->second - buf->size) : 0;
                }
            }
        }
        buf->device->memory_logger->log_deallocation(buf);
    }

    buf.reset();
}

// caller must hold host_allocations_mutex
static size_t ggml_vk_host_allocation_find(const void * ptr) {
    for (size_t i = 0; i < vk_instance.host_allocations.size(); i++) {
        const uint8_t * base = (const uint8_t *) vk_instance.host_allocations[i].base;
        if (ptr >= base && ptr < base + vk_instance.host_allocations[i].size) {
            return i;
        }
    }
    return SIZE_MAX;
}

void * ggml_vk_host_malloc(size_t size) {
    VK_LOG_MEMORY("ggml_vk_host_malloc(" << size << ")");

    ggml_vk_instance_init();

    if (vk_instance.multi_device) {
        const size_t align      = std::max<size_t>(vk_instance.host_import_alignment, TENSOR_ALIGNMENT);
        const size_t alloc_size = (size + align - 1) / align * align;

        void * ptr = portable_aligned_malloc(align, alloc_size);
        if (ptr == nullptr) {
            return nullptr;
        }
        vk_host_allocation entry;
        entry.base = ptr;
        entry.size = alloc_size;

        std::unique_lock<std::shared_mutex> guard(vk_instance.host_allocations_mutex);
        vk_instance.host_allocations.push_back(std::move(entry));
        return ptr;
    }

    vk_device dev0 = ggml_vk_get_device(0);
    vk_buffer buf;
    try {
        buf = ggml_vk_create_buffer(dev0, size,
            {vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
             vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent});
    } catch (vk::SystemError&) {
        return nullptr;
    }

    if (!(buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible)) {
        fprintf(stderr, "WARNING: failed to allocate %.2f MB of pinned memory\n", size / 1024.0 / 1024.0);
        ggml_vk_destroy_buffer(buf);
        return nullptr;
    }

    vk_host_allocation entry;
    entry.base             = buf->ptr;
    entry.size             = size;
    entry.views[dev0->idx] = buf;

    std::unique_lock<std::shared_mutex> guard(vk_instance.host_allocations_mutex);
    vk_instance.host_allocations.push_back(std::move(entry));
    return buf->ptr;
}

void ggml_vk_host_free(void * ptr) {
    if (ptr == nullptr) {
        return;
    }
    VK_LOG_MEMORY("ggml_vk_host_free(" << ptr << ")");

    vk_host_allocation entry;
    {
        std::unique_lock<std::shared_mutex> guard(vk_instance.host_allocations_mutex);
        const size_t index = ggml_vk_host_allocation_find(ptr);
        if (index == SIZE_MAX) {
            fprintf(stderr, "WARNING: failed to free pinned memory: memory not in map\n");
            return;
        }
        entry = std::move(vk_instance.host_allocations[index]);
        vk_instance.host_allocations.erase(vk_instance.host_allocations.begin() + index);
    }

    for (auto & view : entry.views) {
        ggml_vk_destroy_buffer(view);
    }
    if (vk_instance.multi_device) {
        portable_aligned_free(entry.base);
    }
}

void ggml_vk_host_get(const vk_device& device, const void * ptr, vk_buffer& buf, size_t& buf_offset) {
    buf = nullptr;
    buf_offset = 0;

    std::unique_lock<std::shared_mutex> guard(vk_instance.host_allocations_mutex);

    const size_t index = ggml_vk_host_allocation_find(ptr);
    if (index == SIZE_MAX) {
        return;
    }
    vk_host_allocation & entry = vk_instance.host_allocations[index];

    if (entry.views[device->idx] == nullptr) {
        const uint32_t bit = 1u << device->idx;
        if (!vk_instance.multi_device || !vk_instance.device_host_buffer_import[device->idx] || (vk_instance.host_import_failed & bit)) {
            return;
        }
        GGML_ASSERT(device->external_memory_host);
        // const only propagates from the const context; the pointee is mutable
        entry.views[device->idx] = ggml_vk_buffer_from_host_ptr(const_cast<vk_device&>(device), entry.base, entry.size);
        if (entry.views[device->idx] == nullptr) {
            vk_instance.host_import_failed |= bit;
            GGML_LOG_WARN("ggml_vulkan: %s: host memory import failed, using staging\n", device->name.c_str());
            return;
        }
    }

    buf = entry.views[device->idx];
    buf_offset = (const uint8_t *) ptr - (const uint8_t *) entry.base;
}

void ggml_vk_ensure_sync_staging_buffer(vk_device& device, size_t size) {
    if (device->sync_staging == nullptr || device->sync_staging->size < size) {
        VK_LOG_MEMORY("ggml_vk_ensure_sync_staging_buffer(" << size << ")");
        ggml_vk_destroy_buffer(device->sync_staging);
        device->sync_staging = ggml_vk_create_buffer_check(device, size,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    }
}

void ggml_vk_ensure_sync_staging_buffer(ggml_backend_vk_context * ctx, size_t size) {
    if (ctx->sync_staging == nullptr || ctx->sync_staging->size < size) {
        VK_LOG_MEMORY("ggml_vk_ensure_sync_staging_buffer(" << size << ")");
        ggml_vk_destroy_buffer(ctx->sync_staging);
        ctx->sync_staging = ggml_vk_create_buffer_check(ctx->device, size,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    }
}

static vk_context ggml_vk_begin_sync_ctx(vk_device & device, vk_command_pool & pool) {
    vk_context subctx = ggml_vk_create_temporary_context(pool);
    ggml_vk_ctx_begin(device, subctx);
    return subctx;
}

static void ggml_vk_submit_sync(vk_device & device, vk_context & subctx) {
    ggml_vk_ctx_end(subctx);

    for (auto & cpy : subctx->in_memcpys) {
        memcpy(cpy.dst, cpy.src, cpy.n);
    }

    for (auto & mset : subctx->memsets) {
        memset(mset.dst, mset.val, mset.n);
    }

    ggml_vk_submit(subctx, device->fence);
    VK_CHECK(device->device.waitForFences({ device->fence }, true, UINT64_MAX), "vk_submit_sync waitForFences", device);
    device->device.resetFences({ device->fence });
    ggml_vk_queue_command_pools_cleanup(device);

    for (auto & cpy : subctx->out_memcpys) {
        memcpy(cpy.dst, cpy.src, cpy.n);
    }
}

static void ggml_vk_buffer_write_nc_async(ggml_backend_vk_context * ctx, vk_context& subctx, vk_buffer& dst, size_t offset, const ggml_tensor * tensor, bool sync_staging = false) {
    VK_LOG_DEBUG("ggml_vk_buffer_write_nc_async(" << tensor << ")");
    GGML_ASSERT(!ggml_is_contiguous(tensor));
    // Buffer is already mapped
    if(dst->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible) {
        std::cerr << "ggml_vulkan: buffer_write_nc_async dst buffer is host_visible. Use synchronous write." << std::endl;
        GGML_ABORT("fatal error");
    }
    // Check if src is pinned memory
    vk_buffer buf = nullptr;
    size_t buf_offset = 0;
    ggml_vk_host_get(ctx->device, tensor->data, buf, buf_offset);

    const uint64_t ne0 = tensor->ne[0];
    const uint64_t ne1 = tensor->ne[1];
    const uint64_t ne2 = tensor->ne[2];
    const uint64_t ne3 = tensor->ne[3];
    const uint64_t nb0 = tensor->nb[0];
    const uint64_t nb1 = tensor->nb[1];
    const uint64_t nb2 = tensor->nb[2];
    const uint64_t nb3 = tensor->nb[3];
    const ggml_type type = tensor->type;
    const uint64_t ts = ggml_type_size(type);
    const uint64_t bs = ggml_blck_size(type);

    const uint64_t dstnb0 = ts;
    const uint64_t dstnb1 = dstnb0*(ne0/bs);
    const uint64_t dstnb2 = dstnb1*ne1;
    const uint64_t dstnb3 = dstnb2*ne2;

    const uint64_t ne = ggml_nelements(tensor);

    if (buf != nullptr) {
        // Memory is pinned, use as staging buffer
        std::vector<vk::BufferCopy> slices;

        for (uint64_t i3 = 0; i3 < ne3; i3++) {
            for (uint64_t i2 = 0; i2 < ne2; i2++) {
                // Find longest contiguous slice
                if (ne1*nb1 == dstnb2) {
                    slices.push_back({ buf_offset + i3*nb3 + i2*nb2, offset + i3*dstnb3 + i2*dstnb2, dstnb2 });
                } else {
                    for (uint64_t i1 = 0; i1 < ne1; i1++) {
                        if (ne0*nb0/bs == dstnb1) {
                            slices.push_back({ buf_offset + i3*nb3 + i2*nb2 + i1*nb1, offset + i3*dstnb3 + i2*dstnb2 + i1*dstnb1, dstnb1 });
                        } else {
                            const uint64_t s_off = buf_offset + i3*nb3 + i2*nb2 + i1*nb1;
                            const uint64_t d_off = offset + i3*dstnb3 + i2*dstnb2 + i1*dstnb1;
                            for (uint64_t i0 = 0; i0 < ne0; i0++) {
                                slices.push_back({ s_off + i0*nb0, d_off + i0*dstnb0, dstnb0 });
                            }
                        }
                    }
                }
            }
        }

        ggml_vk_sync_buffers(ctx, subctx);
        subctx->s->buffer->buf.copyBuffer(buf->buffer, dst->buffer, slices);
        return;
    }

    if (!sync_staging) {
        GGML_ABORT("Asynchronous write to non-pinned memory not supported");
    }

    // Staging buffer required
    vk_buffer& staging = ctx->device->sync_staging;
    const uint64_t copy_size = ts*ne/bs;
    ggml_vk_ensure_sync_staging_buffer(ctx->device, copy_size);
    VkBufferCopy buf_copy{ 0, offset, copy_size };

    ggml_vk_sync_buffers(ctx, subctx);
    vkCmdCopyBuffer(subctx->s->buffer->buf, (VkBuffer)staging->buffer, (VkBuffer)dst->buffer, 1, &buf_copy);

    for (uint64_t i3 = 0; i3 < ne3; i3++) {
        for (uint64_t i2 = 0; i2 < ne2; i2++) {
            // Find longest contiguous slice
            if (ne1*nb1 == dstnb2) {
                deferred_memcpy((uint8_t *)staging->ptr + i3*dstnb3 + i2*dstnb2, (const uint8_t *) tensor->data + buf_offset + i3*nb3 + i2*nb2, dstnb2, &subctx->in_memcpys);
            } else {
                for (uint64_t i1 = 0; i1 < ne1; i1++) {
                    if (ne0*nb0/bs == dstnb1) {
                        deferred_memcpy((uint8_t *)staging->ptr + i3*dstnb3 + i2*dstnb2 + i1*dstnb1, (const uint8_t *) tensor->data + buf_offset + i3*nb3 + i2*nb2 + i1*nb1, dstnb1, &subctx->in_memcpys);
                    } else {
                        const uint64_t s_off = buf_offset + i3*nb3 + i2*nb2 + i1*nb1;
                        const uint64_t d_off = i3*dstnb3 + i2*dstnb2 + i1*dstnb1;
                        for (uint64_t i0 = 0; i0 < ne0; i0++) {
                            deferred_memcpy((uint8_t *)staging->ptr + d_off + i0*dstnb0, (const uint8_t *) tensor->data + s_off + i0*nb0, dstnb0, &subctx->in_memcpys);
                        }
                    }
                }
            }
        }
    }
}

bool ggml_vk_buffer_write_2d_async(vk_context subctx, vk_buffer& dst, size_t offset, const void * src, size_t spitch, size_t dpitch, size_t width, size_t height, bool sync_staging) {
    VK_LOG_DEBUG("ggml_vk_buffer_write_2d_async(" << width << ", " << height << ")");
    // Check if src is pinned memory
    vk_buffer buf = nullptr;
    size_t buf_offset = 0;
    ggml_vk_host_get(dst->device, src, buf, buf_offset);

    if (buf != nullptr) {
        // Memory is pinned, use as staging buffer
        std::vector<vk::BufferCopy> slices(1);
        if (width == spitch && width == dpitch) {
            // Only do single write if stride is equal
            slices[0].srcOffset = buf_offset;
            slices[0].dstOffset = offset;
            slices[0].size = width * height;
        } else {
            slices.resize(height);
            for (size_t i = 0; i < height; i++) {
                slices[i].srcOffset = buf_offset + i * spitch;
                slices[i].dstOffset = offset + i * dpitch;
                slices[i].size = width;
            }
        }

        ggml_vk_sync_buffers(nullptr, subctx);
        subctx->s->buffer->buf.copyBuffer(buf->buffer, dst->buffer, slices);
        return true;
    }
    VK_LOG_DEBUG("STAGING");

    if (!sync_staging) {
        // copy was not handled caller needs to fall back
        return false;
    }

    // Staging buffer required
    const size_t staging_size = width * height;
    ggml_vk_ensure_sync_staging_buffer(dst->device, staging_size);

    vk_buffer& staging_buffer = dst->device->sync_staging;

    std::vector<vk::BufferCopy> slices(1);
    if (width == dpitch) {
        slices[0].srcOffset = 0;
        slices[0].dstOffset = offset;
        slices[0].size = staging_size;
    } else {
        slices.resize(height);
        for (size_t i = 0; i < height; i++) {
            slices[i].srcOffset = i * width;
            slices[i].dstOffset = offset + i * dpitch;
            slices[i].size = width;
        }
    }

    ggml_vk_sync_buffers(nullptr, subctx);
    subctx->s->buffer->buf.copyBuffer(staging_buffer->buffer, dst->buffer, slices);

    if (width == spitch) {
        deferred_memcpy((uint8_t *)staging_buffer->ptr, src, staging_size, &subctx->in_memcpys);
    } else {
        for (size_t i = 0; i < height; i++) {
            deferred_memcpy((uint8_t *)staging_buffer->ptr + i * width, (const uint8_t *) src + i * spitch, width, &subctx->in_memcpys);
        }
    }
    return true;
}

bool ggml_vk_buffer_write_async(vk_context subctx, vk_buffer& dst, size_t offset, const void * src, size_t size, bool sync_staging) {
    VK_LOG_DEBUG("ggml_vk_buffer_write_async(" << size << ")");
    return ggml_vk_buffer_write_2d_async(subctx, dst, offset, src, size, size, size, 1, sync_staging);
}

void ggml_vk_buffer_write_2d(vk_buffer& dst, size_t offset, const void * src, size_t spitch, size_t dpitch, size_t width, size_t height) {
    VK_LOG_DEBUG("ggml_vk_buffer_write_2d(" << width << ", " << height << ")");
    // Buffer is already mapped
    if(dst->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible) {
        GGML_ASSERT(dst->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCoherent);

        if (width == spitch && width == dpitch) {
            memcpy((uint8_t *)dst->ptr + offset, src, width * height);
        } else {
            for (size_t i = 0; i < height; i++) {
                memcpy((uint8_t *)dst->ptr + offset + i * dpitch, (const uint8_t *) src + i * spitch, width);
            }
        }
    } else {
        std::lock_guard<std::recursive_mutex> guard(dst->device->mutex);

        vk_context subctx = ggml_vk_begin_sync_ctx(dst->device, dst->device->transfer_queue->cmd_pool);
        bool ret = ggml_vk_buffer_write_2d_async(subctx, dst, offset, src, spitch, dpitch, width, height, true);
        GGML_ASSERT(ret);
        ggml_vk_submit_sync(dst->device, subctx);
    }
}

void ggml_vk_buffer_write(vk_buffer& dst, size_t offset, const void * src, size_t size) {
    VK_LOG_DEBUG("ggml_vk_buffer_write(" << size << ")");
    ggml_vk_buffer_write_2d(dst, offset, src, size, size, size, 1);
}

bool ggml_vk_buffer_read_2d_async(vk_context subctx, vk_buffer& src, size_t offset, void * dst, size_t spitch, size_t dpitch, size_t width, size_t height, bool sync_staging) {
    VK_LOG_DEBUG("ggml_vk_buffer_read_2d_async(offset=" << offset << ", width=" << width << ", height=" << height << ")");
    GGML_ASSERT(width > 0);
    GGML_ASSERT(height > 0);
    GGML_ASSERT(src != nullptr);

    // TODO: staging_offset is not used

    // Check if dst is pinned memory
    vk_buffer buf = nullptr;
    size_t buf_offset = 0;
    ggml_vk_host_get(src->device, dst, buf, buf_offset);

    std::vector<vk::BufferCopy> slices(1);
    if (width == spitch && width == dpitch) {
        // Only do single write if stride is equal
        slices[0].srcOffset = offset;
        slices[0].dstOffset = buf_offset;
        slices[0].size = width * height;
    } else {
        slices.resize(height);
        for (size_t i = 0; i < height; i++) {
            slices[i].srcOffset = offset + i * spitch;
            slices[i].dstOffset = buf_offset + i * dpitch;
            slices[i].size = width;
        }
    }

    if (buf != nullptr) {
        // Memory is pinned, use as staging buffer
        ggml_vk_sync_buffers(nullptr, subctx);
        subctx->s->buffer->buf.copyBuffer(src->buffer, buf->buffer, slices);

        return true;
    }
    VK_LOG_DEBUG("STAGING");

    if (!sync_staging) {
        // copy was not handled caller needs to fall back
        return false;
    }

    // Fall back to staging buffer
    const size_t staging_size = width * height;
    ggml_vk_ensure_sync_staging_buffer(src->device, staging_size);

    vk_buffer& staging_buffer = src->device->sync_staging;

    std::vector<vk::BufferCopy> staging_slices(1);
    if (width == spitch) {
        staging_slices[0].srcOffset = offset;
        staging_slices[0].dstOffset = 0;
        staging_slices[0].size = staging_size;
    } else {
        staging_slices.resize(height);
        for (size_t i = 0; i < height; i++) {
            staging_slices[i].srcOffset = offset + i * spitch;
            staging_slices[i].dstOffset = i * width;
            staging_slices[i].size = width;
        }
    }

    ggml_vk_sync_buffers(nullptr, subctx);
    subctx->s->buffer->buf.copyBuffer(src->buffer, staging_buffer->buffer, staging_slices);

    if (width == dpitch) {
        deferred_memcpy(dst, staging_buffer->ptr, staging_size, &subctx->out_memcpys);
    } else {
        for (size_t i = 0; i < height; i++) {
            deferred_memcpy((uint8_t *) dst + i * dpitch, (const uint8_t *) staging_buffer->ptr + i * width, width, &subctx->out_memcpys);
        }
    }
    return true;
}

static bool ggml_vk_buffer_read_async(vk_context subctx, vk_buffer& src, size_t offset, void * dst, size_t size, bool sync_staging = false) {
    return ggml_vk_buffer_read_2d_async(subctx, src, offset, dst, size, size, size, 1, sync_staging);
}

static bool ggml_vk_buffer_host_read_direct(const vk_buffer & buf) {
    // If the device is not an UMA device the memory is host-accessible through rebar. While writing
    // through PCIe is sufficient fast reading back data from PCIe is slower than going through
    // the HW device to host copy path.
    // UMA: uncached host-visible memory is write-combined, CPU reads are slow (except Nvidia, based on benchmarks)
    const bool slow_host_read = buf->device->vendor_id != VK_VENDOR_ID_NVIDIA &&
                                !(buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCached);
    return (buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible) && buf->device->uma && !slow_host_read;
}

void ggml_vk_buffer_read_2d(vk_buffer& src, size_t offset, void * dst, size_t spitch, size_t dpitch, size_t width, size_t height) {
    VK_LOG_DEBUG("ggml_vk_buffer_read_2d(" << src->buffer << ", " << offset << ", " << width << ", " << height << ")");

    if (ggml_vk_buffer_host_read_direct(src)) {
        GGML_ASSERT(src->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCoherent);

        std::lock_guard<std::recursive_mutex> guard(src->device->mutex);
        vk_context subctx = ggml_vk_begin_sync_ctx(src->device, src->device->compute_queue->cmd_pool);
        subctx->s->buffer->buf.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eHost,
            {},
            { { vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eHostRead } },
            {}, {});
        ggml_vk_submit_sync(src->device, subctx);

        if (width == spitch && width == dpitch) {
            memcpy(dst, (const uint8_t *) src->ptr + offset, width * height);
        } else {
            for (size_t i = 0; i < height; i++) {
                memcpy((uint8_t *) dst + i * dpitch, (const uint8_t *) src->ptr + offset + i * spitch, width);
            }
        }
    } else {
        std::lock_guard<std::recursive_mutex> guard(src->device->mutex);

        vk_context subctx = ggml_vk_begin_sync_ctx(src->device, src->device->transfer_queue->cmd_pool);
        bool ret = ggml_vk_buffer_read_2d_async(subctx, src, offset, dst, spitch, dpitch, width, height, true);
        GGML_ASSERT(ret);
        ggml_vk_submit_sync(src->device, subctx);
    }
}

void ggml_vk_buffer_read(vk_buffer& src, size_t offset, void * dst, size_t size) {
    VK_LOG_DEBUG("ggml_vk_buffer_read(" << src->buffer << ", " << offset << ", " << size << ")");
    ggml_vk_buffer_read_2d(src, offset, dst, size, size, size, 1);
}

void ggml_vk_buffer_copy_async(vk_context& ctx, vk_buffer& dst, size_t dst_offset, vk_buffer& src, size_t src_offset, size_t size) {
    VK_LOG_DEBUG("ggml_vk_buffer_copy_async(" << size << ")");
    // Make sure both buffers are on same device
    GGML_ASSERT(src->device == dst->device);

    VkBufferCopy bc{ src_offset, dst_offset, size };

    vkCmdCopyBuffer(ctx->s->buffer->buf, (VkBuffer)src->buffer, (VkBuffer)dst->buffer, 1, &bc);
}

void ggml_vk_buffer_copy(vk_buffer& dst, size_t dst_offset, vk_buffer& src, size_t src_offset, size_t size) {
    if (src->device == dst->device) {
        std::lock_guard<std::recursive_mutex> guard(src->device->mutex);
        VK_LOG_DEBUG("ggml_vk_buffer_copy(SINGLE_DEVICE, " << size << ")");
        // Copy within the device
        vk_context subctx = ggml_vk_begin_sync_ctx(src->device, src->device->transfer_queue->cmd_pool);
        ggml_vk_buffer_copy_async(subctx, dst, dst_offset, src, src_offset, size);
        ggml_vk_submit_sync(src->device, subctx);
    } else {
        VK_LOG_DEBUG("ggml_vk_buffer_copy(MULTI_DEVICE, " << size << ")");
        // Copy device to device
        ggml_vk_ensure_sync_staging_buffer(src->device, size);

        // Copy to src staging buffer
        ggml_vk_buffer_copy(src->device->sync_staging, 0, src, src_offset, size);
        // Copy to dst buffer
        ggml_vk_buffer_write(dst, dst_offset, src->device->sync_staging->ptr, size);
    }
}

void ggml_vk_buffer_memset_async(vk_context& ctx, vk_buffer& dst, size_t offset, uint32_t c, size_t size) {
    VK_LOG_DEBUG("ggml_vk_buffer_memset_async(" << offset << ", " << c << ", " << size << ")");

    if (dst->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible &&
        dst->device->uma) {
        deferred_memset((uint8_t*)dst->ptr + offset, c, size, &ctx->memsets);
        return;
    }

    // Fall back to GPU fillBuffer for non-UMA or non-host-visible buffers
    ctx->s->buffer->buf.fillBuffer(dst->buffer, offset, size, c);
}

void ggml_vk_buffer_memset(vk_buffer& dst, size_t offset, uint32_t c, size_t size) {
    VK_LOG_DEBUG("ggml_vk_buffer_memset(" << offset << ", " << c << ", " << size << ")");

    if (dst->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible &&
        dst->device->uma) {
        memset((uint8_t*)dst->ptr + offset, c, size);
        return;
    }

    // vkCmdFillBuffer requires a 4-byte aligned offset and size, so write the unaligned ends from the matching bytes of c
    const size_t end           = offset + size;
    const size_t begin_aligned = std::min(GGML_PAD(offset, 4), end);
    const size_t end_aligned   = std::max(end - end % 4, begin_aligned);

    const uint8_t * c_bytes = (const uint8_t *) &c;
    if (begin_aligned > offset) {
        ggml_vk_buffer_write(dst, offset, c_bytes + offset % 4, begin_aligned - offset);
    }
    if (end > end_aligned) {
        ggml_vk_buffer_write(dst, end_aligned, c_bytes, end - end_aligned);
    }
    if (end_aligned == begin_aligned) {
        return;
    }

    std::lock_guard<std::recursive_mutex> guard(dst->device->mutex);
    vk_context subctx = ggml_vk_begin_sync_ctx(dst->device, dst->device->transfer_queue->cmd_pool);
    subctx->s->buffer->buf.fillBuffer(dst->buffer, begin_aligned, end_aligned - begin_aligned, c);
    ggml_vk_submit_sync(dst->device, subctx);
}

void ggml_vk_buffer_memset_n(const vk_buffer_memset_region * regions, size_t n, uint8_t value) {
    VK_LOG_DEBUG("ggml_vk_buffer_memset_n(" << n << ", " << (uint32_t) value << ")");
    if (n == 0) {
        return;
    }

    const uint32_t c = (uint32_t) value * 0x01010101u;
    const uint8_t * c_bytes = (const uint8_t *) &c;

    struct gpu_fill {
        vk::Buffer buffer;
        size_t offset;
        size_t size;
    };
    struct dev_batch {
        vk_device device;
        std::vector<gpu_fill> fills;
    };
    std::vector<dev_batch> batches;
    batches.reserve(2);

    for (size_t i = 0; i < n; ++i) {
        const vk_buffer_memset_region & r = regions[i];
        if (r.size == 0 || !r.dst) {
            continue;
        }

        if ((r.dst->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible) && r.dst->device->uma) {
            memset((uint8_t *) r.dst->ptr + r.offset, value, r.size);
            continue;
        }

        const size_t end           = r.offset + r.size;
        const size_t begin_aligned = std::min(GGML_PAD(r.offset, 4), end);
        const size_t end_aligned   = std::max(end - end % 4, begin_aligned);

        if (begin_aligned > r.offset) {
            vk_buffer dst_copy = r.dst;
            ggml_vk_buffer_write(dst_copy, r.offset, c_bytes + r.offset % 4, begin_aligned - r.offset);
        }
        if (end > end_aligned) {
            vk_buffer dst_copy = r.dst;
            ggml_vk_buffer_write(dst_copy, end_aligned, c_bytes, end - end_aligned);
        }
        if (end_aligned == begin_aligned) {
            continue;
        }

        dev_batch * batch = nullptr;
        for (auto & b : batches) {
            if (b.device == r.dst->device) {
                batch = &b;
                break;
            }
        }
        if (!batch) {
            batches.push_back({ r.dst->device, {} });
            batch = &batches.back();
            batch->fills.reserve(n - i);
        }

        const size_t fill_sz = end_aligned - begin_aligned;
        if (!batch->fills.empty()) {
            gpu_fill & prev = batch->fills.back();
            if (prev.buffer == r.dst->buffer && prev.offset + prev.size == begin_aligned) {
                prev.size += fill_sz;
                continue;
            }
        }
        batch->fills.push_back({ r.dst->buffer, begin_aligned, fill_sz });
    }

    for (auto & b : batches) {
        if (b.fills.empty()) {
            continue;
        }
        std::lock_guard<std::recursive_mutex> guard(b.device->mutex);
        vk_context subctx = ggml_vk_begin_sync_ctx(b.device, b.device->transfer_queue->cmd_pool);
        for (const auto & f : b.fills) {
            subctx->s->buffer->buf.fillBuffer(f.buffer, f.offset, f.size, c);
        }
        ggml_vk_submit_sync(b.device, subctx);
    }
}

static size_t ggml_vk_staging_size_n(const vk_device & device, const std::vector<vk_buffer_region> & regions) {
    size_t total = 0;
    size_t max   = 0;
    for (const auto & r : regions) {
        vk_buffer pinned;
        size_t pinned_offset;
        ggml_vk_host_get(device, r.host, pinned, pinned_offset);
        if (pinned != nullptr) {
            continue;
        }
        total += r.size;
        max = std::max(max, r.size);
    }
    return std::max(max, std::min(total, (size_t) device->suballocation_block_size));
}

// returns number of regions recorded, stops when staging is full
size_t ggml_vk_buffer_write_n_async(vk_context& subctx, const vk_buffer_region * regions, size_t n, vk_buffer * staging, size_t * staging_offset) {
    VK_LOG_DEBUG("ggml_vk_buffer_write_n_async(" << n << ")");
    ggml_vk_sync_buffers(nullptr, subctx);

    size_t i = 0;
    for (; i < n; i++) {
        const vk_buffer_region & r = regions[i];

        vk_buffer pinned = nullptr;
        size_t pinned_offset = 0;
        ggml_vk_host_get(r.buf->device, r.host, pinned, pinned_offset);

        if (pinned != nullptr) {
            subctx->s->buffer->buf.copyBuffer(pinned->buffer, r.buf->buffer, { vk::BufferCopy{ pinned_offset, r.offset, r.size } });
            continue;
        }

        if (staging == nullptr || *staging_offset + r.size > (*staging)->size) {
            break;
        }

        subctx->s->buffer->buf.copyBuffer((*staging)->buffer, r.buf->buffer, { vk::BufferCopy{ *staging_offset, r.offset, r.size } });
        deferred_memcpy((uint8_t *) (*staging)->ptr + *staging_offset, r.host, r.size, &subctx->in_memcpys);
        *staging_offset += r.size;
    }
    return i;
}

// returns number of regions recorded, stops when staging is full
size_t ggml_vk_buffer_read_n_async(vk_context& subctx, const vk_buffer_region * regions, size_t n, vk_buffer * staging, size_t * staging_offset) {
    VK_LOG_DEBUG("ggml_vk_buffer_read_n_async(" << n << ")");
    ggml_vk_sync_buffers(nullptr, subctx);

    size_t i = 0;
    for (; i < n; i++) {
        const vk_buffer_region & r = regions[i];

        vk_buffer pinned = nullptr;
        size_t pinned_offset = 0;
        ggml_vk_host_get(r.buf->device, r.host, pinned, pinned_offset);

        if (pinned != nullptr) {
            subctx->s->buffer->buf.copyBuffer(r.buf->buffer, pinned->buffer, { vk::BufferCopy{ r.offset, pinned_offset, r.size } });
            continue;
        }

        if (staging == nullptr || *staging_offset + r.size > (*staging)->size) {
            break;
        }

        subctx->s->buffer->buf.copyBuffer(r.buf->buffer, (*staging)->buffer, { vk::BufferCopy{ r.offset, *staging_offset, r.size } });
        deferred_memcpy(r.host, (const uint8_t *) (*staging)->ptr + *staging_offset, r.size, &subctx->out_memcpys);
        *staging_offset += r.size;
    }
    return i;
}

void ggml_vk_buffer_copy_n_async(vk_context& subctx, const vk_buffer_copy_region * regions, size_t n) {
    VK_LOG_DEBUG("ggml_vk_buffer_copy_n_async(" << n << ")");
    ggml_vk_sync_buffers(nullptr, subctx);

    for (size_t i = 0; i < n; i++) {
        const vk_buffer_copy_region & r = regions[i];
        GGML_ASSERT(r.src->device == r.dst->device);
        subctx->s->buffer->buf.copyBuffer(r.src->buffer, r.dst->buffer, { vk::BufferCopy{ r.src_offset, r.dst_offset, r.size } });
    }
}

void ggml_vk_buffer_write_n(const vk_buffer_region * regions, size_t n) {
    VK_LOG_DEBUG("ggml_vk_buffer_write_n(" << n << ")");
    std::vector<vk_buffer_region> pending;

    for (size_t i = 0; i < n; i++) {
        const vk_buffer_region & r = regions[i];
        if (r.size == 0) {
            continue;
        }
        if (r.buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible) {
            GGML_ASSERT(r.buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCoherent);
            memcpy((uint8_t *) r.buf->ptr + r.offset, r.host, r.size);
            continue;
        }
        GGML_ASSERT(pending.empty() || r.buf->device == pending[0].buf->device);
        pending.push_back(r);
    }

    if (pending.empty()) {
        return;
    }

    vk_device device = pending[0].buf->device;
    std::lock_guard<std::recursive_mutex> guard(device->mutex);
    const size_t staging_size = ggml_vk_staging_size_n(device, pending);
    if (staging_size > 0) {
        ggml_vk_ensure_sync_staging_buffer(device, staging_size);
    }

    for (size_t i = 0; i < pending.size();) {
        vk_context subctx = ggml_vk_begin_sync_ctx(device, device->transfer_queue->cmd_pool);
        size_t staging_offset = 0;
        const size_t recorded = ggml_vk_buffer_write_n_async(subctx, pending.data() + i, pending.size() - i, &device->sync_staging, &staging_offset);
        GGML_ASSERT(recorded > 0);
        ggml_vk_submit_sync(device, subctx);
        i += recorded;
    }
}

void ggml_vk_buffer_read_n(const vk_buffer_region * regions, size_t n) {
    VK_LOG_DEBUG("ggml_vk_buffer_read_n(" << n << ")");
    std::vector<vk_buffer_region> direct;
    std::vector<vk_buffer_region> pending;

    for (size_t i = 0; i < n; i++) {
        const vk_buffer_region & r = regions[i];
        if (r.size == 0) {
            continue;
        }
        GGML_ASSERT((direct.empty() && pending.empty()) || r.buf->device == (direct.empty() ? pending[0] : direct[0]).buf->device);
        if (ggml_vk_buffer_host_read_direct(r.buf)) {
            GGML_ASSERT(r.buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCoherent);
            direct.push_back(r);
        } else {
            pending.push_back(r);
        }
    }

    if (direct.empty() && pending.empty()) {
        return;
    }

    vk_device device = (direct.empty() ? pending[0] : direct[0]).buf->device;
    std::lock_guard<std::recursive_mutex> guard(device->mutex);

    if (!direct.empty()) {
        vk_context subctx = ggml_vk_begin_sync_ctx(device, device->compute_queue->cmd_pool);
        subctx->s->buffer->buf.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eHost,
            {},
            { { vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eHostRead } },
            {}, {});
        ggml_vk_submit_sync(device, subctx);

        for (const auto & r : direct) {
            memcpy(r.host, (const uint8_t *) r.buf->ptr + r.offset, r.size);
        }
    }

    if (pending.empty()) {
        return;
    }

    const size_t staging_size = ggml_vk_staging_size_n(device, pending);
    if (staging_size > 0) {
        ggml_vk_ensure_sync_staging_buffer(device, staging_size);
    }

    for (size_t i = 0; i < pending.size();) {
        vk_context subctx = ggml_vk_begin_sync_ctx(device, device->transfer_queue->cmd_pool);
        size_t staging_offset = 0;
        const size_t recorded = ggml_vk_buffer_read_n_async(subctx, pending.data() + i, pending.size() - i, &device->sync_staging, &staging_offset);
        GGML_ASSERT(recorded > 0);
        ggml_vk_submit_sync(device, subctx);
        i += recorded;
    }
}

void ggml_vk_buffer_copy_n(const vk_buffer_copy_region * regions, size_t n) {
    VK_LOG_DEBUG("ggml_vk_buffer_copy_n(" << n << ")");
    std::vector<vk_buffer_copy_region> same_device;

    for (size_t i = 0; i < n; i++) {
        vk_buffer_copy_region r = regions[i];
        if (r.size == 0) {
            continue;
        }
        if (r.src->device != r.dst->device) {
            ggml_vk_buffer_copy(r.dst, r.dst_offset, r.src, r.src_offset, r.size);
            continue;
        }
        GGML_ASSERT(same_device.empty() || r.dst->device == same_device[0].dst->device);
        same_device.push_back(std::move(r));
    }

    if (same_device.empty()) {
        return;
    }

    vk_device device = same_device[0].dst->device;
    std::lock_guard<std::recursive_mutex> guard(device->mutex);
    vk_context subctx = ggml_vk_begin_sync_ctx(device, device->transfer_queue->cmd_pool);
    ggml_vk_buffer_copy_n_async(subctx, same_device.data(), same_device.size());
    ggml_vk_submit_sync(device, subctx);
}

ggml_backend_buffer_i ggml_backend_vk_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_vk_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_vk_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_vk_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_vk_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_vk_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_vk_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_vk_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_vk_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_vk_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_vk_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_vk_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_vk_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_vk_buffer_cpy_tensor_n,
};

vk_buffer ggml_vk_buffer_from_host_ptr(vk_device & device, void * ptr, size_t size) {
    if (!device->external_memory_host) {
        return {};
    }

    uintptr_t uptr = reinterpret_cast<uintptr_t>(ptr);
    if (uptr & (device->min_imported_host_pointer_alignment - 1)) {
        return {};
    }
    if (size & (device->min_imported_host_pointer_alignment - 1)) {
        return {};
    }

    const vk::MemoryPropertyFlags property_flags = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached;

    vk_buffer buf {};
    try {
        buf = ggml_vk_create_buffer(device, size, { property_flags }, ptr);
    } catch (vk::SystemError& e) {
        GGML_LOG_WARN("ggml_vulkan: Failed ggml_vk_create_buffer (%s)\n", e.what());
    }

    return buf;
}

