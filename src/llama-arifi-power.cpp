#include "llama-arifi-power.h"

#include "llama-impl.h"

#include <cstdlib>
#include <cstring>
#include <vector>

// Process-lifetime pieces (EcoQoS, timer, keep-awake, core placement) end with the process, so a crash restores them.
// System-wide pieces (PCIe ASPM, NVMe idle) are read back only: writing them needs a crash-safe restore path first.

static bool keep_os_power(void) {
    const char * v = std::getenv("LLAMA_ARIFI_KEEP_OS_POWER");
    return v && std::atoi(v);
}

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

// SYSTEM_CPU_SET_INFORMATION (CpuSet member), declared here so old SDK headers still build
struct arifi_cpu_set {
    DWORD Size, Type, Id;
    WORD  Group;
    BYTE  LogicalProcessorIndex, CoreIndex, LastLevelCacheIndex, NumaNodeIndex, EfficiencyClass, AllFlags;
};

static FARPROC sym(const wchar_t * dll, const char * name) {
    HMODULE m = GetModuleHandleW(dll);
    if (!m) {
        m = LoadLibraryW(dll);
    }
    return m ? GetProcAddress(m, name) : nullptr;
}

static std::vector<ULONG> g_fast_ids;   // CPU set ids of the most performant efficiency class
static int  g_fast_class = -1;
static int  g_all_lps    = 0;
static bool g_hybrid     = false;

static void probe_cpu_sets(void) {
    typedef BOOL (WINAPI * get_t)(PVOID, ULONG, PULONG, HANDLE, ULONG);
    auto get_fn = (get_t) (void *) sym(L"kernel32.dll", "GetSystemCpuSetInformation");
    ULONG len = 0;
    if (!get_fn) {
        return;
    }
    get_fn(nullptr, 0, &len, GetCurrentProcess(), 0);
    std::vector<char> buf(len);
    if (!len || !get_fn(buf.data(), len, &len, GetCurrentProcess(), 0)) {
        return;
    }
    int lo = 255, hi = -1;
    for (ULONG off = 0; off + sizeof(arifi_cpu_set) <= len; ) {
        const auto * s = (const arifi_cpu_set *) (buf.data() + off);
        if (s->Size == 0) {
            break;
        }
        if (s->Type == 0) { // CpuSetInformation
            g_all_lps++;
            lo = s->EfficiencyClass < lo ? s->EfficiencyClass : lo;
            hi = s->EfficiencyClass > hi ? s->EfficiencyClass : hi;
        }
        off += s->Size;
    }
    g_hybrid = hi > lo;
    g_fast_class = hi;
    for (ULONG off = 0; off + sizeof(arifi_cpu_set) <= len; ) {
        const auto * s = (const arifi_cpu_set *) (buf.data() + off);
        if (s->Size == 0) {
            break;
        }
        if (s->Type == 0 && s->EfficiencyClass == hi) {
            g_fast_ids.push_back(s->Id);
        }
        off += s->Size;
    }
}

static void power_ecoqos(bool apply) {
    struct pts_t { ULONG Version, ControlMask, StateMask; };
    typedef BOOL (WINAPI * set_t)(HANDLE, int, LPVOID, DWORD);
    const int   process_power_throttling = 4;   // PROCESS_INFORMATION_CLASS::ProcessPowerThrottling
    const ULONG execution_speed          = 0x1; // PROCESS_POWER_THROTTLING_EXECUTION_SPEED
    const ULONG ignore_timer_resolution  = 0x4; // PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION
    auto set_fn = (set_t) (void *) sym(L"kernel32.dll", "SetProcessInformation");
    auto get_fn = (set_t) (void *) sym(L"kernel32.dll", "GetProcessInformation");
    if (set_fn && apply) {
        // state 0 on both bits = never slow this process down, and honour its timer request while hidden
        pts_t s = { 1, execution_speed | ignore_timer_resolution, 0 };
        set_fn(GetCurrentProcess(), process_power_throttling, &s, sizeof(s));
    }
    pts_t r = { 1, 0, 0 };
    const bool rb  = get_fn && get_fn(GetCurrentProcess(), process_power_throttling, &r, sizeof(r));
    const bool off = rb && (r.ControlMask & execution_speed) && !(r.StateMask & execution_speed);
    LLAMA_LOG_INFO("arifi power: ecoqos %s (control 0x%lx state 0x%lx)\n",
        !rb ? "readback failed" : off ? "OFF (full-speed cores)" : "OS default",
        (unsigned long) r.ControlMask, (unsigned long) r.StateMask);
}

static void power_timer(bool apply) {
    typedef LONG (NTAPI * set_t)(ULONG, BOOLEAN, PULONG);
    typedef LONG (NTAPI * qry_t)(PULONG, PULONG, PULONG);
    auto set_fn = (set_t) (void *) sym(L"ntdll.dll", "NtSetTimerResolution");
    auto qry_fn = (qry_t) (void *) sym(L"ntdll.dll", "NtQueryTimerResolution");
    ULONG cur = 0, coarse = 0, fine = 0;
    if (set_fn && apply) {
        set_fn(10000, TRUE, &cur); // 1 ms in 100 ns units; released by the kernel when the process ends
    }
    const bool rb = qry_fn && qry_fn(&coarse, &fine, &cur) >= 0;
    if (!rb) {
        LLAMA_LOG_INFO("arifi power: timer readback failed\n");
        return;
    }
    LLAMA_LOG_INFO("arifi power: timer %s (current %.3f ms, finest %.3f ms)\n",
        cur <= 10000 ? "1 ms or finer" : "OS default", cur / 1e4, fine / 1e4);
}

static void power_awake(bool apply) {
    // ES_CONTINUOUS | ES_SYSTEM_REQUIRED on the init thread: no system sleep while the engine lives
    const EXECUTION_STATE want = ES_CONTINUOUS | ES_SYSTEM_REQUIRED;
    if (apply) {
        SetThreadExecutionState(want);
    }
    const EXECUTION_STATE rb = apply ? SetThreadExecutionState(want) : 0;
    LLAMA_LOG_INFO("arifi power: awake %s (thread state 0x%lx)\n",
        (rb & want) == want ? "system-required held" : "OS default", (unsigned long) rb);
}

static void power_scheme_readback(void) {
    typedef DWORD (WINAPI * act_t)(HKEY, GUID **);
    typedef DWORD (WINAPI * rd_t)(HKEY, const GUID *, const GUID *, const GUID *, LPDWORD);
    auto act_fn = (act_t) (void *) sym(L"powrprof.dll", "PowerGetActiveScheme");
    auto rd_fn  = (rd_t)  (void *) sym(L"powrprof.dll", "PowerReadACValueIndex");
    GUID * scheme = nullptr;
    if (!act_fn || !rd_fn || act_fn(nullptr, &scheme) != 0) {
        LLAMA_LOG_INFO("arifi power: pcie-aspm readback failed\narifi power: nvme readback failed\n");
        return;
    }
    static const GUID sub_pcie  = { 0x501a4d13, 0x42af, 0x4429, { 0x9f, 0xd1, 0xa8, 0x21, 0x8c, 0x26, 0x8e, 0x20 } };
    static const GUID aspm      = { 0xee12f906, 0xd277, 0x404b, { 0xb6, 0xda, 0xe5, 0xfa, 0x1a, 0x57, 0x6d, 0xf5 } };
    static const GUID sub_disk  = { 0x0012ee47, 0x9041, 0x4b5d, { 0x9b, 0x77, 0x53, 0x5f, 0xba, 0x8b, 0x14, 0x42 } };
    static const GUID nvme_idle = { 0xd639518a, 0xe56d, 0x4345, { 0x8a, 0xf2, 0xb9, 0xf3, 0x2f, 0xb2, 0x61, 0x09 } };
    DWORD v_aspm = 0, v_idle = 0;
    const bool ok_aspm = rd_fn(nullptr, scheme, &sub_pcie, &aspm, &v_aspm) == 0;
    const bool ok_idle = rd_fn(nullptr, scheme, &sub_disk, &nvme_idle, &v_idle) == 0;
    LocalFree(scheme);
    // ponytail: system-wide, so read only; writing needs a persisted pre-state + restore at next start
    LLAMA_LOG_INFO("arifi power: pcie-aspm %s (scheme AC %lu, not changed: system-wide)\n",
        !ok_aspm ? "readback failed" : v_aspm == 0 ? "OFF (full power)" : "power saving", (unsigned long) v_aspm);
    LLAMA_LOG_INFO("arifi power: nvme %s (primary idle timeout AC %lu ms, not changed: system-wide)\n",
        !ok_idle ? "readback failed" : v_idle == 0 ? "no idle transitions (full power)" : "idle power states on",
        (unsigned long) v_idle);
}

void llama_arifi_power_init(void) {
    static bool done = false;
    if (done) {
        return;
    }
    done = true;
    const bool apply = !keep_os_power();
    if (!apply) {
        LLAMA_LOG_INFO("arifi power: LLAMA_ARIFI_KEEP_OS_POWER=1, every OS default kept\n");
    }
    probe_cpu_sets();
    power_ecoqos(apply);
    power_timer(apply);
    power_awake(apply);
    power_scheme_readback();
    LLAMA_LOG_INFO("arifi power: gpu no portable full-power call (clock read by telemetry)\n");
}

void llama_arifi_power_threads(int n_threads, int n_threads_batch) {
    typedef BOOL (WINAPI * set_t)(HANDLE, const ULONG *, ULONG);
    // the first context (the main model) decides; a later drafter context with fewer threads must not squeeze it
    static bool decided = false;
    if (decided) {
        return;
    }
    decided = true;
    const int n = n_threads > n_threads_batch ? n_threads : n_threads_batch;
    if (!g_hybrid) {
        LLAMA_LOG_INFO("arifi power: cores one class (%d logical), no placement\n", g_all_lps);
        return;
    }
    if (keep_os_power() || n > (int) g_fast_ids.size()) {
        // a wider CPU pool than the fast set would oversubscribe it; only decode threads are placed
        LLAMA_LOG_INFO("arifi power: cores process default kept (%d CPU threads > %zu fast logical of %d)\n",
            n, g_fast_ids.size(), g_all_lps);
        return;
    }
    auto set_fn = (set_t) (void *) sym(L"kernel32.dll", "SetProcessDefaultCpuSets");
    const bool ok = set_fn && set_fn(GetCurrentProcess(), g_fast_ids.data(), (ULONG) g_fast_ids.size());
    LLAMA_LOG_INFO("arifi power: cores process %s (%zu fast logical, class %d, of %d)\n",
        ok ? "on fast cores" : "placement failed", g_fast_ids.size(), g_fast_class, g_all_lps);
}

void llama_arifi_power_thread(void) {
    static thread_local bool done = false;
    if (done) {
        return;
    }
    done = true;
    if (!g_hybrid || keep_os_power()) {
        return;
    }
    typedef BOOL (WINAPI * set_t)(HANDLE, const ULONG *, ULONG);
    typedef BOOL (WINAPI * get_t)(HANDLE, PULONG, ULONG, PULONG);
    auto set_fn = (set_t) (void *) sym(L"kernel32.dll", "SetThreadSelectedCpuSets");
    auto get_fn = (get_t) (void *) sym(L"kernel32.dll", "GetThreadSelectedCpuSets");
    const bool ok = set_fn && set_fn(GetCurrentThread(), g_fast_ids.data(), (ULONG) g_fast_ids.size());
    ULONG got = 0;
    std::vector<ULONG> rb(g_fast_ids.size() + 1);
    const bool rb_ok = get_fn && get_fn(GetCurrentThread(), rb.data(), (ULONG) rb.size(), &got);
    LLAMA_LOG_INFO("arifi power: decode thread %lu %s (readback %lu cpu sets, class %d)\n",
        (unsigned long) GetCurrentThreadId(), ok && rb_ok && got == g_fast_ids.size() ? "on fast cores" : "placement failed",
        (unsigned long) got, g_fast_class);
}

#else

void llama_arifi_power_init(void) {
    // ponytail: Linux/macOS pieces owed (governor, amdgpu dpm, nvme latency need root and a restore path)
    LLAMA_LOG_INFO("arifi power: not applied on this OS%s\n", keep_os_power() ? " (override set)" : "");
}

void llama_arifi_power_threads(int, int) {}

void llama_arifi_power_thread(void) {}

#endif
