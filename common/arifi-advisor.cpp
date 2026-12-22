#include "arifi-advisor.h"
#include "log.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#include <io.h>
#elif defined(__linux__)
#include <dirent.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#else
#include <unistd.h>
#endif

namespace {

static std::string read_small_file(const std::string & path) {
    std::ifstream f(path);
    if (!f) {
        return {};
    }
    std::string s;
    std::getline(f, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    return s;
}

static bool stderr_wants_ansi() {
    if (const char * nc = std::getenv("NO_COLOR"); nc && *nc) {
        return false;
    }
#ifdef _WIN32
    return _isatty(_fileno(stderr)) != 0;
#else
    return isatty(fileno(stderr)) != 0;
#endif
}

struct smbios_dimm {
    uint64_t    size_mib        = 0;
    uint32_t    rated_mts       = 0;
    uint32_t    configured_mts  = 0;
    uint8_t     form_factor     = 0;
    std::string device_locator;
    std::string bank_locator;
};

static std::string smbios_get_string(const uint8_t * base, size_t total, size_t str_start, uint8_t idx) {
    if (idx == 0 || str_start >= total) {
        return {};
    }
    size_t pos = str_start;
    uint8_t cur = 1;
    while (pos < total) {
        if (base[pos] == 0) {
            break;
        }
        size_t end = pos;
        while (end < total && base[end] != 0) {
            ++end;
        }
        if (cur == idx) {
            std::string out(reinterpret_cast<const char *>(base + pos), end - pos);
            while (!out.empty() && std::isspace((unsigned char) out.back())) { out.pop_back(); }
            size_t b = 0;
            while (b < out.size() && std::isspace((unsigned char) out[b])) { ++b; }
            return out.substr(b);
        }
        pos = end + 1;
        ++cur;
    }
    return {};
}

static void parse_smbios_type17(const uint8_t * data, size_t len, std::vector<smbios_dimm> & out) {
    size_t pos = 0;
    while (pos + 4 <= len) {
        const uint8_t type = data[pos];
        const uint8_t slen = data[pos + 1];
        if (slen < 4 || pos + slen > len) {
            break;
        }
        const size_t str_start = pos + slen;
        size_t next = str_start;
        while (next + 1 < len && !(data[next] == 0 && data[next + 1] == 0)) {
            ++next;
        }
        if (next + 1 >= len) {
            break;
        }
        const size_t next_rec = next + 2;

        if (type == 127 && slen == 4) {
            break; // End-of-table marker
        }
        if (type == 17 && slen >= 0x15) {
            auto u16 = [&](size_t off) -> uint16_t {
                return (off + 2 <= slen) ? (uint16_t) (data[pos + off] | (uint16_t(data[pos + off + 1]) << 8)) : 0;
            };
            auto u32 = [&](size_t off) -> uint32_t {
                return (off + 4 <= slen)
                    ? (uint32_t(data[pos + off]) | (uint32_t(data[pos + off + 1]) << 8) |
                       (uint32_t(data[pos + off + 2]) << 16) | (uint32_t(data[pos + off + 3]) << 24))
                    : 0;
            };
            const uint16_t raw_size = u16(0x0C);
            uint64_t size_mib = 0;
            if (raw_size == 0x7FFF && slen >= 0x20) {
                size_mib = u32(0x1C) & 0x7FFFFFFFu; // Extended Size in MiB
            } else if (raw_size != 0 && raw_size != 0xFFFF) {
                if (raw_size & 0x8000u) {
                    size_mib = (raw_size & 0x7FFFu) / 1024u; // KiB -> MiB
                } else {
                    size_mib = raw_size; // MiB
                }
            }
            if (size_mib > 0) {
                smbios_dimm d;
                d.size_mib       = size_mib;
                d.form_factor    = data[pos + 0x0E];
                d.device_locator = smbios_get_string(data, next_rec, str_start, data[pos + 0x10]);
                d.bank_locator   = smbios_get_string(data, next_rec, str_start, data[pos + 0x11]);
                if (slen >= 0x17) {
                    const uint16_t sp = u16(0x15);
                    if (sp != 0 && sp != 0xFFFF) { d.rated_mts = sp; }
                }
                if (slen >= 0x22) {
                    const uint16_t csp = u16(0x20);
                    if (csp != 0 && csp != 0xFFFF) { d.configured_mts = csp; }
                }
                if (slen >= 0x5C) {
                    if (d.rated_mts == 0) {
                        const uint32_t esp = u32(0x54);
                        if (esp > 0 && esp < 100000) { d.rated_mts = esp; }
                    }
                    if (d.configured_mts == 0) {
                        const uint32_t ecsp = u32(0x58);
                        if (ecsp > 0 && ecsp < 100000) { d.configured_mts = ecsp; }
                    }
                }
                out.push_back(std::move(d));
            }
        }
        pos = next_rec;
    }
}

static void audit_ram_dimms(const std::vector<smbios_dimm> & all_dimms, arifi_advisor_report & rep) {
    if (all_dimms.empty()) {
        return;
    }
    // Filter out soldered chip-down LPDDR packages (SMBIOS FormFactor 0x06=Proprietary/0x0A=Row of chips/0x0B=Chip)
    // when diagnosing removable single-channel DIMM/SO-DIMM slots (0x09=DIMM, 0x0D=SODIMM, 0x0F=FB-DIMM, 0x10=Die).
    std::vector<smbios_dimm> dimms;
    bool any_soldered = false;
    for (const auto & d : all_dimms) {
        if (d.form_factor == 0x0A || d.form_factor == 0x0B) {
            any_soldered = true;
        } else {
            dimms.push_back(d);
        }
    }
    if (dimms.empty()) {
        uint64_t total_gib = 0;
        uint32_t mts = 0;
        for (const auto & d : all_dimms) {
            total_gib += (d.size_mib + 512) / 1024;
            mts = std::max(mts, d.configured_mts ? d.configured_mts : d.rated_mts);
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%llu GiB soldered%s",
                (unsigned long long) total_gib,
                mts ? (" @ " + std::to_string(mts) + " MT/s").c_str() : "");
        rep.ram_summary = buf;
        return;
    }

    uint32_t min_cfg = UINT32_MAX, max_rated = 0;
    uint64_t min_gib = UINT64_MAX, max_gib = 0, total_gib = 0;
    for (const auto & d : dimms) {
        const uint64_t g = (d.size_mib + 512) / 1024;
        min_gib   = std::min(min_gib, g);
        max_gib   = std::max(max_gib, g);
        total_gib += g;
        if (d.configured_mts > 0) { min_cfg = std::min(min_cfg, d.configured_mts); }
        if (d.rated_mts > 0)      { max_rated = std::max(max_rated, d.rated_mts); }
    }
    const uint32_t shown_mts = (min_cfg != UINT32_MAX) ? min_cfg : max_rated;

    if (dimms.size() == 1 && !any_soldered) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "1x%llu GiB%s (SINGLE-CHANNEL)",
                (unsigned long long) total_gib,
                shown_mts ? (" @ " + std::to_string(shown_mts) + " MT/s").c_str() : "");
        rep.ram_summary = buf;
        rep.items.push_back({
            "critical", "ram",
            "Single-channel RAM detected (" + rep.ram_summary + ")",
            "Only 1 populated DIMM/SO-DIMM slot found. Memory-bandwidth-bound iGPU and CPU token generation runs ~40-50% slower in single-channel mode.",
            "Install a matched second RAM module for full dual-channel bandwidth (~1.6-1.9x faster decode on iGPUs)."
        });
    } else if (dimms.size() == 2 && min_gib != max_gib) {
        const uint64_t dual_gib   = 2 * min_gib;
        const uint64_t single_gib = max_gib - min_gib;
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%llu+%llu GiB%s (asymmetric Flex Mode: %lluG dual / %lluG single)",
                (unsigned long long) max_gib, (unsigned long long) min_gib,
                shown_mts ? (" @ " + std::to_string(shown_mts) + " MT/s").c_str() : "",
                (unsigned long long) dual_gib, (unsigned long long) single_gib);
        rep.ram_summary = buf;
        rep.items.push_back({
            "warn", "ram",
            "Asymmetric Flex-Mode RAM (" + std::to_string(max_gib) + " + " + std::to_string(min_gib) + " GiB)",
            "First " + std::to_string(dual_gib) + " GiB runs dual-channel, while the upper " + std::to_string(single_gib) + " GiB tail falls back to single-channel (~half bandwidth).",
            "For consistent peak bandwidth on large models/contexts, pair two matched capacity DIMMs."
        });
    } else {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%zux%llu GiB%s (%s)",
                dimms.size(),
                (unsigned long long) (min_gib == max_gib ? min_gib : total_gib / dimms.size()),
                shown_mts ? (" @ " + std::to_string(shown_mts) + " MT/s").c_str() : "",
                (dimms.size() >= 2 && min_gib == max_gib) ? "symmetric multi-channel" : "mixed");
        rep.ram_summary = buf;
    }

    if (min_cfg != UINT32_MAX && max_rated > 0 && min_cfg + 200 <= max_rated) {
        rep.items.push_back({
            "warn", "ram",
            "RAM running below rated speed (" + std::to_string(min_cfg) + " vs " + std::to_string(max_rated) + " MT/s)",
            "Configured memory clock is below the module's rated speed (EXPO/XMP likely disabled).",
            "Enable EXPO/XMP or set rated memory speed in BIOS for +10-25% iGPU memory bandwidth."
        });
    }
}

#ifdef _WIN32

static char resolve_drive_letter(const std::string & path) {
    if (path.size() >= 2 && std::isalpha((unsigned char) path[0]) && path[1] == ':') {
        return (char) std::toupper((unsigned char) path[0]);
    }
    char full[MAX_PATH] = {};
    if (!path.empty() && GetFullPathNameA(path.c_str(), MAX_PATH, full, nullptr) > 0 &&
        std::isalpha((unsigned char) full[0]) && full[1] == ':') {
        return (char) std::toupper((unsigned char) full[0]);
    }
    return 0;
}

static uint32_t reg_read_service_enum_count(const char * service_name) {
    std::string sub = std::string("SYSTEM\\CurrentControlSet\\Services\\") + service_name + "\\Enum";
    HKEY hkey = nullptr;
    if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, sub.c_str(), 0, KEY_READ, &hkey) != ERROR_SUCCESS) {
        return 0;
    }
    DWORD val = 0, sz = sizeof(val), type = 0;
    const LONG rc = RegQueryValueExA(hkey, "Count", nullptr, &type, reinterpret_cast<LPBYTE>(&val), &sz);
    RegCloseKey(hkey);
    return (rc == ERROR_SUCCESS && type == REG_DWORD) ? val : 0;
}

static void audit_windows_platform(const std::string & model_path, bool disk_streaming, arifi_advisor_report & rep) {
    // 1. Storage media bus & seek penalty (zero admin rights using dwDesiredAccess = 0)
    const char drv = resolve_drive_letter(model_path);
    if (drv != 0) {
        char vol_path[16];
        std::snprintf(vol_path, sizeof(vol_path), "\\\\.\\%c:", drv);
        HANDLE h = CreateFileA(vol_path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            bool is_hdd = false;
            {
                STORAGE_PROPERTY_QUERY q = {};
                q.PropertyId = StorageDeviceSeekPenaltyProperty;
                q.QueryType  = PropertyStandardQuery;
                DEVICE_SEEK_PENALTY_DESCRIPTOR desc = {};
                DWORD ret = 0;
                if (DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof(q), &desc, sizeof(desc), &ret, nullptr) &&
                    ret >= sizeof(desc)) {
                    is_hdd = (desc.IncursSeekPenalty != FALSE);
                }
            }
            {
                STORAGE_PROPERTY_QUERY q = {};
                q.PropertyId = StorageDeviceProperty;
                q.QueryType  = PropertyStandardQuery;
                uint8_t buf[1024] = {};
                DWORD ret = 0;
                if (DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof(q), buf, sizeof(buf), &ret, nullptr) &&
                    ret >= sizeof(STORAGE_DEVICE_DESCRIPTOR)) {
                    const auto * d = reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR *>(buf);
                    switch (d->BusType) {
                        case BusTypeNvme: rep.storage_bus = "NVMe"; break;
                        case BusTypeSata:
                        case BusTypeAta:  rep.storage_bus = "SATA"; break;
                        case BusTypeUsb:  rep.storage_bus = "USB";  break;
                        case BusTypeScsi:
                        case BusTypeSas:  rep.storage_bus = "SCSI"; break;
                        case BusTypeSd:
                        case BusTypeMmc:  rep.storage_bus = "SD/MMC"; break;
                        default:          rep.storage_bus = "Other"; break;
                    }
                }
            }
            CloseHandle(h);

            if (is_hdd) {
                rep.storage_bus = "HDD";
                rep.items.push_back({
                    "critical", "storage",
                    std::string("Spinning HDD detected on volume ") + drv + ":",
                    "Model files reside on a rotational hard drive. Model loading and any NVMe MoE streaming or lazy PLE/Engram reads will be 20-50x slower.",
                    "Move GGUF model files onto an internal NVMe SSD."
                });
            } else if (rep.storage_bus != "NVMe" && rep.storage_bus != "Unknown") {
                if (disk_streaming) {
                    rep.items.push_back({
                        "critical", "storage",
                        std::string("Non-NVMe storage (") + rep.storage_bus + ") on volume " + drv + ": with disk streaming active",
                        "This model streams experts or lazy PLE/Engram rows from disk, but volume " + std::string(1, drv) + ": is " + rep.storage_bus + " rather than NVMe (~6-14x lower random read bandwidth).",
                        "Move this model to an internal PCIe NVMe SSD for full decode and prefill throughput."
                    });
                }
            }
        }
    }

    // 2. Windows legacy SCSI-translated disk.sys vs native Windows 11 SCSI-less NVMe (nvmedisk.sys).
    // Note: even with native SCSI-less NVMe enabled, the PCIe controller stays on stornvme.sys while
    // the disk layer switches from SCSI\Disk (disk.sys) to NVME\NVMeDisk (nvmedisk.sys).
    const uint32_t n_stor = reg_read_service_enum_count("stornvme");
    const uint32_t n_nat  = reg_read_service_enum_count("nvmedisk");
    if (n_nat > 0) {
        rep.storage_driver = "nvmedisk (native SCSI-less)";
    } else if (n_stor > 0) {
        rep.storage_driver = "stornvme+disk (legacy SCSI)";
        if (disk_streaming && (rep.storage_bus == "NVMe" || rep.storage_bus == "SCSI")) {
            rep.items.push_back({
                "warn", "nvme_driver",
                "Legacy Windows NVMe SCSI translation (stornvme + disk.sys) active",
                "NVMe I/O is traversing Windows' legacy SCSI translation stack instead of native Windows 11 nvmedisk.sys (Windows Updates can also revert this).",
                "Optional boost: Windows 11 native SCSI-less NVMe driver reduces random expert-miss latency (see ArifiLabs NVMe guide; verify drive compatibility first)."
            });
        }
    }

    // 3. Windows Power Plan, PCIe ASPM (LSPM), and Primary NVMe Idle Timeout via dynamic powrprof.dll
    HMODULE hPowr = LoadLibraryA("powrprof.dll");
    if (hPowr) {
        using p_get_active = DWORD (WINAPI *)(HKEY, GUID **);
        using p_read_ac    = DWORD (WINAPI *)(HKEY, const GUID *, const GUID *, const GUID *, LPDWORD);
        auto fn_get = reinterpret_cast<p_get_active>(reinterpret_cast<void *>(GetProcAddress(hPowr, "PowerGetActiveScheme")));
        auto fn_ac  = reinterpret_cast<p_read_ac>(reinterpret_cast<void *>(GetProcAddress(hPowr, "PowerReadACValueIndex")));
        if (fn_get && fn_ac) {
            GUID * scheme = nullptr;
            if (fn_get(nullptr, &scheme) == ERROR_SUCCESS && scheme) {
                const GUID kBalanced = { 0x381b4222, 0xf694, 0x41f0, { 0x96, 0x85, 0xff, 0x5b, 0xb2, 0x60, 0xdf, 0x2e } };
                const GUID kPowerSav = { 0xa1841308, 0x3541, 0x4fab, { 0xbc, 0x81, 0xf7, 0x15, 0x56, 0xf2, 0x0b, 0x4a } };
                const GUID kHighPerf = { 0x8c5e7fda, 0xe8bf, 0x4a96, { 0x9a, 0x85, 0xa6, 0xe2, 0x3a, 0x8c, 0x63, 0x5c } };
                const GUID kUltimate = { 0xe9a42b02, 0xd5df, 0x448d, { 0xaa, 0x00, 0x03, 0xf1, 0x47, 0x49, 0xeb, 0x61 } };
                if (IsEqualGUID(*scheme, kHighPerf)) {
                    rep.power_profile = "High Performance";
                } else if (IsEqualGUID(*scheme, kUltimate)) {
                    rep.power_profile = "Ultimate Performance";
                } else if (IsEqualGUID(*scheme, kPowerSav)) {
                    rep.power_profile = "Power Saver";
                    rep.items.push_back({
                        "critical", "power",
                        "Windows Power Saver plan is active",
                        "Power Saver aggressively caps CPU/iGPU boost clocks and puts NVMe links to sleep.",
                        "Switch Windows Power Plan to High Performance or Ultimate Performance (powercfg /setactive SCHEME_MIN)."
                    });
                } else if (IsEqualGUID(*scheme, kBalanced)) {
                    rep.power_profile = "Balanced";
                    rep.items.push_back({
                        "warn", "power",
                        "Windows Balanced power plan active",
                        "Balanced mode can delay CPU/iGPU boost ramps and allow aggressive idle sleep between token bursts.",
                        "For consistent peak inference throughput, consider High Performance power plan on AC."
                    });
                } else {
                    rep.power_profile = "Custom";
                }

                // PCIe Link State Power Management (ASPM) on AC
                const GUID kSubPcie = { 0x501a4d13, 0x42af, 0x4429, { 0x9f, 0xd1, 0xa8, 0x21, 0x8c, 0x26, 0x8e, 0x20 } };
                const GUID kAspm    = { 0xee12f906, 0xd277, 0x404b, { 0xb6, 0xda, 0xe5, 0xfa, 0x1a, 0x57, 0x6d, 0xf5 } };
                DWORD aspm_ac = 0;
                if (fn_ac(nullptr, scheme, &kSubPcie, &kAspm, &aspm_ac) == ERROR_SUCCESS && aspm_ac > 0) {
                    rep.items.push_back({
                        "warn", "power",
                        std::string("PCIe Link State Power Management (ASPM) enabled on AC (level=") + std::to_string(aspm_ac) + ")",
                        "PCIe ASPM adds link wake latency to NVMe and GPU transfers between bursts.",
                        "Set Power Options -> PCI Express -> Link State Power Management -> Off (AC)."
                    });
                }

                // Primary NVMe Idle Timeout (ms) on AC when disk streaming is active
                if (disk_streaming) {
                    const GUID kSubDisk  = { 0x0012ee47, 0x9041, 0x4b5d, { 0x9b, 0x77, 0x53, 0x5f, 0xba, 0x8b, 0x14, 0x42 } };
                    const GUID kNvmeIdle = { 0xd639518a, 0xe56d, 0x4345, { 0x8a, 0xf2, 0xb9, 0xf3, 0x2f, 0xb2, 0x61, 0x09 } };
                    DWORD nvme_idle_ms = 0;
                    if (fn_ac(nullptr, scheme, &kSubDisk, &kNvmeIdle, &nvme_idle_ms) == ERROR_SUCCESS &&
                        nvme_idle_ms > 0 && nvme_idle_ms <= 500) {
                        rep.items.push_back({
                            "warn", "power",
                            "Windows Primary NVMe Idle Timeout is " + std::to_string(nvme_idle_ms) + " ms on AC",
                            "Short NVMe idle timeouts drop the SSD into low-power APST sleep states between decode bursts, adding wake latency on expert misses.",
                            "Raise Primary NVMe Idle Timeout (or set to 0 / disabled on AC) in Advanced Power Options."
                        });
                    }
                }
                LocalFree(scheme);
            }
        }
        FreeLibrary(hPowr);
    }

    // 4. SMBIOS Type 17 RAM topology (zero admin via GetSystemFirmwareTable('RSMB' = 0x52534D42, 0, ...))
    constexpr DWORD kRsmb = 0x52534D42u;
    const UINT sz = GetSystemFirmwareTable(kRsmb, 0, nullptr, 0);
    if (sz > 8 && sz < (1u << 20)) {
        std::vector<uint8_t> raw(sz);
        if (GetSystemFirmwareTable(kRsmb, 0, raw.data(), sz) == sz) {
            // RawSMBIOSData header is 8 bytes before SMBIOSTableData
            std::vector<smbios_dimm> dimms;
            parse_smbios_type17(raw.data() + 8, raw.size() - 8, dimms);
            audit_ram_dimms(dimms, rep);
        }
    }
}

#elif defined(__linux__)

static std::string strip_linux_part_suffix(std::string dev) {
    if (dev.rfind("nvme", 0) == 0 || dev.rfind("mmcblk", 0) == 0) {
        const size_t p = dev.rfind('p');
        if (p != std::string::npos && p + 1 < dev.size() && std::isdigit((unsigned char) dev[p + 1])) {
            return dev.substr(0, p);
        }
        return dev;
    }
    while (!dev.empty() && std::isdigit((unsigned char) dev.back())) {
        dev.pop_back();
    }
    return dev;
}

static std::string resolve_linux_dev_from_mountinfo(dev_t dev, const std::string & model_path) {
    char target_majmin[32];
    std::snprintf(target_majmin, sizeof(target_majmin), "%u:%u", major(dev), minor(dev));

    char real_buf[4096] = {};
    const std::string abs_path = (!model_path.empty() && realpath(model_path.c_str(), real_buf))
        ? std::string(real_buf)
        : model_path;

    std::ifstream mi("/proc/self/mountinfo");
    if (!mi) {
        return {};
    }
    std::string line;
    std::string best_source;
    size_t best_mp_len = 0;
    while (std::getline(mi, line)) {
        const size_t sep = line.find(" - ");
        if (sep == std::string::npos) {
            continue;
        }
        std::istringstream pre(line.substr(0, sep));
        std::string id, pid, majmin, root, mp;
        if (!(pre >> id >> pid >> majmin >> root >> mp)) {
            continue;
        }
        std::istringstream post(line.substr(sep + 3));
        std::string fstype, source;
        if (!(post >> fstype >> source)) {
            continue;
        }
        if (source.rfind("/dev/", 0) != 0) {
            continue;
        }
        const bool dev_match = (majmin == target_majmin);
        const bool path_match = !abs_path.empty() &&
            (mp == "/" || (abs_path.rfind(mp, 0) == 0 && (abs_path.size() == mp.size() || abs_path[mp.size()] == '/')));
        if ((dev_match || (major(dev) == 0 && path_match)) && mp.size() >= best_mp_len) {
            best_mp_len = mp.size();
            best_source = source;
        }
    }
    if (best_source.empty()) {
        return {};
    }
    char dev_real[4096] = {};
    const std::string dev_path = realpath(best_source.c_str(), dev_real) ? std::string(dev_real) : best_source;
    const size_t slash = dev_path.rfind('/');
    const std::string leaf = (slash != std::string::npos) ? dev_path.substr(slash + 1) : dev_path;
    return strip_linux_part_suffix(leaf);
}

static bool linux_has_any_nvme_block() {
    DIR * d = opendir("/sys/block");
    if (!d) {
        return false;
    }
    bool found = false;
    while (struct dirent * ent = readdir(d)) {
        if (std::strncmp(ent->d_name, "nvme", 4) == 0) {
            found = true;
            break;
        }
    }
    closedir(d);
    return found;
}

static void audit_linux_platform(const std::string & model_path, bool disk_streaming, arifi_advisor_report & rep) {
    // 1. Resolve block device for model_path via /sys/dev/block/<maj>:<min>, falling back to
    //    /proc/self/mountinfo for filesystems with anonymous major=0 (btrfs, ZFS, overlayfs).
    struct stat st = {};
    std::string base_dev;
    if (!model_path.empty() && stat(model_path.c_str(), &st) == 0) {
        if (major(st.st_dev) != 0) {
            char link_path[64];
            std::snprintf(link_path, sizeof(link_path), "/sys/dev/block/%u:%u", major(st.st_dev), minor(st.st_dev));
            char resolved[512] = {};
            const ssize_t n = readlink(link_path, resolved, sizeof(resolved) - 1);
            if (n > 0) {
                resolved[n] = '\0';
                std::string s(resolved);
                const size_t slash = s.rfind('/');
                std::string dev = (slash != std::string::npos) ? s.substr(slash + 1) : s;
                base_dev = strip_linux_part_suffix(dev);
            }
        }
        if (base_dev.empty()) {
            base_dev = resolve_linux_dev_from_mountinfo(st.st_dev, model_path);
        }
    }

    if (!base_dev.empty()) {
        const std::string rot = read_small_file("/sys/block/" + base_dev + "/queue/rotational");
        const bool is_nvme = base_dev.rfind("nvme", 0) == 0;
        if (rot == "1") {
            rep.storage_bus = "HDD";
            rep.items.push_back({
                "critical", "storage",
                "Spinning HDD detected (/dev/" + base_dev + ")",
                "Model files are on a rotational disk. Model loading and disk-streamed MoE/PLE reads will be 20-50x slower.",
                "Move GGUF model files onto an internal NVMe SSD."
            });
        } else if (is_nvme) {
            rep.storage_bus    = "NVMe";
            rep.storage_driver = "nvme (native)";
            const std::string sched = read_small_file("/sys/block/" + base_dev + "/queue/scheduler");
            if (!sched.empty() && sched.find("[none]") == std::string::npos) {
                rep.items.push_back({
                    "warn", "storage",
                    "NVMe I/O scheduler on /dev/" + base_dev + " is not 'none' (" + sched + ")",
                    "Non-none block schedulers add CPU and queue overhead to high-IOPS unbuffered NVMe expert reads.",
                    "Set NVMe scheduler to 'none' (echo none | sudo tee /sys/block/" + base_dev + "/queue/scheduler)."
                });
            }
        } else {
            rep.storage_bus = (base_dev.rfind("sd", 0) == 0) ? "SATA/USB" : base_dev;
            if (disk_streaming) {
                rep.items.push_back({
                    "critical", "storage",
                    "Non-NVMe storage (/dev/" + base_dev + ") with disk streaming active",
                    "This model streams experts or lazy PLE/Engram rows from disk, but /dev/" + base_dev + " is not an NVMe drive.",
                    "Move this model to an internal PCIe NVMe SSD for full decode and prefill throughput."
                });
            }
        }
    }

    // 2. Linux NVMe APST sleep state (nvme_core.default_ps_max_latency_us)
    if (disk_streaming || rep.storage_bus == "NVMe" || linux_has_any_nvme_block()) {
        const std::string apst = read_small_file("/sys/module/nvme_core/parameters/default_ps_max_latency_us");
        if (!apst.empty()) {
            const long long us = std::atoll(apst.c_str());
            if (us > 0) {
                rep.items.push_back({
                    disk_streaming ? "warn" : "info", "power",
                    "Linux NVMe APST sleep states active (default_ps_max_latency_us=" + apst + " us)",
                    "Autonomous Power State Transitions put the NVMe drive into sleep states (PS3/PS4) between bursts, adding millisecond wake penalties on model load and disk-streamed expert misses.",
                    "Add nvme_core.default_ps_max_latency_us=0 to kernel boot parameters (GRUB / Limine / systemd-boot)."
                });
            }
        }
    }

    // 3. Linux PCIe ASPM policy
    const std::string aspm = read_small_file("/sys/module/pcie_aspm/parameters/policy");
    if (aspm.find("[powersave]") != std::string::npos || aspm.find("[powersupersave]") != std::string::npos) {
        rep.items.push_back({
            "warn", "power",
            "Linux PCIe ASPM power-saving active (" + aspm + ")",
            "PCIe link power saving adds wake latency to NVMe and GPU transactions.",
            "Set pcie_aspm.policy=performance via sysfs or kernel cmdline."
        });
    }

    // 4. Linux CPU governor & AMD GPU DPM level
    const std::string gov = read_small_file("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    if (!gov.empty()) {
        rep.power_profile = gov;
        if (gov == "powersave") {
            rep.items.push_back({
                "warn", "power",
                "CPU scaling governor is 'powersave'",
                "Powersave governor slows CPU-side expert remapping, DF11 PLE decode, and tokenization.",
                "Switch CPU governor to 'performance' or 'schedutil' (e.g. cpupower frequency-set -g performance)."
            });
        }
    }
    for (int idx = 0; idx < 4; ++idx) {
        const std::string dpm = read_small_file("/sys/class/drm/card" + std::to_string(idx) + "/device/power_dpm_force_performance_level");
        if (dpm == "low") {
            rep.items.push_back({
                "critical", "gpu",
                "AMD GPU card" + std::to_string(idx) + " DPM forced to 'low'",
                "GPU clocks are locked to minimum power state, severely throttling Vulkan compute.",
                "Set power_dpm_force_performance_level to 'auto' or 'high'."
            });
            break;
        }
    }

    // 5. SMBIOS Type 17 RAM topology (best-effort when /sys/firmware/dmi/tables/DMI is readable;
    //    fallback to /proc/meminfo MemTotal non-power-of-two check when DMI is root-only 0400).
    std::ifstream dmi("/sys/firmware/dmi/tables/DMI", std::ios::binary);
    if (dmi) {
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(dmi)), std::istreambuf_iterator<char>());
        if (!raw.empty() && raw.size() < (1u << 20)) {
            std::vector<smbios_dimm> dimms;
            parse_smbios_type17(raw.data(), raw.size(), dimms);
            audit_ram_dimms(dimms, rep);
        }
    }
    if (rep.ram_summary == "Unknown") {
        std::ifstream meminfo("/proc/meminfo");
        std::string line;
        uint64_t total_kib = 0;
        while (std::getline(meminfo, line)) {
            if (line.rfind("MemTotal:", 0) == 0) {
                std::istringstream iss(line.substr(9));
                iss >> total_kib;
                break;
            }
        }
        if (total_kib > 0) {
            const uint64_t gib = (total_kib + (512ULL << 10)) >> 20;
            // Detect likely asymmetric Flex-Mode totals (e.g. 24 = 16+8, 40 = 32+8, 48 = 32+16),
            // accounting for typical 0.5-6 GiB BIOS UMA reservations on iGPUs.
            const bool likely_flex =
                (gib >= 20 && gib <= 24) ||
                (gib >= 36 && gib <= 40) ||
                (gib >= 42 && gib <= 48);
            if (likely_flex) {
                rep.ram_summary = std::to_string(gib) + " GiB OS-visible (non-power-of-two; possible asymmetric Flex Mode, DMI unreadable)";
                rep.items.push_back({
                    "info", "ram",
                    "Non-power-of-two OS RAM (" + std::to_string(gib) + " GiB; DMI unreadable without root)",
                    "OS-visible RAM is non-power-of-two, which often indicates asymmetric Flex-Mode DIMMs (e.g. 32+16 GiB where upper capacity runs single-channel) or a fixed BIOS UMA carve-out.",
                    "If using mismatched DIMMs, pairing matched capacities restores full dual-channel bandwidth across all memory."
                });
            } else {
                rep.ram_summary = std::to_string(gib) + " GiB OS-visible (DMI unreadable)";
            }
        }
    }
}
#endif

} // namespace

arifi_advisor_report arifi_advisor_run(
        const std::string & model_path,
        bool disk_streaming_active,
        bool print_log) {
    arifi_advisor_report rep;
    rep.disk_streaming = disk_streaming_active;

    if (const char * e = std::getenv("LLAMA_ARIFI_ADVISOR"); e && e[0] == '0' && e[1] == '\0') {
        return rep;
    }

#ifdef _WIN32
    audit_windows_platform(model_path, disk_streaming_active, rep);
#elif defined(__linux__)
    audit_linux_platform(model_path, disk_streaming_active, rep);
#else
    (void) model_path;
#endif

    if (print_log) {
        const bool ansi = stderr_wants_ansi();
        const char * C_RED = ansi ? "\033[1;31m" : "";
        const char * C_YEL = ansi ? "\033[1;33m" : "";
        const char * C_RST = ansi ? "\033[0m"    : "";

        LOG_INF("[arifi-advisor] platform: storage=%s (%s) | power=%s | ram=%s | disk_stream=%d\n",
                rep.storage_bus.c_str(), rep.storage_driver.c_str(),
                rep.power_profile.c_str(), rep.ram_summary.c_str(),
                (int) rep.disk_streaming);

        for (const auto & it : rep.items) {
            if (it.severity == "critical") {
                LOG_ERR("%s[arifi-advisor] CRITICAL [%s]: %s -- %s | Action: %s%s\n",
                        C_RED, it.category.c_str(), it.title.c_str(), it.detail.c_str(), it.action.c_str(), C_RST);
            } else if (it.severity == "warn") {
                LOG_WRN("%s[arifi-advisor] WARN [%s]: %s -- %s | Tip: %s%s\n",
                        C_YEL, it.category.c_str(), it.title.c_str(), it.detail.c_str(), it.action.c_str(), C_RST);
            } else if (!it.action.empty()) {
                LOG_INF("[arifi-advisor] INFO [%s]: %s -- %s | Tip: %s\n",
                        it.category.c_str(), it.title.c_str(), it.detail.c_str(), it.action.c_str());
            } else {
                LOG_INF("[arifi-advisor] INFO [%s]: %s -- %s\n",
                        it.category.c_str(), it.title.c_str(), it.detail.c_str());
            }
        }
    }

    return rep;
}
