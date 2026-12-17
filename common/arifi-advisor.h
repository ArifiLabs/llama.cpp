#pragma once

#include <string>
#include <vector>

struct arifi_advisor_item {
    std::string severity; // "critical" (RED), "warn" (AMBER), "info"
    std::string category; // "storage", "nvme_driver", "power", "ram", "gpu"
    std::string title;
    std::string detail;
    std::string action;
};

struct arifi_advisor_report {
    std::string storage_bus    = "Unknown"; // "NVMe", "SATA", "USB", "SCSI", "HDD", "Unknown"
    std::string storage_driver = "Unknown"; // "stornvme", "nvmedisk", "nvme", "Unknown"
    std::string power_profile  = "Unknown"; // "Balanced", "High Performance", "Power Saver", "powersave", ...
    std::string ram_summary    = "Unknown"; // e.g. "2x48 GiB @ 5600 MT/s (symmetric dual-channel)"
    bool        disk_streaming = false;
    std::vector<arifi_advisor_item> items;
};

// Read-only (< 3 ms) platform hardware/OS performance audit.
// Detects storage bus (NVMe vs SATA/USB/HDD), Windows stornvme vs native SCSI-less NVMe,
// NVMe APST/Idle & PCIe ASPM/LSPM power states, power plan / CPU governor, and SMBIOS RAM
// single-channel / Flex-Mode / EXPO configuration. Never modifies OS, BIOS, or registry.
// Opt-out: LLAMA_ARIFI_ADVISOR=0.
arifi_advisor_report arifi_advisor_run(
        const std::string & model_path,
        bool disk_streaming_active,
        bool print_log = true);
