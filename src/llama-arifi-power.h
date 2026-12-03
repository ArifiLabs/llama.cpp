#pragma once

// Full power while the engine runs (PL-LI-261). Every piece logs one 'arifi power:' readback line.
// LLAMA_ARIFI_KEEP_OS_POWER=1 keeps every OS default (readbacks still logged).
void llama_arifi_power_init(void);
void llama_arifi_power_threads(int n_threads, int n_threads_batch);
void llama_arifi_power_thread(void);
