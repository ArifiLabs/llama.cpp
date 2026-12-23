#pragma once

// Clean-room MITNC-1.0 Vulkan Compute Runner for exl3_viterbi.comp.
// Accelerates exact 16-bit circular tail-biting Pull-Viterbi quantization on any Vulkan 1.1+ GPU
// (AMD RDNA1-4, NVIDIA, Intel Arc, Apple MoltenVK), with automatic graceful fallback to CPU SIMD.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef EXL3_HAS_VULKAN
#include <vulkan/vulkan.h>
#include "exl3_viterbi_spv.h"
#endif

namespace exl3_vk {

struct viterbi_gpu {
    static constexpr uint32_t MAX_BATCH = 128u; // 128 tiles/dispatch (8 WGs/CU on 890M -> max occupancy, ~10ms!)
    bool ready = false;
    bool is_discrete = false;
    char dev_name[256] = {};

#ifdef EXL3_HAS_VULKAN
    VkInstance            instance    = VK_NULL_HANDLE;
    VkPhysicalDevice      phys_dev    = VK_NULL_HANDLE;
    VkDevice              device      = VK_NULL_HANDLE;
    uint32_t              q_family    = 0;
    VkQueue               queue       = VK_NULL_HANDLE;
    VkCommandPool         cmd_pool    = VK_NULL_HANDLE;
    VkCommandBuffer       cmd_buf     = VK_NULL_HANDLE;
    VkFence               fence       = VK_NULL_HANDLE;
    VkDescriptorSetLayout ds_layout   = VK_NULL_HANDLE;
    VkPipelineLayout      pipe_layout = VK_NULL_HANDLE;
    VkShaderModule        shader_mod  = VK_NULL_HANDLE;
    VkPipeline            pipeline    = VK_NULL_HANDLE;
    VkDescriptorPool      ds_pool     = VK_NULL_HANDLE;
    VkDescriptorSet       ds          = VK_NULL_HANDLE;

    struct buf_t {
        VkBuffer       buf  = VK_NULL_HANDLE;
        VkDeviceMemory mem  = VK_NULL_HANDLE;
        VkDeviceSize   size = 0;
        void         * map  = nullptr;
    };
    buf_t b_win, b_pout, b_qout, b_bp, b_nxt;

    int32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags fallback) {
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(phys_dev, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return (int32_t) i;
        }
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & fallback) == fallback) return (int32_t) i;
        }
        return -1;
    }

    bool alloc_buf(buf_t & b, VkDeviceSize sz, VkMemoryPropertyFlags want, VkMemoryPropertyFlags fb, bool map_it) {
        b.size = sz;
        VkBufferCreateInfo bci = {};
        bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size        = sz;
        bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bci, nullptr, &b.buf) != VK_SUCCESS) return false;

        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(device, b.buf, &mr);
        int32_t mt = find_mem_type(mr.memoryTypeBits, want, fb);
        if (mt < 0) return false;

        VkMemoryAllocateInfo mai = {};
        mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize  = mr.size;
        mai.memoryTypeIndex = (uint32_t) mt;
        if (vkAllocateMemory(device, &mai, nullptr, &b.mem) != VK_SUCCESS) return false;
        if (vkBindBufferMemory(device, b.buf, b.mem, 0) != VK_SUCCESS) return false;
        if (map_it) {
            if (vkMapMemory(device, b.mem, 0, sz, 0, &b.map) != VK_SUCCESS) return false;
        }
        return true;
    }

    void free_buf(buf_t & b) {
        if (device != VK_NULL_HANDLE) {
            if (b.map) { vkUnmapMemory(device, b.mem); b.map = nullptr; }
            if (b.buf) { vkDestroyBuffer(device, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
            if (b.mem) { vkFreeMemory(device, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
        }
    }
#endif

    bool init(int device_idx = 0) {
#ifndef EXL3_HAS_VULKAN
        (void) device_idx;
        return false;
#else
        VkApplicationInfo app = {};
        app.sType      = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "llama-quantize-exl3";
        app.apiVersion = VK_API_VERSION_1_1;

        VkInstanceCreateInfo ici = {};
        ici.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) return false;

        uint32_t n_dev = 0;
        vkEnumeratePhysicalDevices(instance, &n_dev, nullptr);
        if (n_dev == 0) { shutdown(); return false; }
        std::vector<VkPhysicalDevice> devs(n_dev);
        vkEnumeratePhysicalDevices(instance, &n_dev, devs.data());

        // Prefer discrete/integrated GPUs; respect device_idx if valid
        int chosen = -1;
        if (device_idx >= 0 && device_idx < (int) n_dev) {
            chosen = device_idx;
        } else {
            for (uint32_t i = 0; i < n_dev; ++i) {
                VkPhysicalDeviceProperties props;
                vkGetPhysicalDeviceProperties(devs[i], &props);
                if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                    props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
                    chosen = (int) i;
                    break;
                }
            }
            if (chosen < 0) chosen = 0;
        }
        phys_dev = devs[chosen];
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(phys_dev, &props);
        if (props.limits.maxComputeSharedMemorySize < 20480u) { shutdown(); return false; }
        is_discrete = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
        snprintf(dev_name, sizeof(dev_name), "%s", props.deviceName);

        uint32_t n_qf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &n_qf, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(n_qf);
        vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &n_qf, qfs.data());
        bool found_q = false;
        for (uint32_t i = 0; i < n_qf; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { q_family = i; found_q = true; break; }
        }
        if (!found_q) { shutdown(); return false; }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci = {};
        qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = q_family;
        qci.queueCount       = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci = {};
        dci.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos    = &qci;
        if (vkCreateDevice(phys_dev, &dci, nullptr, &device) != VK_SUCCESS) { shutdown(); return false; }
        vkGetDeviceQueue(device, q_family, 0, &queue);

        VkCommandPoolCreateInfo cpci = {};
        cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = q_family;
        if (vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) { shutdown(); return false; }

        VkCommandBufferAllocateInfo cbai = {};
        cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool        = cmd_pool;
        cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device, &cbai, &cmd_buf) != VK_SUCCESS) { shutdown(); return false; }

        VkFenceCreateInfo fci = {};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) { shutdown(); return false; }

        // 5 storage buffers: w_in, packed_out, q_out, bp_buf, nxt_buf
        VkDescriptorSetLayoutBinding binds[5] = {};
        for (uint32_t i = 0; i < 5u; ++i) {
            binds[i].binding         = i;
            binds[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci = {};
        dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 5;
        dslci.pBindings    = binds;
        if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &ds_layout) != VK_SUCCESS) { shutdown(); return false; }

        VkPushConstantRange pcr = {};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset     = 0;
        pcr.size       = 4u * sizeof(uint32_t);

        VkPipelineLayoutCreateInfo plci = {};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 1;
        plci.pSetLayouts            = &ds_layout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pcr;
        if (vkCreatePipelineLayout(device, &plci, nullptr, &pipe_layout) != VK_SUCCESS) { shutdown(); return false; }

        VkShaderModuleCreateInfo smci = {};
        smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = sizeof(exl3_viterbi_spv);
        smci.pCode    = exl3_viterbi_spv;
        if (vkCreateShaderModule(device, &smci, nullptr, &shader_mod) != VK_SUCCESS) { shutdown(); return false; }

        VkComputePipelineCreateInfo pci = {};
        pci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pci.layout       = pipe_layout;
        pci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        pci.stage.module = shader_mod;
        pci.stage.pName  = "main";
        if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipeline) != VK_SUCCESS) { shutdown(); return false; }

        // Allocate persistent buffers (host-coherent I/O + device-local scratch)
        const VkMemoryPropertyFlags host_vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkMemoryPropertyFlags dev_loc  = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        if (!alloc_buf(b_win,  (VkDeviceSize) MAX_BATCH * 256u * sizeof(float),              host_vis, host_vis, true)  ||
            !alloc_buf(b_pout, (VkDeviceSize) MAX_BATCH * 64u  * sizeof(uint32_t),           host_vis, host_vis, true)  ||
            !alloc_buf(b_qout, (VkDeviceSize) MAX_BATCH * 256u * sizeof(float),              host_vis, host_vis, true)  ||
            !alloc_buf(b_bp,   (VkDeviceSize) MAX_BATCH * 255u * 2048u * sizeof(uint32_t),   dev_loc,  host_vis, false) ||
            !alloc_buf(b_nxt,  (VkDeviceSize) MAX_BATCH * 8192u * sizeof(float),             dev_loc,  host_vis, false)) {
            shutdown();
            return false;
        }

        VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 };
        VkDescriptorPoolCreateInfo dpci = {};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes    = &dps;
        if (vkCreateDescriptorPool(device, &dpci, nullptr, &ds_pool) != VK_SUCCESS) { shutdown(); return false; }

        VkDescriptorSetAllocateInfo dsai = {};
        dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool     = ds_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts        = &ds_layout;
        if (vkAllocateDescriptorSets(device, &dsai, &ds) != VK_SUCCESS) { shutdown(); return false; }

        buf_t * bufs[5] = { &b_win, &b_pout, &b_qout, &b_bp, &b_nxt };
        VkDescriptorBufferInfo dbis[5] = {};
        VkWriteDescriptorSet   wds[5]  = {};
        for (uint32_t i = 0; i < 5u; ++i) {
            dbis[i] = { bufs[i]->buf, 0, bufs[i]->size };
            wds[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wds[i].dstSet          = ds;
            wds[i].dstBinding      = i;
            wds[i].descriptorCount = 1;
            wds[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wds[i].pBufferInfo     = &dbis[i];
        }
        vkUpdateDescriptorSets(device, 5, wds, 0, nullptr);
        ready = true;
        return true;
#endif
    }

    void shutdown() {
#ifdef EXL3_HAS_VULKAN
        ready = false;
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
            free_buf(b_win); free_buf(b_pout); free_buf(b_qout); free_buf(b_bp); free_buf(b_nxt);
            if (ds_pool)     { vkDestroyDescriptorPool(device, ds_pool, nullptr);         ds_pool = VK_NULL_HANDLE; }
            if (pipeline)    { vkDestroyPipeline(device, pipeline, nullptr);              pipeline = VK_NULL_HANDLE; }
            if (shader_mod)  { vkDestroyShaderModule(device, shader_mod, nullptr);        shader_mod = VK_NULL_HANDLE; }
            if (pipe_layout) { vkDestroyPipelineLayout(device, pipe_layout, nullptr);     pipe_layout = VK_NULL_HANDLE; }
            if (ds_layout)   { vkDestroyDescriptorSetLayout(device, ds_layout, nullptr);  ds_layout = VK_NULL_HANDLE; }
            if (fence)       { vkDestroyFence(device, fence, nullptr);                    fence = VK_NULL_HANDLE; }
            if (cmd_pool)    { vkDestroyCommandPool(device, cmd_pool, nullptr);           cmd_pool = VK_NULL_HANDLE; }
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
#endif
    }

    ~viterbi_gpu() { shutdown(); }

    bool supports_rate(uint32_t rate_x2) const {
        return ready && (rate_x2 == 6u || rate_x2 == 7u || rate_x2 == 8u || rate_x2 == 10u || rate_x2 == 12u || rate_x2 == 16u);
    }

    bool encode_batch(
        const float * w_in_all,    // [n_tiles * 256]
        uint32_t      n_tiles,
        uint32_t      rate_x2,
        uint32_t      codebook,
        uint32_t    * packed_out,  // [n_tiles * 4 * rate_x2]
        float       * q_out_all) { // [n_tiles * 256]
#ifndef EXL3_HAS_VULKAN
        (void) w_in_all; (void) n_tiles; (void) rate_x2; (void) codebook; (void) packed_out; (void) q_out_all;
        return false;
#else
        if (!supports_rate(rate_x2)) return false;
        const uint32_t nwords = 4u * rate_x2;
        const uint32_t bp_stride_u32 = (1u << (16u - (rate_x2 >> 1))) >> 2;

        for (uint32_t off = 0; off < n_tiles; off += MAX_BATCH) {
            const uint32_t cnt = (n_tiles - off < MAX_BATCH) ? (n_tiles - off) : MAX_BATCH;
            memcpy(b_win.map, w_in_all + (size_t) off * 256u, (size_t) cnt * 256u * sizeof(float));

            vkResetFences(device, 1, &fence);
            vkResetCommandBuffer(cmd_buf, 0);
            VkCommandBufferBeginInfo cbi = {};
            cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd_buf, &cbi);
            vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &ds, 0, nullptr);
            uint32_t pc[4] = { cnt, rate_x2, codebook, bp_stride_u32 };
            vkCmdPushConstants(cmd_buf, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            vkCmdDispatch(cmd_buf, cnt, 1u, 1u);
            vkEndCommandBuffer(cmd_buf);

            VkSubmitInfo si = {};
            si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers    = &cmd_buf;
            if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return false;
            if (vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;

            memcpy(packed_out + (size_t) off * nwords, b_pout.map, (size_t) cnt * nwords * sizeof(uint32_t));
            if (q_out_all) {
                memcpy(q_out_all + (size_t) off * 256u, b_qout.map, (size_t) cnt * 256u * sizeof(float));
            }
        }
        return true;
#endif
    }
};

} // namespace exl3_vk
