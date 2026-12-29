// 验证：IFRNet warp+融合在 Adreno 上的真实 GPU 成本。
//
// 为什么单独做：在 gamescope 里分段测量都很小（上传 0.25ms、submit 0.05ms），
// 但整机帧率掉 1/3，怀疑是「1920x993 图上每像素 16 次 texelFetch」的显存带宽。
// 这里用纯 Vulkan 复刻同一份着色器逻辑，改变输出分辨率单独计时。
//
// run: ./warp_bench <spv> <img0.raw> <img1.raw> <flowdump_dir> <qparams> [iters]

#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <cmath>

#define VKCK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "VK FAIL %s rc=%d line %d\n", #x, (int)r_, __LINE__); exit(20); } } while (0)

static double now_ms() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

static std::vector<char> readFile(const char* p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(21); }
    size_t n = (size_t)f.tellg();
    std::vector<char> v(n);
    f.seekg(0); f.read(v.data(), n);
    return v;
}

static std::vector<float> readFloat(const char* p, size_t count) {
    std::vector<float> v(count);
    FILE* f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(22); }
    size_t got = fread(v.data(), sizeof(float), count, f);
    fclose(f);
    if (got != count)
        fprintf(stderr, "warning: %s read %zu of %zu floats\n", p, got, count);
    return v;
}

static std::vector<uint8_t> readBytes(const char* p, size_t count) {
    std::vector<uint8_t> v(count);
    FILE* f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(22); }
    size_t got = fread(v.data(), 1, count, f);
    fclose(f);
    if (got != count)
        fprintf(stderr, "warning: %s read %zu of %zu bytes\n", p, got, count);
    return v;
}

static VkInstance g_inst;
static VkPhysicalDevice g_pdev;
static VkDevice g_dev;
static VkQueue g_queue;
static uint32_t g_qfam;

static uint32_t findMemType(uint32_t bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(g_pdev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props)
            return i;
    return 0xffffffffu;
}

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* map = nullptr;
    VkDeviceSize size = 0;
};

static Buf makeBuf(VkDeviceSize size, VkBufferUsageFlags usage) {
    Buf b;
    b.size = size;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VKCK(vkCreateBuffer(g_dev, &bci, nullptr, &b.buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(g_dev, b.buf, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = findMemType(mr.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VKCK(vkAllocateMemory(g_dev, &mai, nullptr, &b.mem));
    VKCK(vkBindBufferMemory(g_dev, b.buf, b.mem, 0));
    VKCK(vkMapMemory(g_dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
    return b;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <spv> <img0.raw> <img1.raw> <flowdir> <qparams> [iters]\n", argv[0]);
        return 1;
    }
    const char* spvPath = argv[1];
    const char* img0Path = argv[2];
    const char* img1Path = argv[3];
    const char* flowDir = argv[4];
    const char* qpath = argv[5];
    int iters = argc > 6 ? atoi(argv[6]) : 200;

    // 模型分辨率固定 416x240（与 NPU 输出一致）
    const int MW = 416, MH = 240;
    const size_t MN = (size_t)MW * MH;

    float qs[8]; int qo[8];
    {
        FILE* f = fopen(qpath, "r");
        if (!f) { fprintf(stderr, "no qparams\n"); return 1; }
        int nq = 0;
        while (nq < 8 && fscanf(f, " %f %d", &qs[nq], &qo[nq]) == 2) nq++;
        fclose(f);
        if (nq < 7) { fprintf(stderr, "qparams short\n"); return 1; }
    }

    // 载入源图（float32 planar RGB，按 416x240 的 dump）
    auto img0 = readFloat(img0Path, MN * 3);
    auto img1 = readFloat(img1Path, MN * 3);

    // 光流/mask/resid 是 uint8 planar
    std::string fd(flowDir);
    auto f0 = readBytes((fd + "_out0.bin").c_str(), MN * 2);
    auto f1 = readBytes((fd + "_out1.bin").c_str(), MN * 2);
    auto mk = readBytes((fd + "_out2.bin").c_str(), MN);
    auto rs = readBytes((fd + "_out3.bin").c_str(), MN * 3);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VKCK(vkCreateInstance(&ici, nullptr, &g_inst));

    uint32_t np = 0;
    vkEnumeratePhysicalDevices(g_inst, &np, nullptr);
    std::vector<VkPhysicalDevice> pds(np);
    vkEnumeratePhysicalDevices(g_inst, &np, pds.data());
    g_pdev = pds[0];

    uint32_t nqfm = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g_pdev, &nqfm, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqfm);
    vkGetPhysicalDeviceQueueFamilyProperties(g_pdev, &nqfm, qfs.data());
    for (uint32_t i = 0; i < nqfm; i++)
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { g_qfam = i; break; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = g_qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VKCK(vkCreateDevice(g_pdev, &dci, nullptr, &g_dev));
    vkGetDeviceQueue(g_dev, g_qfam, 0, &g_queue);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = g_qfam;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool;
    VKCK(vkCreateCommandPool(g_dev, &pci, nullptr, &pool));

    // 7 个 buffer：img0, img1, flow0, flow1, mask, resid, out
    Buf bImg0 = makeBuf((VkDeviceSize)MN * 3 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    Buf bImg1 = makeBuf((VkDeviceSize)MN * 3 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    Buf bFlow0 = makeBuf((VkDeviceSize)MN * 2 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    Buf bFlow1 = makeBuf((VkDeviceSize)MN * 2 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    Buf bMask = makeBuf((VkDeviceSize)MN * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    Buf bResid = makeBuf((VkDeviceSize)MN * 3 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    Buf bOut = makeBuf((VkDeviceSize)MN * 3 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // 反量化填入
    float mean = 0;
    for (size_t i = 0; i < MN * 3; i++) mean += img0[i] + img1[i];
    mean /= (float)(MN * 6);

    float* pImg0 = (float*)bImg0.map;
    float* pImg1 = (float*)bImg1.map;
    for (size_t i = 0; i < MN * 3; i++) { pImg0[i] = img0[i] - mean; pImg1[i] = img1[i] - mean; }

    float* pF0 = (float*)bFlow0.map;
    float* pF1 = (float*)bFlow1.map;
    float* pM = (float*)bMask.map;
    float* pR = (float*)bResid.map;
    for (size_t i = 0; i < MN * 2; i++) {
        pF0[i] = ((float)f0[i] + (float)qo[3]) * qs[3];
        pF1[i] = ((float)f1[i] + (float)qo[4]) * qs[4];
    }
    for (size_t i = 0; i < MN; i++) pM[i] = (float)mk[i] * qs[5];
    for (size_t i = 0; i < MN * 3; i++) pR[i] = ((float)rs[i] + (float)qo[6]) * qs[6];

    // 描述符
    VkDescriptorSetLayoutBinding binds[7];
    for (int i = 0; i < 7; i++) {
        binds[i] = {};
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 7; dli.pBindings = binds;
    VkDescriptorSetLayout dsl;
    VKCK(vkCreateDescriptorSetLayout(g_dev, &dli, nullptr, &dsl));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.size = 12;  // float mean + int W + int H
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1; pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl;
    VKCK(vkCreatePipelineLayout(g_dev, &pli, nullptr, &pl));

    std::vector<char> spv = readFile(spvPath);
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = spv.size();
    smi.pCode = (const uint32_t*)spv.data();
    VkShaderModule sm;
    VKCK(vkCreateShaderModule(g_dev, &smi, nullptr, &sm));

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = pl;
    VkPipeline pipe;
    VKCK(vkCreateComputePipelines(g_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dp;
    VKCK(vkCreateDescriptorPool(g_dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds;
    VKCK(vkAllocateDescriptorSets(g_dev, &dsai, &ds));

    VkDescriptorBufferInfo bi[7] = {
        {bImg0.buf, 0, VK_WHOLE_SIZE}, {bImg1.buf, 0, VK_WHOLE_SIZE},
        {bFlow0.buf, 0, VK_WHOLE_SIZE}, {bFlow1.buf, 0, VK_WHOLE_SIZE},
        {bMask.buf, 0, VK_WHOLE_SIZE}, {bResid.buf, 0, VK_WHOLE_SIZE},
        {bOut.buf, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet wds[7];
    for (int i = 0; i < 7; i++) {
        wds[i] = {};
        wds[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[i].dstSet = ds; wds[i].dstBinding = i;
        wds[i].descriptorCount = 1;
        wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(g_dev, 7, wds, 0, nullptr);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb;
    VKCK(vkAllocateCommandBuffers(g_dev, &cbai, &cb));

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VKCK(vkCreateFence(g_dev, &fci, nullptr, &fence));

    struct {
        float mean;
        int32_t W;
        int32_t H;
    } pc = { mean, MW, MH };

    // 预热
    for (int w = 0; w < 5; w++) {
        VKCK(vkResetFences(g_dev, 1, &fence));
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKCK(vkBeginCommandBuffer(cb, &cbbi));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(cb, (MW + 7) / 8, (MH + 7) / 8, 1);
        VKCK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VKCK(vkQueueSubmit(g_queue, 1, &si, fence));
        VKCK(vkWaitForFences(g_dev, 1, &fence, VK_TRUE, UINT64_MAX));
    }

    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; i++) {
        double t0 = now_ms();
        VKCK(vkResetFences(g_dev, 1, &fence));
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKCK(vkBeginCommandBuffer(cb, &cbbi));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(cb, (MW + 7) / 8, (MH + 7) / 8, 1);
        VKCK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VKCK(vkQueueSubmit(g_queue, 1, &si, fence));
        VKCK(vkWaitForFences(g_dev, 1, &fence, VK_TRUE, UINT64_MAX));
        double t1 = now_ms();
        samples.push_back(t1 - t0);
    }

    std::sort(samples.begin(), samples.end());
    auto pct = [&](double p) { return samples[(size_t)(p * (samples.size() - 1))]; };
    double sum = 0;
    for (double s : samples) sum += s;

    printf("warp %dx%d (SSBO, 同 gamescope 逻辑), N=%zu\n", MW, MH, samples.size());
    printf("  min %.3f  p50 %.3f  p90 %.3f  p99 %.3f  max %.3f  mean %.3f ms\n",
           samples.front(), pct(0.5), pct(0.9), pct(0.99), samples.back(), sum / samples.size());
    printf("  60Hz 预算占用: p99 %.1f%%\n", pct(0.99) / 16.667 * 100.0);
    printf("  推算 1920x993 等价成本: p99 %.2f ms（像素数 x%.1f）\n",
           pct(0.99) * (1920.0 * 993.0) / (MW * (double)MH),
           (1920.0 * 993.0) / (MW * (double)MH));

    // 输出一张图供肉眼核对
    {
        FILE* f = fopen("/tmp/warp_bench_out.raw", "wb");
        if (f) {
            fwrite(bOut.map, sizeof(float), MN * 3, f);
            fclose(f);
        }
    }

    return 0;
}
