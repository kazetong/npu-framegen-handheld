#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <fstream>
#define CK(x) do{VkResult r=(x);if(r!=VK_SUCCESS){printf("FAIL %s %d line %d\n",#x,(int)r,__LINE__);return 1;}}while(0)
static std::vector<char> rf(const char*p){std::ifstream f(p,std::ios::binary|std::ios::ate);size_t n=f.tellg();std::vector<char>v(n);f.seekg(0);f.read(v.data(),n);return v;}
int main(int argc,char**argv){
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};ai.apiVersion=VK_API_VERSION_1_1;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ici.pApplicationInfo=&ai;
  VkInstance inst;CK(vkCreateInstance(&ici,nullptr,&inst));
  uint32_t n=0;vkEnumeratePhysicalDevices(inst,&n,nullptr);std::vector<VkPhysicalDevice>pds(n);vkEnumeratePhysicalDevices(inst,&n,pds.data());
  VkPhysicalDevice pd=pds[0];
  VkPhysicalDeviceProperties pp;vkGetPhysicalDeviceProperties(pd,&pp);printf("dev %s\n",pp.deviceName);
  uint32_t nq;vkGetPhysicalDeviceQueueFamilyProperties(pd,&nq,nullptr);std::vector<VkQueueFamilyProperties>qs(nq);vkGetPhysicalDeviceQueueFamilyProperties(pd,&nq,qs.data());
  uint32_t qf=0;for(uint32_t i=0;i<nq;i++)if(qs[i].queueFlags&VK_QUEUE_COMPUTE_BIT){qf=i;break;}
  float pr=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=qf;qi.queueCount=1;qi.pQueuePriorities=&pr;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};dci.queueCreateInfoCount=1;dci.pQueueCreateInfos=&qi;
  VkDevice dev;CK(vkCreateDevice(pd,&dci,nullptr,&dev));
  VkQueue q;vkGetDeviceQueue(dev,qf,0,&q);
  // buffer
  VkDeviceSize bs=416*240*4;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bci.size=bs;bci.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  VkBuffer buf;CK(vkCreateBuffer(dev,&bci,nullptr,&buf));
  VkMemoryRequirements mr;vkGetBufferMemoryRequirements(dev,buf,&mr);
  VkPhysicalDeviceMemoryProperties mp;vkGetPhysicalDeviceMemoryProperties(pd,&mp);
  uint32_t mt=0;for(uint32_t i=0;i<mp.memoryTypeCount;i++)if((mr.memoryTypeBits&(1u<<i))&&(mp.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)){mt=i;break;}
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};mai.allocationSize=mr.size;mai.memoryTypeIndex=mt;
  VkDeviceMemory mem;CK(vkAllocateMemory(dev,&mai,nullptr,&mem));CK(vkBindBufferMemory(dev,buf,mem,0));
  void* map;CK(vkMapMemory(dev,mem,0,VK_WHOLE_SIZE,0,&map));memset(map,0,bs);
  // desc
  VkDescriptorSetLayoutBinding bl{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
  VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};dli.bindingCount=1;dli.pBindings=&bl;
  VkDescriptorSetLayout dsl;CK(vkCreateDescriptorSetLayout(dev,&dli,nullptr,&dsl));
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pli.setLayoutCount=1;pli.pSetLayouts=&dsl;
  VkPipelineLayout pl;CK(vkCreatePipelineLayout(dev,&pli,nullptr,&pl));
  auto spv=rf(argv[1]);
  VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};smi.codeSize=spv.size();smi.pCode=(const uint32_t*)spv.data();
  VkShaderModule sm;CK(vkCreateShaderModule(dev,&smi,nullptr,&sm));
  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpi.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};cpi.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;cpi.stage.module=sm;cpi.stage.pName="main";
  cpi.layout=pl;VkPipeline pipe;CK(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&cpi,nullptr,&pipe));
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1};
  VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dpi.maxSets=1;dpi.poolSizeCount=1;dpi.pPoolSizes=&ps;
  VkDescriptorPool dp;CK(vkCreateDescriptorPool(dev,&dpi,nullptr,&dp));
  VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};dsa.descriptorPool=dp;dsa.descriptorSetCount=1;dsa.pSetLayouts=&dsl;
  VkDescriptorSet ds;CK(vkAllocateDescriptorSets(dev,&dsa,&ds));
  VkDescriptorBufferInfo dbi{buf,0,VK_WHOLE_SIZE};
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};w.dstSet=ds;w.dstBinding=0;w.descriptorCount=1;w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w.pBufferInfo=&dbi;
  vkUpdateDescriptorSets(dev,1,&w,0,nullptr);
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pci.queueFamilyIndex=qf;
  VkCommandPool pool;CK(vkCreateCommandPool(dev,&pci,nullptr,&pool));
  VkCommandBuffer cb;VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};cbi.commandPool=pool;cbi.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;cbi.commandBufferCount=1;
  CK(vkAllocateCommandBuffers(dev,&cbi,&cb));
  VkCommandBufferBeginInfo cbb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};cbb.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cb,&cbb);
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
  vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);
  vkCmdDispatch(cb,52,30,1);
  vkEndCommandBuffer(cb);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cb;
  CK(vkQueueSubmit(q,1,&si,VK_NULL_HANDLE));CK(vkQueueWaitIdle(q));
  float* f=(float*)map;
  printf("buf[0]=%f buf[1]=%f buf[100]=%f\n",f[0],f[1],f[100]);
  return 0;
}
