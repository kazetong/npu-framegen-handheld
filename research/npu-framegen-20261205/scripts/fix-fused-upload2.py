"""修融合帧上传（只做关键三步：内存类型尝试映射 + 写回计数 + 全局变量）。"""
import io

p = "/tmp/fglayer-release/VkLayer_framegen.cpp"
s = io.open(p, encoding="utf-8", errors="surrogateescape").read()
applied = []

# 1) staging buffer：尝试所有内存类型直到可 map
old = '''							if ( dd.CreateBuffer( device, &bci, nullptr, &s_wbBuf ) == VK_SUCCESS )
							{
								VkMemoryRequirements mr{};
								dd.GetBufferMemoryRequirements( device, s_wbBuf, &mr );
								VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
								mai.allocationSize = mr.size;
								for ( uint32_t i = 0; i < 32; i++ )
									if ( mr.memoryTypeBits & ( 1u << i ) ) { mai.memoryTypeIndex = i; break; }
								if ( dd.AllocateMemory( device, &mai, nullptr, &s_wbMem ) == VK_SUCCESS
								     && dd.BindBufferMemory( device, s_wbBuf, s_wbMem, 0 ) == VK_SUCCESS )
									dd.MapMemory( device, s_wbMem, 0, VK_WHOLE_SIZE, 0, &s_wbMap );
							}'''
new = '''							if ( dd.CreateBuffer( device, &bci, nullptr, &s_wbBuf ) == VK_SUCCESS )
							{
								VkMemoryRequirements mr{};
								dd.GetBufferMemoryRequirements( device, s_wbBuf, &mr );
								// 必须拿到 HOST_VISIBLE 且可 Map 的内存。之前只取第一个匹配
								// 类型，可能拿到不可映射的 DEVICE_LOCAL，导致 s_wbMap 恒为 null
								// → 融合帧从未上传 → extra present 一直显示旧帧（发黄/重复帧）。
								for ( uint32_t i = 0; i < 32 && s_wbMap == nullptr; i++ )
								{
									if ( ( mr.memoryTypeBits & ( 1u << i ) ) == 0 )
										continue;
									VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
									mai.allocationSize = mr.size;
									mai.memoryTypeIndex = i;
									VkDeviceMemory mem = VK_NULL_HANDLE;
									if ( dd.AllocateMemory( device, &mai, nullptr, &mem ) != VK_SUCCESS )
										continue;
									void *pMapBuf = nullptr;
									if ( dd.MapMemory( device, mem, 0, VK_WHOLE_SIZE, 0, &pMapBuf ) == VK_SUCCESS
									     && pMapBuf != nullptr
									     && dd.BindBufferMemory( device, s_wbBuf, mem, 0 ) == VK_SUCCESS )
									{
										s_wbMem = mem;
										s_wbMap = pMapBuf;
									}
									else
									{
										dd.FreeMemory( device, mem, nullptr );
									}
								}
							}'''
assert old in s, "staging block"
s = s.replace(old, new, 1)
applied.append("staging-map")

# 2) 写回计数
old2 = '''						if ( s_wbMap != nullptr )
						{
							fg_dump( "fused", pMap, (size_t)uNeed );'''
new2 = '''						if ( s_wbMap == nullptr )
							++s_nWbFail;
						if ( s_wbMap != nullptr )
						{
							++s_nWbOk;
							fg_dump( "fused", pMap, (size_t)uNeed );'''
assert old2 in s, "wb dump block"
s = s.replace(old2, new2, 1)
applied.append("wb-counters")

# 3) 全局计数变量
anchor = "static uint32_t s_nFusedStale = 0;"
assert anchor in s, "global anchor"
s = s.replace(anchor, anchor + '''
static uint64_t s_nWbOk = 0;
static uint64_t s_nWbFail = 0;''', 1)
applied.append("wb-globals")

io.open(p, "w", encoding="utf-8", errors="surrogateescape", newline="\n").write(s)
print("applied:", applied)
