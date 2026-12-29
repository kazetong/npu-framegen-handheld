"""抓帧缓冲也用"尝试到可映射"的内存类型（s_capBuf 与 s_fullBuf）。"""
import io

p = "/tmp/fglayer-release/VkLayer_framegen.cpp"
s = io.open(p, encoding="utf-8", errors="surrogateescape").read()
applied = []

# 1) s_capBuf
old = '''				if ( dispatch.CreateBuffer( device, &bci, nullptr, &s_capBuf ) == VK_SUCCESS )
				{
					VkMemoryRequirements mr{};
					dispatch.GetBufferMemoryRequirements( device, s_capBuf, &mr );
					VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
					mai.allocationSize = mr.size;
					uint32_t mt = 0;
					for ( uint32_t i = 0; i < 32; i++ )
						if ( mr.memoryTypeBits & ( 1u << i ) ) { mt = i; break; }
					mai.memoryTypeIndex = mt;
					if ( dispatch.AllocateMemory( device, &mai, nullptr, &s_capMem ) == VK_SUCCESS )
					{
						dispatch.BindBufferMemory( device, s_capBuf, s_capMem, 0 );
						dispatch.MapMemory( device, s_capMem, 0, VK_WHOLE_SIZE, 0, &s_capMap );
					}
				}'''
new = '''				if ( dispatch.CreateBuffer( device, &bci, nullptr, &s_capBuf ) == VK_SUCCESS )
				{
					VkMemoryRequirements mr{};
					dispatch.GetBufferMemoryRequirements( device, s_capBuf, &mr );
					// 尝试所有内存类型直到成功映射：只取第一个匹配类型可能拿到
					// 不可映射的 DEVICE_LOCAL → 抓帧读到空数据（画面全黑/不更新）。
					for ( uint32_t i = 0; i < 32 && s_capMap == nullptr; i++ )
					{
						if ( ( mr.memoryTypeBits & ( 1u << i ) ) == 0 )
							continue;
						VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
						mai.allocationSize = mr.size;
						mai.memoryTypeIndex = i;
						VkDeviceMemory mem = VK_NULL_HANDLE;
						if ( dispatch.AllocateMemory( device, &mai, nullptr, &mem ) != VK_SUCCESS )
							continue;
						void *pMapBuf = nullptr;
						if ( dispatch.MapMemory( device, mem, 0, VK_WHOLE_SIZE, 0, &pMapBuf ) == VK_SUCCESS
						     && pMapBuf != nullptr
						     && dispatch.BindBufferMemory( device, s_capBuf, mem, 0 ) == VK_SUCCESS )
						{
							s_capMem = mem;
							s_capMap = pMapBuf;
						}
						else
						{
							dispatch.FreeMemory( device, mem, nullptr );
						}
					}
				}'''
assert old in s, "capbuf block"
s = s.replace(old, new, 1)
applied.append("capbuf")

# 2) s_fullBuf（去掉 s_MemProps 依赖）
old2 = '''					VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
					mai.allocationSize = mr.size;
					uint32_t mt = UINT32_MAX;
					bool bCoherent = false;
					for ( uint32_t i = 0; i < 32; i++ )
					{
						if ( ( mr.memoryTypeBits & ( 1u << i ) ) == 0 )
							continue;
						VkMemoryPropertyFlags f = s_MemProps.memoryTypes[ i ].propertyFlags;
						if ( ( f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT ) == 0 )
							continue;
						mt = i;
						bCoherent = ( f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT ) != 0;
						if ( bCoherent ) break;
					}
					if ( mt == UINT32_MAX ) mt = 0;
					mai.memoryTypeIndex = mt;
					if ( dispatch.AllocateMemory( device, &mai, nullptr, &s_fullMem ) == VK_SUCCESS )
					{
						dispatch.BindBufferMemory( device, s_fullBuf, s_fullMem, 0 );
						if ( dispatch.MapMemory( device, s_fullMem, 0, VK_WHOLE_SIZE, 0, &s_fullMap ) != VK_SUCCESS )
							s_fullMap = nullptr;
					}'''
new2 = '''					for ( uint32_t i = 0; i < 32 && s_fullMap == nullptr; i++ )
					{
						if ( ( mr.memoryTypeBits & ( 1u << i ) ) == 0 )
							continue;
						VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
						mai.allocationSize = mr.size;
						mai.memoryTypeIndex = i;
						VkDeviceMemory mem = VK_NULL_HANDLE;
						if ( dispatch.AllocateMemory( device, &mai, nullptr, &mem ) != VK_SUCCESS )
							continue;
						void *pMapBuf = nullptr;
						if ( dispatch.MapMemory( device, mem, 0, VK_WHOLE_SIZE, 0, &pMapBuf ) == VK_SUCCESS
						     && pMapBuf != nullptr
						     && dispatch.BindBufferMemory( device, s_fullBuf, mem, 0 ) == VK_SUCCESS )
						{
							s_fullMem = mem;
							s_fullMap = pMapBuf;
						}
						else
						{
							dispatch.FreeMemory( device, mem, nullptr );
						}
					}'''
assert old2 in s, "fullbuf block"
s = s.replace(old2, new2, 1)
applied.append("fullbuf")

io.open(p, "w", encoding="utf-8", errors="surrogateescape", newline="\n").write(s)
print("applied:", applied)
