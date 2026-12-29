"""修：swapchain 格式变化时重建常驻纹理（否则通道错位 → 画面发黄）。"""
import io
import re

p = "/tmp/fglayer-release/VkLayer_framegen.cpp"
s = io.open(p, encoding="utf-8", errors="surrogateescape").read()

# 1) 在 PresentState 结构里记录格式。找 bReady 字段定义
old_field = "	bool             bFusedReady = false;"
assert old_field in s, "bFusedReady field"
s = s.replace(old_field, old_field + "\n\tVkFormat         vkFormat = VK_FORMAT_UNDEFINED;   // 常驻纹理当前格式", 1)

# 2) EnsurePresentImage 开头：格式变化则销毁旧资源重建
old_head = '''	if ( s_Present.bReady )
		return true;'''
assert old_head in s, "bReady early return"
new_head = '''	if ( s_Present.bReady && s_Present.vkFormat == format )
		return true;
	if ( s_Present.bReady && s_Present.vkFormat != format )
	{
		// 游戏重建 swapchain 时可能换格式（例如 8bit RGBA ↔ BGRA / HDR）。
		// 常驻纹理若沿用旧格式，memcpy 进去的字节顺序就对不上 → 画面偏色（发黄）。
		static int s_nFmt = 0;
		if ( s_nFmt++ < 5 )
			fprintf( stderr, "[fglayer] swapchain format change %d -> %d, recreating textures\\n",
				(int)s_Present.vkFormat, (int)format );
		if ( s_Present.fusedImage != VK_NULL_HANDLE )
		{
			dispatch.DestroyImage( device, s_Present.fusedImage, nullptr );
			s_Present.fusedImage = VK_NULL_HANDLE;
		}
		if ( s_Present.image != VK_NULL_HANDLE )
		{
			dispatch.DestroyImage( device, s_Present.image, nullptr );
			s_Present.image = VK_NULL_HANDLE;
		}
		if ( s_Present.memory != VK_NULL_HANDLE )
		{
			dispatch.FreeMemory( device, s_Present.memory, nullptr );
			s_Present.memory = VK_NULL_HANDLE;
		}
		s_Present.bReady = false;
		s_Present.bFusedReady = false;
	}'''
s = s.replace(old_head, new_head, 1)

# 3) 创建成功后记录格式
old_ready = "	s_Present.bReady = true;"
assert old_ready in s, "bReady set"
s = s.replace(old_ready, "	s_Present.vkFormat = format;\n" + old_ready, 1)

io.open(p, "w", encoding="utf-8", errors="surrogateescape", newline="\n").write(s)
print("format-change rebuild added")
