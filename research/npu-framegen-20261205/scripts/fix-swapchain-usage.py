"""修抓帧全黑：swapchain 创建时追加 TRANSFER_SRC/DST usage（否则 blit/copy 读图非法）。"""
import io

p = "/tmp/fglayer-release/VkLayer_framegen.cpp"
s = io.open(p, encoding="utf-8", errors="surrogateescape").read()

old = '''		VkResult res = dispatch.CreateSwapchainKHR( device, pCreateInfo, pAllocator, pSwapchain );'''
new = '''		// 修复：游戏创建 swapchain 时通常只申请 COLOR_ATTACHMENT，没有 TRANSFER_SRC/DST。
		// 我们后续要 blit/copy 读这张图（抓帧）以及写回（fused），必须自己把 usage 加上，
		// 否则这些操作是未定义行为（实测抓出来的画面全黑）。
		VkSwapchainCreateInfoKHR created = *pCreateInfo;
		created.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
		VkResult res = dispatch.CreateSwapchainKHR( device, &created, pAllocator, pSwapchain );'''
assert old in s, "swapchain create call"
s = s.replace(old, new, 1)

io.open(p, "w", encoding="utf-8", errors="surrogateescape", newline="\n").write(s)
print("swapchain usage fix applied")
