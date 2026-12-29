"""修 sidecar 卡死：层每帧排空所有待读回复（原来只读 1 个，回复堆积把 socket 塞满）。"""
import io

p = "/tmp/fglayer-release/VkLayer_framegen.cpp"
s = io.open(p, encoding="utf-8", errors="surrogateescape").read()

# 1) 原函数改名 ReceiveFusedOnce
old_sig = '''static void ReceiveFused( void )
{
	if ( s_nSock < 0 || !s_Present.bReady || s_Present.fusedImage == VK_NULL_HANDLE )'''
assert old_sig in s, "ReceiveFused definition"
s = s.replace(old_sig, '''static void ReceiveFusedOnce( void )
{
	if ( s_nSock < 0 || !s_Present.bReady || s_Present.fusedImage == VK_NULL_HANDLE )''', 1)

# 2) 在改名后的函数之后插入新的 ReceiveFused（排空循环）
marker = '''// 在 present 前把 swapchain image 拷进常驻纹理
void OnPresent('''
assert marker in s, "OnPresent marker"
new_fn = '''// 每帧排空所有待读回复：sidecar 的回复（每个 5 个 fd）如果堆积，
// 会把 unix socket 缓冲塞满，sidecar 阻塞在 sendmsg 上 → 整个 sidecar 卡死
// （实测表现为看门狗每 40 秒重启一次）。这里循环读到无数据为止，只保留最新融合帧。
static void ReceiveFused( void )
{
	for ( int nIter = 0; nIter < 32; nIter++ )
	{
		if ( s_nSock < 0 )
			return;
		struct pollfd pfd{ s_nSock, POLLIN, 0 };
		if ( poll( &pfd, 1, 0 ) <= 0 )
			return;
		const int nSockBefore = s_nSock;
		ReceiveFusedOnce();
		if ( s_nSock != nSockBefore )
			return;   // 连接已断开
	}
}

''' + marker
s = s.replace(marker, new_fn, 1)

io.open(p, "w", encoding="utf-8", errors="surrogateescape", newline="\n").write(s)
print("drain loop added")
