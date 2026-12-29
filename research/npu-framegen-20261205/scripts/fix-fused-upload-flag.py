"""修：融合帧到达时独立标记"需要上传"，不再依赖 bFusedReady（后者会被 ExtraPresent 消费）。"""
import io

p = "/tmp/fglayer-release/VkLayer_framegen.cpp"
s = io.open(p, encoding="utf-8", errors="surrogateescape").read()
applied = []

# 1) 全局标志
anchor = "static uint64_t s_nWbFail = 0;"
assert anchor in s, "wb globals"
s = s.replace(anchor, anchor + "\nstatic bool s_bFusedNeedsUpload = false;", 1)
applied.append("flag")

# 2) ReceiveFused 收到融合帧时置位
old = '''		s_Present.fusedFd = keepFd;
		s_Present.bFusedReady = true;
		s_uFusedSeq = rep.seq;'''
assert old in s, "fused store"
s = s.replace(old, old + "\n\t\ts_bFusedNeedsUpload = true;", 1)
applied.append("set-flag")

# 3) 写回条件改为：有新融合帧待上传 或 bFusedReady
old2 = '''		if ( s_Present.bFusedReady && s_Present.fusedFd >= 0 )
		{
			static const bool s_bWriteBack = getenv( "FG_NO_WRITEBACK" ) == nullptr;'''
assert old2 in s, "writeback condition"
new2 = '''		if ( ( s_Present.bFusedReady || s_bFusedNeedsUpload ) && s_Present.fusedFd >= 0 )
		{
			static const bool s_bWriteBack = getenv( "FG_NO_WRITEBACK" ) == nullptr;'''
s = s.replace(old2, new2, 1)
applied.append("cond")

# 4) 上传成功后清除标记
old3 = '''						if ( s_wbMap != nullptr )
						{
							++s_nWbOk;
							fg_dump( "fused", pMap, (size_t)uNeed );'''
assert old3 in s, "wb ok block"
new3 = '''						if ( s_wbMap != nullptr )
						{
							++s_nWbOk;
							s_bFusedNeedsUpload = false;
							fg_dump( "fused", pMap, (size_t)uNeed );'''
s = s.replace(old3, new3, 1)
applied.append("clear")

io.open(p, "w", encoding="utf-8", errors="surrogateescape", newline="\n").write(s)
print("applied:", applied)
