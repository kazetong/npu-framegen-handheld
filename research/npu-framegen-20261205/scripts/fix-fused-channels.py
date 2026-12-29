"""修融合帧通道序：按交换链 BGRA 序交换 R/B；dump 改为最终上屏内容。"""
import io

p = "/tmp/fglayer-release/VkLayer_framegen.cpp"
s = io.open(p, encoding="utf-8", errors="surrogateescape").read()

old = '''						if ( s_wbMap != nullptr )
						{
							++s_nWbOk;
							s_bFusedNeedsUpload = false;
							fg_dump( "fused", pMap, (size_t)uNeed );
							memcpy( s_wbMap, pMap, (size_t)uNeed );'''
assert old in s, "wb upload block"
new = '''						if ( s_wbMap != nullptr )
						{
							++s_nWbOk;
							s_bFusedNeedsUpload = false;
							// 通道序修正：sidecar 的融合输出是 RGB 序，而交换链是 BGRA
							// （s_bBgra=1，DXVK 常见）时必须交换 R/B，否则画面偏色（发黄/发蓝）。
							if ( s_bBgra )
							{
								const uint8_t *sp = (const uint8_t *)pMap;
								uint8_t *dp = (uint8_t *)s_wbMap;
								const uint32_t nPx = (uint32_t)( s_Present.width * s_Present.height );
								for ( uint32_t i = 0; i < nPx; i++ )
								{
									dp[ 0 ] = sp[ 2 ];
									dp[ 1 ] = sp[ 1 ];
									dp[ 2 ] = sp[ 0 ];
									dp[ 3 ] = sp[ 3 ];
									sp += 4; dp += 4;
								}
							}
							else
							{
								memcpy( s_wbMap, pMap, (size_t)uNeed );
							}
							// dump 最终要上屏的内容（已按交换链序）
							fg_dump( "fused", s_wbMap, (size_t)uNeed );'''
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8", errors="surrogateescape", newline="\n").write(s)
print("channel order fix applied")
