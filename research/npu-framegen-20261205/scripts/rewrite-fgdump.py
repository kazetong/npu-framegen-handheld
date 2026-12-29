"""重写 fg_dump：每 tag 独立配额 + 可重复触发。"""
import io
import re

p = "/tmp/fglayer-release/VkLayer_framegen.cpp"
s = io.open(p, encoding="utf-8", errors="surrogateescape").read()

start = s.find("static void fg_dump( const char *pszTag, const void *pData, size_t uBytes )")
assert start > 0, "fg_dump not found"
# 找到函数体结束：从 start 起匹配第一个 "\n}\n"
end = s.find("\n}\n", start)
assert end > start, "fg_dump end not found"
end += len("\n}\n")

new_fn = '''static void fg_dump( const char *pszTag, const void *pData, size_t uBytes )
{
	static int s_nLimit = -2;
	if ( s_nLimit == -2 )
	{
		const char *psz = getenv( "FG_DUMP" );
		s_nLimit = psz ? atoi( psz ) : 0;
		if ( s_nLimit > 0 )
			mkdir( "/tmp/fgdump", 0777 );
	}
	static int s_nSkip = -1;
	if ( s_nSkip < 0 )
	{
		const char *ps = getenv( "FG_DUMP_SKIP" );
		s_nSkip = ps ? atoi( ps ) : 0;
	}
	if ( s_nLimit <= 0 || pData == nullptr || uBytes == 0 )
		return;
	if ( s_nSkip > 0 ) { --s_nSkip; return; }

	// 按需触发：存在 /tmp/fgdump-now 时才抓（方便在用户实际游玩时远程抓帧）。
	// 每个 tag 独立配额，抓满后删除触发文件并复位，可反复触发。
	static int s_nPerTag[ 4 ] = { 0, 0, 0, 0 };
	if ( access( "/tmp/fgdump-now", F_OK ) != 0 )
	{
		s_nPerTag[ 0 ] = s_nPerTag[ 1 ] = s_nPerTag[ 2 ] = s_nPerTag[ 3 ] = 0;
		return;
	}
	int tagIdx = 3;
	if ( strcmp( pszTag, "cap" ) == 0 ) tagIdx = 0;
	else if ( strcmp( pszTag, "full" ) == 0 ) tagIdx = 1;
	else if ( strcmp( pszTag, "fused" ) == 0 ) tagIdx = 2;
	const int nQuota = 3;
	if ( s_nPerTag[ tagIdx ] >= nQuota )
		return;
	const int nIdx = s_nPerTag[ tagIdx ]++;

	char szPath[ 160 ];
	snprintf( szPath, sizeof szPath, "/tmp/fgdump/%s_%02d.raw", pszTag, nIdx );
	FILE *f = fopen( szPath, "wb" );
	if ( f ) { fwrite( pData, 1, uBytes, f ); fclose( f ); }

	if ( s_nPerTag[ 0 ] >= nQuota && s_nPerTag[ 1 ] >= nQuota && s_nPerTag[ 2 ] >= nQuota )
		unlink( "/tmp/fgdump-now" );
	return;
}
'''
s = s[:start] + new_fn + s[end:]
io.open(p, "w", encoding="utf-8", errors="surrogateescape", newline="\n").write(s)
print("fg_dump rewritten")
