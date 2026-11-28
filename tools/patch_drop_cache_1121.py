# 2026-11-21 ("märker att den inte tömmer cache efteråt, men vi har väl redan den funktionen för Flux Image?"):
# FLUX reads its weights unbuffered (flux_stream.cpp, FILE_FLAG_NO_BUFFERING) so they never fill Windows' file cache;
# Z-Image's engines read through it, and zimage-make (what the PulseX Z-Image window runs) never let go of it - only the
# old zimage.ps1 path did (zimage.exe --drop-cache). Now zimage-make drops the model files it read once the picture is
# saved: opening a file with FILE_FLAG_NO_BUFFERING makes the cache manager purge its cached pages (no administrator
# needed). zimage.json defaults.drop_cache: false keeps them. LF file. Run once.
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "zimage_make.cpp"
s = p.read_text(encoding="utf-8")
assert "drop_model_cache" not in s, "already patched"


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:60])
    s = s.replace(old, new)


rep('#include "pulsex_make_util.hpp"\n', '#include "pulsex_make_util.hpp"\n#include <psapi.h>\n')
rep("template <typename T> static void write_bin(",
    """// 11-21 ("den tömmer inte cache efteråt"): FLUX reads its weights unbuffered, Z-Image's engines through Windows'
// file cache - so after a picture its models stayed as "Cached" in Task Manager. Opening a file with
// FILE_FLAG_NO_BUFFERING makes the cache manager purge that file's cached pages (zimage.exe --drop-cache does the same;
// no administrator needed). SystemCache = the standby list + the system working set, measured before and after.
static long long system_cache_mb() {
    PERFORMANCE_INFORMATION pi = { sizeof(pi) };
    if (!K32GetPerformanceInfo(&pi, sizeof(pi))) return -1;
    return (long long) pi.SystemCache * (long long) pi.PageSize / (1024 * 1024);
}

static void drop_model_cache(const std::vector<std::string> & files) {
    const long long before = system_cache_mb();
    int n = 0;
    for (const std::string & f : files) {
        if (f.empty()) continue;
        const HANDLE h = CreateFileW(wide(f).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                     nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
        if (h == INVALID_HANDLE_VALUE) continue;
        CloseHandle(h);
        n++;
    }
    const long long after = system_cache_mb();
    printf("cache: let go of %d model files, %lld MB\\n", n, (before >= 0 && after >= 0) ? before - after : -1LL);
}

template <typename T> static void write_bin(""")
rep('    if (keep) printf("work folder kept: %s\\n", wd.c_str());\n    else {',
    '    if (json_raw(defs, "drop_cache") != "false")         // 11-21: let the models go from the file cache (above)\n'
    '        drop_model_cache({ dit, enc, dit.substr(0, dit.rfind(\'.\')) + ".hexpack", vctx, taef1_w, sr });\n'
    '    if (keep) printf("work folder kept: %s\\n", wd.c_str());\n    else {')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched", p)
