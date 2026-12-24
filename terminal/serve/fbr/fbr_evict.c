/* fbr_evict.c — R4 targeted eviction of CLEAN, UNMAPPED file cache, one file at a time (macOS).
 *
 * DEFAULT IS DRY-RUN. It changes memory state only with --execute, and refuses --execute without --lease.
 * Mechanism (XNU, see docs 01 §3): mmap(PROT_READ, MAP_SHARED) the file, msync(MS_INVALIDATE).
 *   kern_mman.c msync_nocancel -> VM_SYNC_INVALIDATE|VM_SYNC_SYNCHRONOUS -> vm_map_msync -> vm_object_sync(flush)
 *   -> memory_object_lock_page: wired pages untouched; clean pages MUST_FREE; dirty pages written first.
 *   Effect = the file's clean cached pages go to the free list. File contents never change.
 * Safety rules enforced here (the plan from fbr_plan.py already filtered; everything is re-checked):
 *   - never as root; never system paths; never a file mapped by any readable process or open for write;
 *   - file identity (dev, ino, size, mtime) must match the plan; files with modified pages are skipped;
 *   - stops at --budget-gib freed, at --max-seconds, on pressure level > 1, or on any new swapout.
 * Plan line (TSV): dev ino size mtime_ns planned_resident_bytes path
 * Usage: fbr_evict --plan plan.tsv --budget-gib N [--max-seconds S] [--receipt out.jsonl] [--execute --lease ID]
 */
#include <stdarg.h>
#include "fbr_common.h"
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

static FILE *R;
static void rj(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void rj(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); vfprintf(R, fmt, ap); va_end(ap); fflush(R);
}

static void jstr(const char *s) {
    fputc('"', R);
    for (; *s; s++) { unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { fputc('\\', R); fputc(c, R); } else if (c < 0x20) fprintf(R, "\\u%04x", c); else fputc(c, R); }
    fputc('"', R);
}

/* resident/modified pages of an open fd; if invalidate, msync(MS_INVALIDATE) each window first-measured */
static int pass(int fd, off_t size, uint64_t page, int invalidate, uint64_t *res, uint64_t *mod) {
    const off_t chunk = (off_t)1 << 30; *res = *mod = 0;
    char *vec = malloc((size_t)(chunk / (off_t)page) + 1); int rc = 0;
    for (off_t off = 0; off < size; off += chunk) {
        size_t len = (size_t)((size - off) < chunk ? (size - off) : chunk);
        void *m = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, off);
        if (m == MAP_FAILED) { rc = -1; break; }
        if (invalidate && msync(m, len, MS_INVALIDATE) != 0) { rc = -2; munmap(m, len); break; }
        if (mincore(m, len, vec) != 0) { rc = -3; munmap(m, len); break; }
        size_t np = (len + page - 1) / page;
        for (size_t i = 0; i < np; i++) { if (vec[i] & MINCORE_INCORE) (*res)++;
            if (vec[i] & (MINCORE_MODIFIED | MINCORE_MODIFIED_OTHER)) (*mod)++; }
        munmap(m, len);
    }
    free(vec); return rc;
}

int main(int argc, char **argv) {
    const char *plan = NULL, *lease = NULL, *receipt = NULL; double budget_gib = -1, max_s = 120; int execute = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--plan") && i + 1 < argc) plan = argv[++i];
        else if (!strcmp(argv[i], "--budget-gib") && i + 1 < argc) budget_gib = atof(argv[++i]);
        else if (!strcmp(argv[i], "--max-seconds") && i + 1 < argc) max_s = atof(argv[++i]);
        else if (!strcmp(argv[i], "--receipt") && i + 1 < argc) receipt = argv[++i];
        else if (!strcmp(argv[i], "--lease") && i + 1 < argc) lease = argv[++i];
        else if (!strcmp(argv[i], "--execute")) execute = 1;
        else { fprintf(stderr, "usage: %s --plan F --budget-gib N [--max-seconds S] [--receipt F] [--execute --lease ID]\n", argv[0]); return 2; }
    }
    if (!plan || budget_gib <= 0) { fprintf(stderr, "fbr_evict: --plan and --budget-gib are required\n"); return 2; }
    if (geteuid() == 0) { fprintf(stderr, "fbr_evict: refusing to run as root\n"); return 2; }
    if (execute && (!lease || !*lease)) { fprintf(stderr, "fbr_evict: --execute needs --lease (Director lease id)\n"); return 2; }
    R = receipt ? fopen(receipt, "a") : stdout; if (!R) { perror("receipt"); return 2; }
    FILE *P = fopen(plan, "r"); if (!P) { perror("plan"); return 2; }

    double t0 = fbr_now(); fbr_vm_t v0, v; fbr_read_vm(&v0);
    uint64_t page = v0.page ? v0.page : 16384, budget = (uint64_t)(budget_gib * 1073741824.0), freed = 0, would = 0;
    const char *mode = execute ? "EXECUTE" : "DRY_RUN", *stop = "PLAN_END";
    rj("{\"type\":\"evict_start\",\"mode\":\"%s\",\"lease\":", mode); jstr(lease ? lease : ""); rj(",\"budget_gib\":%.3f,\"pid\":%d}\n", budget_gib, getpid());
    fbr_print_vm_json(R, "evict_before", &v0);
    if (!v0.ok || v0.pressure != 1) { stop = "PRECHECK_PRESSURE_NOT_NORMAL_OR_UNKNOWN"; goto done; }

    fbr_uses_t U = {0}; fbr_scan_processes(&U, 30); double last_scan = fbr_now(); uint64_t since_scan = 0;
    char line[8192];
    while (fgets(line, sizeof line, P)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        if (fbr_now() - t0 > max_s) { stop = "MAX_SECONDS"; break; }
        if ((execute ? freed : would) >= budget) { stop = "BUDGET_REACHED"; break; }
        unsigned dev; unsigned long long ino, planned; long long size, mtime; char path[4096];
        line[strcspn(line, "\n")] = 0;
        if (sscanf(line, "%u\t%llu\t%lld\t%lld\t%llu\t%4095[^\n]", &dev, &ino, &size, &mtime, &planned, path) != 6) continue;
        const char *act = NULL;
        if (fbr_path_excluded(path) || fbr_path_private(path)) act = "SKIP_EXCLUDED_PATH";
        if (!act && (fbr_now() - last_scan > 15 || since_scan > ((uint64_t)4 << 30))) {
            free(U.v); memset(&U, 0, sizeof U); fbr_scan_processes(&U, 30); last_scan = fbr_now(); since_scan = 0;
        }
        if (!act) { long k = fbr_uses_find(&U, dev, ino);
            for (long j = k; j >= 0 && (size_t)j < U.n && U.v[j].dev == dev && U.v[j].ino == ino; j++) {
                if (U.v[j].mapped) { act = "SKIP_MAPPED_BY_PROCESS"; break; }
                if (U.v[j].write_open) { act = "SKIP_OPEN_FOR_WRITE"; break; } } }
        int fd = -1; struct stat st; uint64_t res0 = 0, mod0 = 0, res1 = 0, mod1 = 0; double tf = fbr_now();
        if (!act) { fd = fbr_open_timed(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 1500); if (fd < 0) act = "SKIP_OPEN_FAILED"; }
        if (!act && (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || (unsigned)st.st_dev != dev || st.st_ino != ino ||
                     st.st_size != size || (long long)st.st_mtimespec.tv_sec * 1000000000LL + st.st_mtimespec.tv_nsec != mtime))
            act = "SKIP_IDENTITY_CHANGED";
        if (!act && pass(fd, size, page, 0, &res0, &mod0) != 0) act = "SKIP_MEASURE_FAILED";
        if (!act && mod0) act = "SKIP_DIRTY_PAGES";
        if (!act && res0 == 0) act = "SKIP_NOT_RESIDENT";
        if (!act) {
            if (!execute) { act = "WOULD_INVALIDATE"; would += res0 * page; }
            else if (pass(fd, size, page, 1, &res1, &mod1) != 0) act = "INVALIDATE_FAILED";
            else { act = "INVALIDATED"; uint64_t d = res0 > res1 ? (res0 - res1) * page : 0; freed += d; since_scan += d; }
        }
        if (fd >= 0) close(fd);
        rj("{\"type\":\"file\",\"action\":\"%s\",\"path\":", act); jstr(path);
        rj(",\"resident_before\":%llu,\"resident_after\":%llu,\"freed_bytes\":%llu,\"ms\":%.1f}\n",
           (unsigned long long)(res0 * page), (unsigned long long)(res1 * page),
           (unsigned long long)(res0 > res1 && execute && !strcmp(act, "INVALIDATED") ? (res0 - res1) * page : 0),
           (fbr_now() - tf) * 1000);
        fbr_read_vm(&v);
        if (v.pressure != 1) { stop = "ABORT_PRESSURE"; break; }
        if (v.swapouts > v0.swapouts) { stop = "ABORT_NEW_SWAPOUT"; break; }
    }
done:
    fbr_read_vm(&v); fbr_print_vm_json(R, "evict_after", &v);
    double G = 1073741824.0;
    rj("{\"type\":\"evict_end\",\"mode\":\"%s\",\"stop\":\"%s\",\"freed_by_mincore_gib\":%.3f,\"would_free_gib\":%.3f,"
       "\"strict_free_delta_gib\":%.3f,\"swapouts_delta\":%lld,\"elapsed_s\":%.2f,"
       "\"note\":\"strict free delta is the only admission evidence; mincore freed bytes are per-file and may later be refilled\"}\n",
       mode, stop, freed / G, would / G, ((double)v.free - (double)v0.free) * page / G,
       (long long)v.swapouts - (long long)v0.swapouts, fbr_now() - t0);
    fclose(P); if (R != stdout) fclose(R);
    return strncmp(stop, "ABORT", 5) == 0 || strncmp(stop, "PRECHECK", 8) == 0 ? 3 : 0;
}
