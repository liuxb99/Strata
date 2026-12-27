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
 *   - stops at --budget-gib page-rounded requested span, at --max-seconds, on pressure level > 1, or on any new swapout.
 * Plan line (TSV): dev ino size mtime_ns planned_resident_bytes path
 * Usage: fbr_evict --plan plan.tsv --budget-gib N [--max-seconds S] [--receipt out.jsonl] [--execute --lease ID]
 */
#include <stdarg.h>
#include "fbr_common.h"
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "fbr_window.h"
#include <math.h>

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

/* resident/modified pages of an open fd */
static int pass(int fd, off_t size, uint64_t page, uint64_t *res, uint64_t *mod) {
    const off_t chunk = (off_t)1 << 30; *res = *mod = 0;
    char *vec = malloc((size_t)(chunk / (off_t)page) + 1); if (!vec) return -1; int rc = 0;
    for (off_t off = 0; off < size; off += chunk) {
        size_t len = (size_t)((size - off) < chunk ? (size - off) : chunk);
        void *m = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, off);
        if (m == MAP_FAILED) { rc = -1; break; }
        if (mincore(m, len, vec) != 0) { rc = -3; munmap(m, len); break; }
        size_t np = (len + page - 1) / page;
        for (size_t i = 0; i < np; i++) { if (vec[i] & MINCORE_INCORE) (*res)++;
            if (vec[i] & (MINCORE_MODIFIED | MINCORE_MODIFIED_OTHER)) (*mod)++; }
        munmap(m, len);
    }
    free(vec); return rc;
}

/* Only charge windows actually submitted to the kernel. Never infer available
 * physical memory from the requested amount or observed residency change. */
static const char *invalidate_bounded(int fd, off_t size, uint64_t page,
        uint64_t budget, uint64_t *requested, uint64_t *observed,
        double t0, double max_s, const fbr_vm_t *v0, const struct stat *original,
        const char **stop, fbr_uses_t *uses, double *last_scan, uint64_t *since_scan) {
    char *vec = malloc((size_t)(((uint64_t)1 << 30) / page) + 1);
    if (!vec) { *stop = "ABORT_MEASURE_ALLOC"; return "INVALIDATE_FAILED"; }
    const char *action = "SKIP_NOT_RESIDENT";
    for (off_t off = 0; off < size;) {
        fbr_vm_t v;
        fbr_read_vm(&v);
        if (!v.ok || v.pressure != 1) { *stop = "ABORT_PRESSURE"; break; }
        if (v.swapouts > v0->swapouts) { *stop = "ABORT_NEW_SWAPOUT"; break; }
        if (fbr_now() - t0 > max_s) { *stop = "MAX_SECONDS"; break; }
        if (*observed >= budget || *requested >= budget || budget - *requested < page) {
            *stop = "BUDGET_REACHED"; break;
        }
        if (fbr_now() - *last_scan > 15 || *since_scan >= ((uint64_t)4 << 30)) {
            free(uses->v); memset(uses, 0, sizeof *uses); fbr_scan_processes(uses, 30);
            *last_scan = fbr_now(); *since_scan = 0;
            long k = fbr_uses_find(uses, (unsigned)original->st_dev, original->st_ino);
            for (long j=k;j>=0 && (size_t)j<uses->n && uses->v[j].dev==(unsigned)original->st_dev && uses->v[j].ino==original->st_ino;j++) {
                if (uses->v[j].pid != getpid()) { *stop="ABORT_FILE_IN_USE"; goto finish; }
            }
            fbr_read_vm(&v);
            if (!v.ok || v.pressure != 1) { *stop="ABORT_PRESSURE"; break; }
            if (v.swapouts > v0->swapouts) { *stop="ABORT_NEW_SWAPOUT"; break; }
            if (fbr_now()-t0 > max_s) { *stop="MAX_SECONDS"; break; }
        }
        struct stat current;
        if (fstat(fd, &current) || current.st_dev != original->st_dev ||
            current.st_ino != original->st_ino || current.st_size != original->st_size ||
            current.st_mtimespec.tv_sec != original->st_mtimespec.tv_sec ||
            current.st_mtimespec.tv_nsec != original->st_mtimespec.tv_nsec) {
            *stop = "ABORT_IDENTITY_CHANGED"; break;
        }
        uint64_t remaining = budget - *requested;
        if (budget - *observed < remaining) remaining = budget - *observed;
        size_t len = (size_t)fbr_window_bytes((uint64_t)(size-off), remaining, page);
        if (!len) { *stop = "BUDGET_REACHED"; break; }
        void *m = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, off);
        if (m == MAP_FAILED) { *stop = "ABORT_MAP_FAILED"; break; }
        uint64_t np = (len + page - 1) / page, before = 0, after = 0;
        if (mincore(m, len, vec)) { munmap(m,len); *stop = "ABORT_MEASURE_FAILED"; break; }
        int dirty = 0;
        for (uint64_t i=0;i<np;i++) {
            if (vec[i] & MINCORE_INCORE) before++;
            if (vec[i] & (MINCORE_MODIFIED | MINCORE_MODIFIED_OTHER)) dirty=1;
        }
        if (dirty) { munmap(m,len); *stop="ABORT_DIRTY_PAGES"; break; }
        if (before) {
            *requested += fbr_window_charge(len,page);
            *since_scan += fbr_window_charge(len,page);
            if (msync(m,len,MS_INVALIDATE)) { munmap(m,len); *stop="ABORT_INVALIDATE_FAILED"; break; }
            action = "INVALIDATED";
            if (mincore(m,len,vec)) { munmap(m,len); *stop="ABORT_POST_MEASURE_FAILED"; break; }
            for (uint64_t i=0;i<np;i++) if (vec[i] & MINCORE_INCORE) after++;
            if (before>after) *observed += (before-after)*page;
        }
        munmap(m,len);
        off += (off_t)len;
    }
finish:
    free(vec);
    return action;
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
    if (!plan || !isfinite(budget_gib) || budget_gib <= 0 || budget_gib >= 17179869184.0 || !isfinite(max_s) || max_s <= 0) { fprintf(stderr, "fbr_evict: --plan and --budget-gib are required\n"); return 2; }
    if (geteuid() == 0) { fprintf(stderr, "fbr_evict: refusing to run as root\n"); return 2; }
    if (execute && (!lease || !*lease)) { fprintf(stderr, "fbr_evict: --execute needs --lease (Director lease id)\n"); return 2; }
    R = receipt ? fopen(receipt, "a") : stdout; if (!R) { perror("receipt"); return 2; }
    FILE *P = fopen(plan, "r"); if (!P) { perror("plan"); return 2; }

    double t0 = fbr_now(); fbr_vm_t v0, v; fbr_read_vm(&v0);
    uint64_t page = v0.page ? v0.page : 16384, budget = (uint64_t)(budget_gib * 1073741824.0), freed = 0, would = 0, requested = 0;
    const char *mode = execute ? "EXECUTE" : "DRY_RUN", *stop = "PLAN_END";
    rj("{\"type\":\"evict_start\",\"mode\":\"%s\",\"lease\":", mode); jstr(lease ? lease : ""); rj(",\"budget_gib\":%.3f,\"pid\":%d}\n", budget_gib, getpid());
    fbr_print_vm_json(R, "evict_before", &v0);
    if (!v0.ok || v0.pressure != 1) { stop = "PRECHECK_PRESSURE_NOT_NORMAL_OR_UNKNOWN"; goto done; }

    fbr_uses_t U = {0}; fbr_scan_processes(&U, 30); double last_scan = fbr_now(); uint64_t since_scan = 0;
    char line[8192];
    while (fgets(line, sizeof line, P)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        if (fbr_now() - t0 > max_s) { stop = "MAX_SECONDS"; break; }
        if (budget - (execute ? requested : would) < page) { stop = "BUDGET_REACHED"; break; }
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
                if (U.v[j].write_open) { act = "SKIP_OPEN_FOR_WRITE"; break; }
                if (U.v[j].pid != getpid()) { act = "SKIP_OPEN_FOR_READ"; break; } } }
        int fd = -1, after_valid = 0; struct stat st; uint64_t res0 = 0, mod0 = 0, res1 = 0, mod1 = 0, file_freed = 0, req_before = requested; double tf = fbr_now();
        if (!act) { fd = fbr_open_timed(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 1500); if (fd < 0) act = "SKIP_OPEN_FAILED"; }
        if (!act && (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || (unsigned)st.st_dev != dev || st.st_ino != ino ||
                     st.st_size != size || (long long)st.st_mtimespec.tv_sec * 1000000000LL + st.st_mtimespec.tv_nsec != mtime))
            act = "SKIP_IDENTITY_CHANGED";
        if (!act && pass(fd, size, page, &res0, &mod0) != 0) act = "SKIP_MEASURE_FAILED";
        if (!act && mod0) act = "SKIP_DIRTY_PAGES";
        if (!act && res0 == 0) act = "SKIP_NOT_RESIDENT";
        if (!act) {
            if (!execute) { act = "WOULD_INVALIDATE"; uint64_t rem = budget - would; rem -= rem % page; would += res0 * page < rem ? res0 * page : rem; }
            else {
                uint64_t previous = freed;
                act = invalidate_bounded(fd, size, page, budget, &requested, &freed, t0, max_s, &v0, &st, &stop, &U, &last_scan, &since_scan);
                file_freed = freed - previous;
                if (!strncmp(stop, "ABORT", 5)) { after_valid = 0; }
                else if (pass(fd, size, page, &res1, &mod1) != 0) { stop = "ABORT_POST_MEASURE_FAILED"; }
                else after_valid = 1;
            }
        }
        if (fd >= 0) close(fd);
        rj("{\"type\":\"file\",\"action\":\"%s\",\"path\":", act); jstr(path);
        rj(",\"resident_before\":%llu,\"resident_after\":", (unsigned long long)(res0 * page));
        if (after_valid) rj("%llu", (unsigned long long)(res1 * page)); else rj("null");
        rj(",\"freed_bytes\":%llu,\"requested_bytes\":%llu,\"ms\":%.1f}\n",
           (unsigned long long)file_freed,
           (unsigned long long)(requested - req_before),
           (fbr_now() - tf) * 1000);
                fbr_read_vm(&v);
        if (!v.ok || v.pressure != 1) { stop = "ABORT_PRESSURE"; break; }
        if (v.swapouts > v0.swapouts) { stop = "ABORT_NEW_SWAPOUT"; break; }
        if (strcmp(stop, "PLAN_END") != 0) break;
    }
done:
    fbr_read_vm(&v); fbr_print_vm_json(R, "evict_after", &v);
    double G = 1073741824.0;
    rj("{\"type\":\"evict_end\",\"mode\":\"%s\",\"stop\":\"%s\",\"freed_by_mincore_gib\":%.3f,\"would_free_gib\":%.3f,\"requested_bytes\":%llu,"
       "\"strict_free_delta_gib\":%.3f,\"swapouts_delta\":%lld,\"elapsed_s\":%.2f,"
       "\"note\":\"requested_bytes is the capped page-rounded request span; observed mincore loss and strict free delta are independent and may change\"}\n",
       mode, stop, freed / G, would / G, (unsigned long long)requested, ((double)v.free - (double)v0.free) * page / G,
       (long long)v.swapouts - (long long)v0.swapouts, fbr_now() - t0);
    fclose(P); if (R != stdout) fclose(R);
    return strncmp(stop, "ABORT", 5) == 0 || strncmp(stop, "PRECHECK", 8) == 0 ? 3 : 0;
}
