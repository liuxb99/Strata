/* fbr_census.c — R4 read-only census of file-backed (UBC) pages on macOS.
 *
 * What it does (no memory-state change):
 *   1. host VM counters (same sources as vm_stat; strict free = free - speculative).
 *   2. every readable process: vnode-backed regions (mapped files) and open files (write flag).
 *   3. per-file page-cache residency with mmap(PROT_READ, MAP_SHARED) + mincore(); never reads
 *      file data, never touches a page, munmaps immediately.
 *   4. prints one JSON line per file + summary lines. Classification is done by fbr_plan.py.
 *
 * Files examined = files mapped by any readable process  +  files named in --files-from (one path per line: files
 * learned earlier, Spotlight's large files)  +  files under each --scan DIR (walked in the order given, so the likely
 * places come first; every --skip-prefix is left out; the walks together stop after --walk-budget-s).
 * Usage: fbr_census [--scan DIR]... [--files-from FILE] [--skip-prefix P]... [--min-mib N] [--max-files N]
 *                   [--budget-s S] [--walk-budget-s S] [--max-walk-entries N (40000)] > census.jsonl
 * Build: clang -O2 -Wall -o fbr_census fbr_census.c   (macOS 13+; no root needed; do NOT run as root)
 */
#include "fbr_common.h"
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/mman.h>
#include <sys/stat.h>

typedef struct { char *path; uint32_t dev; uint64_t ino; } cand_t;
static cand_t *C; static size_t Cn, Ccap;
static void cand_push(const char *p, uint32_t dev, uint64_t ino) {
    if (Cn == Ccap) { Ccap = Ccap ? Ccap * 2 : 8192; C = realloc(C, Ccap * sizeof *C); if (!C) abort(); }
    C[Cn].path = strdup(p); C[Cn].dev = dev; C[Cn].ino = ino; Cn++;
}
static int cand_cmp(const void *a, const void *b) {
    const cand_t *x = a, *y = b;
    if (x->dev != y->dev) return x->dev < y->dev ? -1 : 1;
    if (x->ino != y->ino) return x->ino < y->ino ? -1 : 1;
    return 0;
}
static void json_str(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { fputc('\\', f); fputc(c, f); }
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
    fputc('"', f);
}


/* Directory walk with a time limit on every directory open (fts opens subdirectories itself, unbounded: on the Mac
 * Studio it blocked in ~/Movies/TV). Privacy-protected and other-device directories are never entered. */
static size_t walk_timeouts, walk_stopped;
static const char *skips[64]; static int nskip;
static double walk_budget = -1;
static int skipped_dir(const char *p) {
    char slash[MAXPATHLEN + 2];
    snprintf(slash, sizeof slash, "%s/", p);   /* a directory matches its own prefix ("~/Library/" skips ~/Library) */
    for (int i = 0; i < nskip; i++) if (strncmp(slash, skips[i], strlen(skips[i])) == 0) return 1;
    const char *b = strrchr(p, '/'); b = b ? b + 1 : p;
    /* trees of many small files: never a large cached file, slow to walk */
    static const char *names[] = { "node_modules", ".git", "__pycache__", ".Trash", ".npm", ".venv", "site-packages", NULL };
    for (int i = 0; names[i]; i++) if (!strcmp(b, names[i])) return 1;
    return 0;
}
/* Entries looked at by the walks, all together.  Each one costs a vnode: past kern.maxvnodes macOS recycles old vnodes
 * and a recycled vnode loses its file cache, so a large walk drops other files' cache (2026-12-23: ~810,000 lstat
 * calls over a home folder took a 2 GiB control file from 100 % to 0 % cached).  The walk stops well below the limit. */
static size_t walk_entries, walk_max_entries = 40000;
static int walk_over(double t0, double budget) {
    double lim = walk_budget >= 0 ? walk_budget : budget * 0.75;
    if (fbr_now() - t0 > lim || walk_entries >= walk_max_entries) { walk_stopped = 1; return 1; }
    return 0;
}
static void walk(const char *dir, dev_t root_dev, int depth, uint64_t min_bytes, size_t max_files, double t0, double budget) {
    if (depth > 16 || Cn >= max_files || walk_over(t0, budget)) return;
    if (fbr_path_private(dir) || fbr_path_excluded(dir) || skipped_dir(dir)) return;
    int fd = fbr_open_timed(dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC, 1500);
    if (fd < 0) { if (errno == ETIMEDOUT) walk_timeouts++; return; }
    DIR *d = fdopendir(fd);
    if (!d) { close(fd); return; }
    struct dirent *e;
    char path[MAXPATHLEN];
    while ((e = readdir(d)) && Cn < max_files && !walk_over(t0, budget)) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        if (snprintf(path, sizeof path, "%s/%s", dir, e->d_name) >= (int)sizeof path) continue;
        walk_entries++;
        struct stat st;
        if (fstatat(dirfd(d), e->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0 || st.st_dev != root_dev) continue;
        if (S_ISDIR(st.st_mode)) walk(path, root_dev, depth + 1, min_bytes, max_files, t0, budget);
        else if (S_ISREG(st.st_mode) && (uint64_t)st.st_size >= min_bytes && !fbr_path_excluded(path) && !fbr_path_private(path))
            cand_push(path, (uint32_t)st.st_dev, st.st_ino);
    }
    closedir(d);
}

/* Residency of one file. Returns 0 on success. Counts are in pages of the host page size. */
static int residency(const char *path, uint64_t page, off_t *size_out, uint64_t *res, uint64_t *mod,
                     uint64_t *refother, struct stat *st_out) {
    int fd = fbr_open_timed(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 1500);
    if (fd < 0) return errno == ETIMEDOUT ? -5 : -1;
    struct stat st; if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) { close(fd); return -2; }
    *st_out = st; *size_out = st.st_size; *res = *mod = *refother = 0;
    if (st.st_size == 0) { close(fd); return 0; }
    const off_t chunk = (off_t)1 << 30; /* map 1 GiB windows to bound VA use */
    char *vec = malloc((size_t)(chunk / (off_t)page) + 1);
    for (off_t off = 0; off < st.st_size; off += chunk) {
        size_t len = (size_t)((st.st_size - off) < chunk ? (st.st_size - off) : chunk);
        void *m = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, off);
        if (m == MAP_FAILED) { free(vec); close(fd); return -3; }
        size_t np = (len + page - 1) / page;
        if (mincore(m, len, vec) != 0) { munmap(m, len); free(vec); close(fd); return -4; }
        for (size_t i = 0; i < np; i++) {
            if (vec[i] & MINCORE_INCORE) (*res)++;
            if (vec[i] & (MINCORE_MODIFIED | MINCORE_MODIFIED_OTHER)) (*mod)++;
            if (vec[i] & MINCORE_REFERENCED_OTHER) (*refother)++;
        }
        munmap(m, len);
    }
    free(vec); close(fd); return 0;
}

int main(int argc, char **argv) {
    const char *scans[64]; int ns = 0; uint64_t min_bytes = 1 << 20; size_t max_files = 200000; double budget = 120;
    const char *files_from = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--scan") && i + 1 < argc && ns < 64) scans[ns++] = argv[++i];
        else if (!strcmp(argv[i], "--files-from") && i + 1 < argc) files_from = argv[++i];
        else if (!strcmp(argv[i], "--skip-prefix") && i + 1 < argc && nskip < 64) skips[nskip++] = argv[++i];
        else if (!strcmp(argv[i], "--walk-budget-s") && i + 1 < argc) walk_budget = atof(argv[++i]);
        else if (!strcmp(argv[i], "--max-walk-entries") && i + 1 < argc) walk_max_entries = strtoull(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "--min-mib") && i + 1 < argc) min_bytes = strtoull(argv[++i], 0, 10) << 20;
        else if (!strcmp(argv[i], "--max-files") && i + 1 < argc) max_files = strtoull(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "--budget-s") && i + 1 < argc) budget = atof(argv[++i]);
        else { fprintf(stderr, "usage: %s [--scan DIR]... [--files-from FILE] [--skip-prefix P]... [--min-mib N] [--max-files N] "
                           "[--budget-s S] [--walk-budget-s S]\n", argv[0]); return 2; }
    }
    if (geteuid() == 0) { fprintf(stderr, "fbr_census: refusing to run as root (not needed; keeps scope to your files)\n"); return 2; }
    double t0 = fbr_now();
    fbr_vm_t v0; fbr_read_vm(&v0); fbr_print_vm_json(stdout, "census_start", &v0);
    char osv[64] = {0}, kv[256] = {0}; size_t l1 = sizeof osv, l2 = sizeof kv;
    sysctlbyname("kern.osversion", osv, &l1, NULL, 0); sysctlbyname("kern.version", kv, &l2, NULL, 0);
    printf("{\"type\":\"host\",\"osversion\":"); json_str(stdout, osv); printf(",\"kernel\":"); json_str(stdout, kv);
    printf(",\"pageable_external_sysctl_pages\":%llu}\n", (unsigned long long)v0.pageable_external_sysctl);

    fbr_uses_t U = {0}; fbr_scan_processes(&U, budget / 2);
    double t_proc = fbr_now() - t0;
    /* Second region pass keeps the paths of mapped files (the first pass keeps only dev/ino/pid). */
    {
        int cap = proc_listallpids(NULL, 0) + 64; int *pids = calloc((size_t)cap, sizeof(int));
        int n = proc_listallpids(pids, cap * (int)sizeof(int));
        struct proc_regionwithpathinfo rp;
        for (int i = 0; i < n && fbr_now() - t0 < budget * 0.75; i++) {
            uint64_t addr = 0;
            for (int g = 0; g < 1000000; g++) {
                if (proc_pidinfo(pids[i], PROC_PIDREGIONPATHINFO, addr, &rp, sizeof rp) != (int)sizeof rp) break;
                if (rp.prp_vip.vip_path[0] && !fbr_path_excluded(rp.prp_vip.vip_path) && !fbr_path_private(rp.prp_vip.vip_path))
                    cand_push(rp.prp_vip.vip_path, rp.prp_vip.vip_vi.vi_stat.vst_dev, rp.prp_vip.vip_vi.vi_stat.vst_ino);
                uint64_t next = rp.prp_prinfo.pri_address + rp.prp_prinfo.pri_size; if (next <= addr) break; addr = next;
            }
        }
        free(pids);
    }
    size_t listed = 0;
    if (files_from) {   /* named files: stat only (lstat, no open); a privacy-protected or system path is never taken */
        FILE *lf = fopen(files_from, "r");
        char line[MAXPATHLEN + 2];
        while (lf && fgets(line, sizeof line, lf) && Cn < max_files) {
            size_t l = strlen(line); while (l && (line[l-1] == '\n' || line[l-1] == '\r')) line[--l] = 0;
            if (line[0] != '/' || strncmp(line, "/Volumes/", 9) == 0 || fbr_path_private(line) || fbr_path_excluded(line) || skipped_dir(line)) continue;
            struct stat st;
            if (lstat(line, &st) != 0 || !S_ISREG(st.st_mode) || (uint64_t)st.st_size < min_bytes) continue;
            cand_push(line, (uint32_t)st.st_dev, st.st_ino); listed++;
        }
        if (lf) fclose(lf);
    }
    for (int s = 0; s < ns; s++) {
        if (walk_over(t0, budget)) break;
        if (fbr_path_private(scans[s])) { fprintf(stderr, "fbr_census: skipping privacy-protected scan root %s\n", scans[s]); continue; }
        struct stat rs;
        if (stat(scans[s], &rs) != 0 || !S_ISDIR(rs.st_mode)) continue;
        walk(scans[s], rs.st_dev, 0, min_bytes, max_files, t0, budget);
    }
    if (Cn) qsort(C, Cn, sizeof *C, cand_cmp);

    uint64_t page = v0.page ? v0.page : 16384, tot_res = 0, tot_mapped_res = 0, tot_unmapped_res = 0, tot_mod = 0;
    size_t nfiles = 0, nerr = 0, truncated = 0, ntimeout = 0;
    for (size_t i = 0; i < Cn; i++) {
        if (i && C[i].dev == C[i-1].dev && C[i].ino == C[i-1].ino) continue;
        if (fbr_now() - t0 > budget) { truncated = Cn - i; break; }
        off_t size = 0; uint64_t res = 0, mod = 0, refo = 0; struct stat st;
        int r = residency(C[i].path, page, &size, &res, &mod, &refo, &st);
        if (r == -5) { ntimeout++; nerr++; continue; }
        if (r != 0) { nerr++; continue; }
        if ((uint32_t)st.st_dev != C[i].dev || st.st_ino != C[i].ino) { nerr++; continue; } /* path moved */
        nfiles++;
        long k = fbr_uses_find(&U, C[i].dev, C[i].ino);
        int mapped = 0, writers = 0;
        printf("{\"type\":\"file\",\"path\":"); json_str(stdout, C[i].path);
        printf(",\"dev\":%u,\"ino\":%llu,\"size\":%lld,\"mtime_ns\":%lld,\"atime\":%lld,\"uid\":%u,"
               "\"resident_bytes\":%llu,\"modified_bytes\":%llu,\"referenced_other_bytes\":%llu,\"users\":[",
               C[i].dev, (unsigned long long)C[i].ino, (long long)size,
               (long long)st.st_mtimespec.tv_sec * 1000000000LL + st.st_mtimespec.tv_nsec, (long long)st.st_atimespec.tv_sec,
               st.st_uid, (unsigned long long)(res * page), (unsigned long long)(mod * page), (unsigned long long)(refo * page));
        int first = 1;
        for (long j = k; j >= 0 && (size_t)j < U.n && U.v[j].dev == C[i].dev && U.v[j].ino == C[i].ino; j++) {
            if (U.v[j].mapped) mapped = 1; if (U.v[j].write_open) writers = 1;
            if (!first) putchar(','); first = 0;
            printf("{\"pid\":%d,\"name\":", U.v[j].pid); json_str(stdout, U.v[j].name);
            printf(",\"mapped\":%d,\"write_open\":%d}", U.v[j].mapped, U.v[j].write_open);
        }
        printf("],\"mapped\":%d,\"write_open\":%d}\n", mapped, writers);
        tot_res += res; tot_mod += mod; if (mapped) tot_mapped_res += res; else tot_unmapped_res += res;
    }
    fbr_vm_t v1; fbr_read_vm(&v1); fbr_print_vm_json(stdout, "census_end", &v1);
    double G = 1073741824.0;
    double fb = v0.external * (double)page / G, seen = tot_res * (double)page / G;
    printf("{\"type\":\"summary\",\"files\":%zu,\"listed_files\":%zu,\"walk_stopped_by_budget\":%zu,\"walk_entries\":%zu,\"open_errors\":%zu,\"open_timeouts\":%zu,\"dir_timeouts\":%zu,\"truncated_files\":%zu,\"pids\":%d,\"pids_denied\":%d,"
           "\"examined_resident_gib\":%.3f,\"examined_mapped_resident_gib\":%.3f,\"examined_unmapped_resident_gib\":%.3f,"
           "\"examined_modified_gib\":%.3f,\"vm_file_backed_gib\":%.3f,\"unattributed_gib\":%.3f,"
           "\"proc_scan_s\":%.2f,\"elapsed_s\":%.2f,\"note\":\"examined files may include wired pages (mincore cannot tell); unattributed = vm file-backed minus examined resident, can be negative when examined pages are wired\"}\n",
           nfiles, listed, walk_stopped, walk_entries, nerr, ntimeout, walk_timeouts, truncated, U.pids_total, U.pids_denied, seen, tot_mapped_res * (double)page / G,
           tot_unmapped_res * (double)page / G, tot_mod * (double)page / G, fb, fb - seen, t_proc, fbr_now() - t0);
    return 0;
}
