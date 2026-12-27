/* fbr_procs.c — read-only process snapshot for the idle-AI part of Strata's memory reclaim (macOS only).
 *
 * Prints one JSON object per line:
 *   {"type":"vm",...}                       host VM counters (fbr_common.h)
 *   {"type":"proc","pid":..,"ppid":..,...}  every process of this user: identity (start time, path, first args),
 *                                           CPU time, physical footprint, TCP listen ports, incoming established
 *                                           connections on those ports, files open for writing.
 *   {"type":"procs_end",...}
 * It sends no signal, opens no file of another process and needs no root. The decision to release anything is made
 * by serve/server_parts/idle_ai_reclaim.py from two of these snapshots.  Build: clang -O2 -o fbr_procs fbr_procs.c */
#include "fbr_common.h"
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <sys/resource.h>
#include <mach/mach_time.h>

#define MAX_PORTS 16
#define MAX_WFILES 8

static void json_str(FILE *f, const char *s) {
    fputc('"', f);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"' || *p == '\\') { fputc('\\', f); fputc(*p, f); }
        else if (*p < 0x20) fprintf(f, "\\u%04x", *p);
        else fputc(*p, f);
    }
    fputc('"', f);
}

/* argv of a process of the same user, from KERN_PROCARGS2: argc, exec path, NULs, argv[0..]. */
static int read_args(int pid, char out[][256], int max) {
    int mib[3] = {CTL_KERN, KERN_PROCARGS2, pid};
    size_t len = 0;
    if (sysctl(mib, 3, NULL, &len, NULL, 0) != 0 || len < sizeof(int)) return 0;
    char *buf = malloc(len);
    if (!buf) return 0;
    if (sysctl(mib, 3, buf, &len, NULL, 0) != 0) { free(buf); return 0; }
    int argc = 0; memcpy(&argc, buf, sizeof argc);
    char *p = buf + sizeof argc, *end = buf + len;
    while (p < end && *p) p++;              /* exec path */
    while (p < end && !*p) p++;             /* padding */
    int n = 0;
    while (p < end && n < argc && n < max) {
        size_t l = strnlen(p, (size_t)(end - p));
        snprintf(out[n], 256, "%.*s", (int)(l < 255 ? l : 255), p);
        n++; p += l + 1;
    }
    free(buf);
    return n;
}

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    if (geteuid() == 0) { fprintf(stderr, "fbr_procs: refusing to run as root\n"); return 2; }
    fbr_vm_t v; fbr_read_vm(&v); fbr_print_vm_json(stdout, "procs", &v);
    uid_t me = getuid();
    /* pti_total_user/system are mach absolute time units, not ns (Apple silicon: 1 unit = 125/3 ns). */
    mach_timebase_info_data_t tb;
    if (mach_timebase_info(&tb) != KERN_SUCCESS || !tb.numer || !tb.denom) { fprintf(stderr, "fbr_procs: no timebase\n"); return 1; }
    int cap = proc_listallpids(NULL, 0); if (cap <= 0) return 1;
    cap += 64; int *pids = calloc((size_t)cap, sizeof(int)); if (!pids) return 1;
    int n = proc_listallpids(pids, cap * (int)sizeof(int));
    int listed = 0, denied = 0;
    for (int i = 0; i < n; i++) {
        int pid = pids[i]; if (pid <= 0) continue;
        struct proc_bsdinfo bi;
        if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &bi, sizeof bi) != (int)sizeof bi) { denied++; continue; }
        if (bi.pbi_uid != me) continue;
        struct proc_taskinfo ti; memset(&ti, 0, sizeof ti);
        int have_ti = proc_pidinfo(pid, PROC_PIDTASKINFO, 0, &ti, sizeof ti) == (int)sizeof ti;
        struct rusage_info_v2 ru; memset(&ru, 0, sizeof ru);
        int have_ru = proc_pid_rusage(pid, RUSAGE_INFO_V2, (rusage_info_t *)&ru) == 0;
        char path[PROC_PIDPATHINFO_MAXSIZE] = {0}; proc_pidpath(pid, path, sizeof path);
        char args[4][256]; memset(args, 0, sizeof args); int na = read_args(pid, args, 4);
        int listen[MAX_PORTS], nl = 0; int est_local[64], ne = 0, est_total = 0;
        char wfiles[MAX_WFILES][PATH_MAX]; int nw = 0, nw_total = 0;
        int fdbytes = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, NULL, 0);
        if (fdbytes > 0) {
            struct proc_fdinfo *fds = malloc((size_t)fdbytes);
            if (fds) {
                fdbytes = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, fds, fdbytes);
                int nfd = fdbytes > 0 ? fdbytes / (int)sizeof *fds : 0;
                for (int k = 0; k < nfd; k++) {
                    if (fds[k].proc_fdtype == PROX_FDTYPE_SOCKET) {
                        struct socket_fdinfo si;
                        if (proc_pidfdinfo(pid, fds[k].proc_fd, PROC_PIDFDSOCKETINFO, &si, sizeof si) != (int)sizeof si) continue;
                        if (si.psi.soi_kind != SOCKINFO_TCP) continue;
                        int st = si.psi.soi_proto.pri_tcp.tcpsi_state;
                        int lport = ntohs((uint16_t)si.psi.soi_proto.pri_tcp.tcpsi_ini.insi_lport);
                        if (st == TSI_S_LISTEN && nl < MAX_PORTS) {
                            int dup = 0; for (int q = 0; q < nl; q++) dup |= listen[q] == lport;
                            if (!dup) listen[nl++] = lport;
                        } else if (st == TSI_S_ESTABLISHED) {
                            est_total++;
                            if (ne < 64) est_local[ne++] = lport;
                        }
                    } else if (fds[k].proc_fdtype == PROX_FDTYPE_VNODE) {
                        struct vnode_fdinfowithpath vi;
                        if (proc_pidfdinfo(pid, fds[k].proc_fd, PROC_PIDFDVNODEPATHINFO, &vi, sizeof vi) != (int)sizeof vi) continue;
                        if (!(vi.pfi.fi_openflags & FBR_FWRITE)) continue;
                        if ((vi.pvip.vip_vi.vi_stat.vst_mode & S_IFMT) != S_IFREG) continue;
                        nw_total++;
                        if (nw < MAX_WFILES) snprintf(wfiles[nw++], PATH_MAX, "%s", vi.pvip.vip_path);
                    }
                }
                free(fds);
            }
        }
        /* incoming = established connections whose local port is one of this process's listen ports */
        int incoming = 0;
        for (int e = 0; e < ne; e++) for (int q = 0; q < nl; q++) if (est_local[e] == listen[q]) { incoming++; break; }
        printf("{\"type\":\"proc\",\"pid\":%d,\"ppid\":%d,\"uid\":%u,\"start_sec\":%llu,\"start_usec\":%llu,\"status\":%u,\"comm\":",
               pid, (int)bi.pbi_ppid, (unsigned)bi.pbi_uid, (unsigned long long)bi.pbi_start_tvsec,
               (unsigned long long)bi.pbi_start_tvusec, (unsigned)bi.pbi_status);
        json_str(stdout, bi.pbi_comm);
        printf(",\"name\":"); json_str(stdout, bi.pbi_name);
        printf(",\"path\":"); json_str(stdout, path);
        printf(",\"args\":[");
        for (int a = 0; a < na; a++) { if (a) putchar(','); json_str(stdout, args[a]); }
        printf("],\"cpu_ns\":%llu,\"resident_bytes\":%llu,\"threads\":%d,\"footprint_bytes\":%llu,\"wired_bytes\":%llu,\"have_footprint\":%d,",
               have_ti ? (unsigned long long)((ti.pti_total_user + ti.pti_total_system) * tb.numer / tb.denom) : 0ULL,
               have_ti ? (unsigned long long)ti.pti_resident_size : 0ULL, have_ti ? ti.pti_threadnum : -1,
               have_ru ? (unsigned long long)ru.ri_phys_footprint : 0ULL, have_ru ? (unsigned long long)ru.ri_wired_size : 0ULL, have_ru);
        printf("\"have_cpu\":%d,\"listen\":[", have_ti);
        for (int q = 0; q < nl; q++) printf(q ? ",%d" : "%d", listen[q]);
        printf("],\"established\":%d,\"incoming\":%d,\"write_files_total\":%d,\"write_files\":[", est_total, incoming, nw_total);
        for (int w = 0; w < nw; w++) { if (w) putchar(','); json_str(stdout, wfiles[w]); }
        printf("]}\n");
        listed++;
    }
    printf("{\"type\":\"procs_end\",\"listed\":%d,\"denied\":%d,\"uid\":%u}\n", listed, denied, (unsigned)me);
    free(pids);
    return 0;
}
