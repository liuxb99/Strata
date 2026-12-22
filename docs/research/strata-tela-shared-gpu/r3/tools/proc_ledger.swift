// R3 G3.2 — 程序帳本（唯讀）：PID、名稱、路徑、phys_footprint、lifetime 峰值、RSS、CPU%、啟動時間
// Read-only per-process ledger via proc_pid_rusage(RUSAGE_INFO_V4). Same-user processes are readable
// without sudo; others return EPERM and are listed as "unreadable" (never guessed).
// Sends no signal, opens no task port.
//
// Build/run: swiftc -O proc_ledger.swift -o proc_ledger && ./proc_ledger [interval_s=10] > procs.tsv
import Darwin
import Foundation

struct Snap { var cpuAbs: UInt64; var foot: UInt64; var peak: UInt64; var rss: UInt64; var start: UInt64 }

func pids() -> [pid_t] {
    let n = proc_listallpids(nil, 0)
    guard n > 0 else { return [] }
    var buf = [pid_t](repeating: 0, count: Int(n) + 256)
    let got = buf.withUnsafeMutableBufferPointer {
        proc_listallpids($0.baseAddress, Int32($0.count * MemoryLayout<pid_t>.size))
    }
    return Array(buf.prefix(Int(max(got, 0)))).filter { $0 > 0 }
}

func snap(_ pid: pid_t) -> Snap? {
    var info = rusage_info_v4()
    let rc = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(pid, RUSAGE_INFO_V4, $0) }
    }
    guard rc == 0 else { return nil }
    return Snap(cpuAbs: info.ri_user_time &+ info.ri_system_time, foot: info.ri_phys_footprint,
                peak: info.ri_lifetime_max_phys_footprint, rss: info.ri_resident_size,
                start: info.ri_proc_start_abstime)
}

func name(_ pid: pid_t) -> String {
    var b = [CChar](repeating: 0, count: 256)
    _ = proc_name(pid, &b, UInt32(b.count))
    return String(cString: b)
}

func path(_ pid: pid_t) -> String {
    var b = [CChar](repeating: 0, count: 4096)
    let n = proc_pidpath(pid, &b, UInt32(b.count))
    return n > 0 ? String(cString: b) : ""
}

func ppid(_ pid: pid_t) -> Int32 {
    var bi = proc_bsdinfo()
    let n = proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &bi, Int32(MemoryLayout<proc_bsdinfo>.size))
    return n > 0 ? Int32(bi.pbi_ppid) : -1
}

let interval = Double(CommandLine.arguments.dropFirst().first ?? "10") ?? 10
var tb = mach_timebase_info_data_t(); mach_timebase_info(&tb)
func ns(_ abs: UInt64) -> Double { Double(abs) * Double(tb.numer) / Double(tb.denom) }

let list = pids()
var first: [pid_t: Snap] = [:]
var unreadable: [pid_t] = []
for p in list { if let s = snap(p) { first[p] = s } else { unreadable.append(p) } }
let t0 = DispatchTime.now().uptimeNanoseconds
Thread.sleep(forTimeInterval: interval)
let wall = Double(DispatchTime.now().uptimeNanoseconds - t0)
let nowAbs = mach_absolute_time()
let gib = Double(1 << 30)

print("pid\tppid\tname\tfootprint_GiB\tlifetime_peak_GiB\trss_GiB\tcpu_pct_window\tage_s\tpath")
var rows: [(Double, String)] = []
for (p, a) in first {
    guard let b = snap(p) else { continue }   // exited during window
    let cpu = 100.0 * ns(b.cpuAbs &- a.cpuAbs) / wall
    let age = b.start > 0 && nowAbs > b.start ? ns(nowAbs - b.start) / 1e9 : -1
    let line = String(format: "%d\t%d\t%@\t%.3f\t%.3f\t%.3f\t%.2f\t%.0f\t%@",
                      p, ppid(p), name(p), Double(b.foot) / gib, Double(b.peak) / gib,
                      Double(b.rss) / gib, cpu, age, path(p))
    rows.append((Double(b.foot), line))
}
for r in rows.sorted(by: { $0.0 > $1.0 }) { print(r.1) }
FileHandle.standardError.write("unreadable_pids=\(unreadable.count) (other users; not guessed)\n".data(using: .utf8)!)
