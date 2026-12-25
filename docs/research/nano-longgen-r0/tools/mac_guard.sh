#!/bin/sh
# Guard for ONE isolated research engine process on the Mac (sourced by the sweep scripts).
# Policy (R0): 8080 and the resident services always win.
#   * start only when the memory pressure level is 1 (normal), swap is not growing and
#     free+inactive+purgeable+speculative >= MIN_AVAIL_GIB (default 24 GiB);
#   * while running, every 2 s: if pressure > 1 or Swapouts grew -> SIGTERM the research PID (ours only) and mark the
#     run SKIPPED_MEMORY; if 8080 /slots shows a request in progress -> SIGSTOP ours until 8080 is idle (SIGCONT);
#   * never signals any other process.
MIN_AVAIL_GIB=${MIN_AVAIL_GIB:-24}
PORT=${PORT:-8080}
page_size() { sysctl -n hw.pagesize; }
avail_gib() {
  vm_stat | awk -v ps="$(page_size)" '/Pages free/{f=$3}/Pages inactive/{i=$3}/Pages purgeable/{p=$3}/Pages speculative/{s=$3}
    END{gsub("\\.","",f);gsub("\\.","",i);gsub("\\.","",p);gsub("\\.","",s);printf "%.1f",(f+i+p+s)*ps/1073741824}'
}
swapouts() { vm_stat | awk '/Swapouts/{gsub("\\.","",$2);print $2}'; }
pressure() { sysctl -n kern.memorystatus_vm_pressure_level; }
busy_8080() {  # 1 when any slot is decoding or reading a prompt
  curl -s -m 3 ${STRATA_KEY:+-H "Authorization: Bearer $STRATA_KEY"} "http://127.0.0.1:$PORT/slots" |
    python3 -c 'import json,sys
try: d=json.load(sys.stdin)
except Exception: print(0); sys.exit()
s=d if isinstance(d,list) else d.get("slots",[])
print(1 if any(x.get("is_processing") for x in s if isinstance(x,dict)) else 0)   # server.py /slots: is_processing = state != idle'
}
gate_start() {  # $1 = log file
  a=$(avail_gib); p=$(pressure)
  echo "gate: avail=${a}GiB pressure=$p need>=${MIN_AVAIL_GIB}GiB" >>"$1"
  awk -v a="$a" -v m="$MIN_AVAIL_GIB" 'BEGIN{exit !(a>=m)}' && [ "$p" = "1" ]
}
watch_pid() {  # $1 pid, $2 log; returns 3 when the guard stopped the run
  sw0=$(swapouts); stopped=0
  while kill -0 "$1" 2>/dev/null; do
    p=$(pressure); sw=$(swapouts)
    if [ "$p" != "1" ] || [ "$sw" -gt "$sw0" ]; then
      echo "$(date -u +%FT%TZ) GUARD pressure=$p swapouts=$sw0->$sw: SIGTERM research pid $1" >>"$2"
      kill -CONT "$1" 2>/dev/null; kill -TERM "$1" 2>/dev/null; wait "$1" 2>/dev/null; return 3
    fi
    if [ "$(busy_8080)" = "1" ]; then
      [ $stopped = 0 ] && { kill -STOP "$1"; stopped=1; echo "$(date -u +%FT%TZ) 8080 busy: paused $1" >>"$2"; }
    elif [ $stopped = 1 ]; then
      kill -CONT "$1"; stopped=0; echo "$(date -u +%FT%TZ) 8080 idle: resumed $1" >>"$2"
    fi
    sleep 2
  done
  wait "$1"; return $?
}
