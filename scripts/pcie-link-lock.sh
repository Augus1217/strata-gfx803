#!/usr/bin/env bash
# Keeps an RX 400 / RX 500 card's PCIe link at full speed. These cards can stay at 2.5 GT/s for a whole run, which slows Strata down.
#   ./pcie-link-lock.sh status     what the link does now (no root needed)
#   sudo ./pcie-link-lock.sh on    hold the fastest link until "off" or a restart
#   sudo ./pcie-link-lock.sh off   back to the driver's automatic control
set -u
SYS="${PCIE_LOCK_SYS:-/sys/class/drm}"   # another folder only for testing this script
cmd="${1:-status}"; found=0; rc=0
case "$cmd" in status|on|off) ;; *) sed -n '2,5p' "$0"; exit 2;; esac

# Wake + retry helper: Polaris sysfs nodes (pp_dpm_pcie, power_dpm_force_performance_level) can briefly
# return EBUSY ("Device or resource busy") while the card wakes from runtime suspend (#3).
read_retry() {
  local f="$1" out="" i
  for i in 1 2 3 4 5; do
    if out=$(cat "$f" 2>/dev/null); then
      printf '%s\n' "$out"
      return 0
    fi
    sleep 0.2
  done
  return 1
}

write_retry() {
  local val="$1" f="$2" i
  for i in 1 2 3 4 5; do
    if { printf '%s\n' "$val" > "$f"; } 2>/dev/null; then
      return 0
    fi
    sleep 0.2
  done
  return 1
}

show() { read_retry "$1" || echo "unknown"; }

for d in "$SYS"/card*/device; do
  [ "$(cat "$d/vendor" 2>/dev/null)" = 0x1002 ] && [ -f "$d/pp_dpm_pcie" ] || continue
  case "$(cat "$d/device" 2>/dev/null)" in 0x67[c-f]?|0x6fdf|0x698?|0x699?) ;; *) continue;; esac   # Polaris 10 / 11 / 12 / 20 / 30
  found=1; lvl="$d/power_dpm_force_performance_level"
  # Nudge runtime PM awake before touching DPM files
  cat "$d/gpu_busy_percent" >/dev/null 2>&1 || true
  if [ "$cmd" != status ] && [ ! -w "$lvl" ]; then echo "This needs root: sudo $0 $cmd"; exit 1; fi
  if [ "$cmd" = on ]; then
    pcie_table=$(read_retry "$d/pp_dpm_pcie" || true)
    top=$(printf '%s\n' "$pcie_table" | grep -oE '^[0-9]+' | tail -1)
    if [ -z "$top" ]; then echo "The driver returned no link speeds (card busy or suspended): nothing changed."; rc=1
    elif ! write_retry manual "$lvl"; then echo "The driver refused manual control: nothing changed."; rc=1
    elif ! write_retry "$top" "$d/pp_dpm_pcie"; then
      write_retry auto "$lvl" || true; echo "The driver refused the link setting: back to automatic control."; rc=1
    fi
  elif [ "$cmd" = off ]; then write_retry auto "$lvl" || { echo "The driver refused the setting."; rc=1; }; fi
  echo "$(basename "$(readlink -f "$d")"): control $(show "$lvl"), link $(show "$d/current_link_speed") x$(show "$d/current_link_width") (highest $(show "$d/max_link_speed"))"
  pcie_out=$(read_retry "$d/pp_dpm_pcie" || true)
  if [ -n "$pcie_out" ]; then
    printf '%s\n' "$pcie_out" | sed 's/^/  /'
  else
    echo "  (pp_dpm_pcie busy; retry when the card is active)"
  fi
done
[ $found = 1 ] || { echo "No RX 400 / RX 500 card found."; exit 1; }
exit $rc
