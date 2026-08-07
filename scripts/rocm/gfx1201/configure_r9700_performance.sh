#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if ((EUID != 0)); then
  echo "This script writes GPU sysfs controls and must run as root." >&2
  exit 1
fi

POWER_CAP_UW=${POWER_CAP_UW:-300000000}

for device in /sys/class/drm/card*/device; do
  [[ -r "$device/vendor" ]] || continue
  [[ "$(<"$device/vendor")" == "0x1002" ]] || continue

  # Let the compute power profile hold high clocks under load while retaining
  # automatic idle downclocking. Manual DPM masks were less stable on R9700.
  if [[ -w "$device/power_dpm_force_performance_level" ]]; then
    echo auto >"$device/power_dpm_force_performance_level"
  fi
  if [[ -w "$device/pp_power_profile_mode" ]]; then
    echo 5 >"$device/pp_power_profile_mode"
  fi

  cap="$device/hwmon"
  for hwmon in "$cap"/hwmon*; do
    [[ -w "$hwmon/power1_cap" ]] || continue
    max_cap=$(<"$hwmon/power1_cap_max")
    requested_cap=$POWER_CAP_UW
    if ((requested_cap > max_cap)); then
      requested_cap=$max_cap
    fi
    echo "$requested_cap" >"$hwmon/power1_cap"
  done

  printf '%s: DPM=%s profile=' "$device" \
    "$(<"$device/power_dpm_force_performance_level")"
  sed -n 's/^ \([0-9]\+\).*\*:.*/\1/p' "$device/pp_power_profile_mode"
done

/opt/rocm/bin/rocm-smi --showclocks --showpower --showtemp
