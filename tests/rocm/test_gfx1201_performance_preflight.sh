#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

REPO_ROOT=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
CHECKER="$REPO_ROOT/scripts/rocm/gfx1201/check_r9700_performance.sh"
TMP_ROOT=$(mktemp -d)
trap 'rm -rf "$TMP_ROOT"' EXIT

make_gpu() {
  local root=$1 card=$2 cap=$3 profile=$4 link_width=${5:-16}
  local device="$root/$card/device"
  mkdir -p "$device/hwmon/hwmon-$card"
  printf '0x1002\n' >"$device/vendor"
  printf '0x7551\n' >"$device/device"
  printf '%s\n' "$cap" >"$device/hwmon/hwmon-$card/power1_cap"
  printf '%s\n' "$profile" >"$device/pp_power_profile_mode"
  printf '%s\n' "$link_width" >"$device/current_link_width"
}

good_root="$TMP_ROOT/good"
make_gpu "$good_root" card1 300000000 ' 5 COMPUTE*:'
make_gpu "$good_root" card2 300000000 ' 5 COMPUTE*:'
good_output=$(R9700_DRM_SYSFS_ROOT="$good_root" bash "$CHECKER" 2>&1)
[[ "$good_output" == *'card1: PCIe x16'* ]]
[[ "$good_output" == *'card2: PCIe x16'* ]]
[[ "$good_output" != *'WARNING:'* ]]

bad_root="$TMP_ROOT/bad"
make_gpu "$bad_root" card1 250000000 ' 0 BOOTUP_DEFAULT*:'
make_gpu "$bad_root" card2 300000000 ' 5 COMPUTE*:'
# Lower caps and non-COMPUTE profiles are valid thermal-stability choices and
# are ignored by default, even in the launcher's strict mode.
bad_default_output=$(R9700_DRM_SYSFS_ROOT="$bad_root" \
  R9700_PERFORMANCE_PREFLIGHT_MODE=strict \
  bash "$CHECKER" 2>&1)
[[ "$bad_default_output" != *'power cap'* ]]
[[ "$bad_default_output" != *'power profile'* ]]
[[ "$bad_default_output" != *'WARNING:'* ]]

bad_output=$(R9700_DRM_SYSFS_ROOT="$bad_root" \
  R9700_CHECK_POWER_POLICY=1 bash "$CHECKER" 2>&1)
[[ "$bad_output" == *'card1: power cap=250 W, expected 300 W'* ]]
[[ "$bad_output" == *"active power profile is '0 BOOTUP_DEFAULT', expected '5 COMPUTE'"* ]]
[[ "$bad_output" == *'configure_r9700_performance.sh'* ]]
if R9700_DRM_SYSFS_ROOT="$bad_root" \
    R9700_CHECK_POWER_POLICY=1 \
    R9700_PERFORMANCE_PREFLIGHT_MODE=strict \
    bash "$CHECKER" >/dev/null 2>&1; then
  echo "opt-in strict power-policy check accepted a confirmed mismatch" >&2
  exit 1
fi

bad_link_root="$TMP_ROOT/bad-link"
make_gpu "$bad_link_root" card1 300000000 ' 5 COMPUTE*:' 16
make_gpu "$bad_link_root" card2 300000000 ' 5 COMPUTE*:' 8
bad_link_output=$(R9700_DRM_SYSFS_ROOT="$bad_link_root" \
  bash "$CHECKER" 2>&1)
[[ "$bad_link_output" == *'card2: PCIe link width is x8, expected at least x16'* ]]
[[ "$bad_link_output" == *'check card seating, motherboard slot wiring, and BIOS PCIe settings'* ]]
if R9700_DRM_SYSFS_ROOT="$bad_link_root" \
    R9700_PERFORMANCE_PREFLIGHT_MODE=strict \
    bash "$CHECKER" >/dev/null 2>&1; then
  echo "strict preflight accepted a confirmed PCIe width mismatch" >&2
  exit 1
fi

unreadable_root="$TMP_ROOT/unreadable"
make_gpu "$unreadable_root" card1 300000000 ' 5 COMPUTE*:'
make_gpu "$unreadable_root" card2 300000000 ' 5 COMPUTE*:'
rm "$unreadable_root/card2/device/hwmon/hwmon-card2/power1_cap"
mkdir "$unreadable_root/card2/device/hwmon/hwmon-card2/power1_cap"
rm "$unreadable_root/card2/device/pp_power_profile_mode"
mkdir "$unreadable_root/card2/device/pp_power_profile_mode"
unreadable_output=$(R9700_DRM_SYSFS_ROOT="$unreadable_root" \
  bash "$CHECKER" 2>&1)
[[ "$unreadable_output" != *'power cap could not be verified'* ]]
[[ "$unreadable_output" != *'power profile could not be verified'* ]]
[[ "$unreadable_output" != *'WARNING:'* ]]

unreadable_power_output=$(R9700_DRM_SYSFS_ROOT="$unreadable_root" \
  R9700_CHECK_POWER_POLICY=1 bash "$CHECKER" 2>&1)
[[ "$unreadable_power_output" == *'power cap could not be verified'* ]]
[[ "$unreadable_power_output" == *'power profile could not be verified'* ]]

rm "$unreadable_root/card2/device/current_link_width"
mkdir "$unreadable_root/card2/device/current_link_width"
unreadable_link_output=$(R9700_DRM_SYSFS_ROOT="$unreadable_root" \
  bash "$CHECKER" 2>&1)
[[ "$unreadable_link_output" != *'power cap could not be verified'* ]]
[[ "$unreadable_link_output" != *'power profile could not be verified'* ]]
[[ "$unreadable_link_output" == *'PCIe link width could not be verified'* ]]
[[ "$unreadable_link_output" == *'runtime suspend/sysfs EBUSY is possible'* ]]

# The preflight is warning-only even when no hardware can be inspected.
empty_root="$TMP_ROOT/empty"
mkdir -p "$empty_root"
R9700_DRM_SYSFS_ROOT="$empty_root" bash "$CHECKER" >/dev/null 2>&1
R9700_DRM_SYSFS_ROOT="$empty_root" \
  R9700_PERFORMANCE_PREFLIGHT_MODE=strict \
  bash "$CHECKER" >/dev/null 2>&1

printf 'gfx1201 performance preflight tests passed\n'
