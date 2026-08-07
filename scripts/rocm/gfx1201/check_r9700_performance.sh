#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

# Read-only launch preflight.  ``warn`` (the standalone default) always exits
# successfully. ``strict`` fails only on a confirmed setting mismatch; an idle
# runtime-suspended device that returns EBUSY remains unverified, not failed.
set -uo pipefail

DRM_SYSFS_ROOT=${R9700_DRM_SYSFS_ROOT:-/sys/class/drm}
EXPECTED_GPU_COUNT=${R9700_EXPECTED_GPU_COUNT:-2}
EXPECTED_PCI_DEVICE_ID=${R9700_PCI_DEVICE_ID:-0x7551}
EXPECTED_POWER_CAP_UW=${R9700_POWER_CAP_UW:-300000000}
EXPECTED_LINK_WIDTH=${R9700_EXPECTED_LINK_WIDTH:-16}
CHECK_POWER_POLICY=${R9700_CHECK_POWER_POLICY:-0}
PREFLIGHT_MODE=${R9700_PERFORMANCE_PREFLIGHT_MODE:-warn}
SCRIPT_DIR=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

case "$PREFLIGHT_MODE" in
  warn | strict) ;;
  *)
    printf '[gfx1201 preflight] ERROR: invalid mode %q (expected warn or strict)\n' \
      "$PREFLIGHT_MODE" >&2
    exit 2
    ;;
esac
case "$CHECK_POWER_POLICY" in
  0 | 1) ;;
  *)
    printf '[gfx1201 preflight] ERROR: invalid R9700_CHECK_POWER_POLICY=%q (expected 0 or 1)\n' \
      "$CHECK_POWER_POLICY" >&2
    exit 2
    ;;
esac

warn() {
  printf '[gfx1201 preflight] WARNING: %s\n' "$*" >&2
}

info() {
  printf '[gfx1201 preflight] %s\n' "$*" >&2
}

# Suppress the kernel's "Device or resource busy" diagnostic.  A failed read
# is represented as "unverified" by the caller, not as a bad setting.
read_sysfs() {
  command cat -- "$1" 2>/dev/null
}

shopt -s nullglob
matched_devices=()
unverified_devices=0
for device in "$DRM_SYSFS_ROOT"/card*/device; do
  card_path=${device%/device}
  card_name=${card_path##*/}
  [[ "$card_name" =~ ^card[0-9]+$ ]] || continue
  if ! vendor=$(read_sysfs "$device/vendor"); then
    ((unverified_devices += 1))
    continue
  fi
  if ! pci_device=$(read_sysfs "$device/device"); then
    ((unverified_devices += 1))
    continue
  fi
  if [[ "${vendor,,}" == "0x1002" &&
        "${pci_device,,}" == "${EXPECTED_PCI_DEVICE_ID,,}" ]]; then
    matched_devices+=("$device")
  fi
done

needs_configuration=0
settings_mismatch=0
link_mismatch=0
if ((${#matched_devices[@]} != EXPECTED_GPU_COUNT)); then
  warn "verified ${#matched_devices[@]} R9700 GPU(s), expected $EXPECTED_GPU_COUNT (device discovery/sysfs may be unavailable); continuing without blocking startup"
fi
if ((unverified_devices)); then
  warn "$unverified_devices DRM device(s) could not be identified (runtime suspend/sysfs EBUSY is possible); continuing"
fi

for device in "${matched_devices[@]}"; do
  card=${device%/device}
  card=${card##*/}

  power_cap=""
  power_readable=0
  profile_text=""
  profile_readable=0
  if ((CHECK_POWER_POLICY)); then
    for hwmon in "$device"/hwmon/hwmon*; do
      [[ -e "$hwmon/power1_cap" ]] || continue
      if power_cap=$(read_sysfs "$hwmon/power1_cap"); then
        power_readable=1
        break
      fi
    done
    if profile_text=$(read_sysfs "$device/pp_power_profile_mode"); then
      profile_readable=1
    fi
  fi

  link_width=""
  link_readable=0
  if link_width=$(read_sysfs "$device/current_link_width"); then
    link_readable=1
  fi

  power_ok=1
  profile_ok=1
  if ((CHECK_POWER_POLICY)); then
    power_ok=0
    if ((power_readable)) && [[ "$power_cap" =~ ^[0-9]+$ ]] &&
        ((power_cap == EXPECTED_POWER_CAP_UW)); then
      power_ok=1
    fi

    profile_ok=0
    if ((profile_readable)) &&
        grep -Eq '^[[:space:]]*5[[:space:]]+COMPUTE\*:' <<<"$profile_text"; then
      profile_ok=1
    fi
  fi

  link_ok=0
  if ((link_readable)) && [[ "$link_width" =~ ^[0-9]+$ ]] &&
      ((link_width >= EXPECTED_LINK_WIDTH)); then
    link_ok=1
  fi

  if ((power_ok && profile_ok && link_ok)); then
    if ((CHECK_POWER_POLICY)); then
      info "$card: power cap=$((power_cap / 1000000)) W, profile=COMPUTE, PCIe x$link_width"
    else
      info "$card: PCIe x$link_width"
    fi
    continue
  fi

  if ((CHECK_POWER_POLICY)); then
    if ((!power_readable)) || [[ ! "$power_cap" =~ ^[0-9]+$ ]]; then
      warn "$card: power cap could not be verified (runtime suspend/sysfs EBUSY is possible); continuing"
    elif ((!power_ok)); then
      warn "$card: power cap=$((power_cap / 1000000)) W, expected $((EXPECTED_POWER_CAP_UW / 1000000)) W"
      needs_configuration=1
      settings_mismatch=1
    fi

    if ((!profile_readable)); then
      warn "$card: power profile could not be verified (runtime suspend/sysfs EBUSY is possible); continuing"
    elif ((!profile_ok)); then
      active_profile=$(sed -n \
        's/^[[:space:]]*\([0-9][0-9]*\)[[:space:]]\+\([^:]*\)\*:.*/\1 \2/p' \
        <<<"$profile_text" | head -n 1)
      active_profile=${active_profile:-unknown}
      warn "$card: active power profile is '$active_profile', expected '5 COMPUTE'"
      needs_configuration=1
      settings_mismatch=1
    fi
  fi

  if ((!link_readable)) || [[ ! "$link_width" =~ ^[0-9]+$ ]]; then
    warn "$card: PCIe link width could not be verified (runtime suspend/sysfs EBUSY is possible); continuing"
  elif ((!link_ok)); then
    warn "$card: PCIe link width is x$link_width, expected at least x$EXPECTED_LINK_WIDTH"
    needs_configuration=1
    link_mismatch=1
  fi
done

if ((settings_mismatch)); then
  warn "apply the validated settings with: sudo $SCRIPT_DIR/configure_r9700_performance.sh"
fi
if ((link_mismatch)); then
  warn "check card seating, motherboard slot wiring, and BIOS PCIe settings before benchmarking"
fi

# Strict mode is used by the validated launch profiles so a confirmed sub-x16
# link cannot silently invalidate a benchmark. Power-policy enforcement is
# opt-in because lower caps are a valid thermal-stability choice. Unverified
# sysfs reads still never block startup.
if [[ "$PREFLIGHT_MODE" == "strict" ]] && ((needs_configuration)); then
  exit 3
fi

exit 0
