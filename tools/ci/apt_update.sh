#!/usr/bin/env bash
# Usage: tools/ci/apt_update.sh <package>...
#
# apt-get update, then apt-get install the packages, on a GitHub Ubuntu runner. The jobs install only
# from Ubuntu's archive, but the runner image also lists third-party sources (packages.microsoft.com
# among them); when one of those answers 403 or is down, apt-get update exits 100. So: update; if that
# fails, set aside every source list that is not the distribution's own, show what was kept and what was
# set aside, and update again. Then install. If the packages cannot be installed the script says so in
# one error line and exits 1, so the job stops here and not later as a missing driver.
#
# The distribution's own sources are kept by name (sources.list is never touched, ubuntu.sources is
# kept) and by content: any active line naming an ubuntu.com host, a mirror list (the runners'
# ubuntu.sources has "URIs: mirror+file:/etc/apt/apt-mirrors.txt" and names no host), or Ubuntu's
# archive key.
set -uo pipefail

if [ $# -eq 0 ]; then
  echo "apt_update: name the packages to install" >&2
  exit 2
fi

# 0 when $1 is one of the distribution's own source lists.
is_distro_source() {
  case "$(basename "$1")" in
    ubuntu.sources | sources.list) return 0 ;;
  esac
  grep -qE '^[[:space:]]*[^#[:space:]].*(ubuntu\.com|mirror(\+[a-z]+)?:|ubuntu-archive-keyring)' "$1"
}

show() {
  echo "  $1: $2"
  sed 's/^/      /' "$2"
}

set_aside=""
if ! sudo apt-get update; then
  echo "apt_update: apt-get update failed; again without the runner's third-party sources:"
  shopt -s nullglob
  for list in /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
    if is_distro_source "$list"; then
      show "kept" "$list"
    else
      show "set aside" "$list"
      sudo mv "$list" "$list.disabled"
      set_aside="$set_aside $(basename "$list")"
    fi
  done
  if ! sudo apt-get update; then
    echo "::error::apt_update: apt-get update failed again with only the distribution's sources (set aside:${set_aside:- nothing}); the Ubuntu archive itself is failing"
    exit 1
  fi
fi

if ! sudo apt-get install -y "$@"; then
  echo "::error::apt_update: these packages could not be installed: $* (sources set aside:${set_aside:- none}); the job stops here"
  exit 1
fi
