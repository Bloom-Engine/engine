#!/usr/bin/env bash
# apt-get update on a GitHub Ubuntu runner. The jobs install only from Ubuntu's archive, but the runner
# image also lists third-party sources (packages.microsoft.com among them); when one of those answers 403
# or is down, apt-get update exits 100 and the job dies before it runs anything. So: update; if that
# fails, set aside every source list that names no ubuntu.com host, say which, and update again, which
# must then succeed. A failing Ubuntu archive still fails the step.
set -uo pipefail

sudo apt-get update && exit 0

echo "apt_update: apt-get update failed; again without the runner's third-party sources:"
shopt -s nullglob
for list in /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
  if ! grep -qE '^[^#]*[a-z.]*ubuntu\.com' "$list"; then
    echo "  set aside: $list"
    sudo mv "$list" "$list.disabled"
  fi
done
sudo apt-get update
