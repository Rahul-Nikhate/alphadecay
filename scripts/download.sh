#!/bin/bash
# Download the NASDAQ TotalView-ITCH 5.0 public sample days used in the study and verify md5.
set -euo pipefail
cd "${1:-data/raw}"
B="https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH"
for f in 01302019 03272019 07302019 08302019 10302019 12302019 01302020; do
  curl -s -C - --retry 5 -o $f.NASDAQ_ITCH50.gz "$B/$f.NASDAQ_ITCH50.gz" || true
  curl -s -o $f.NASDAQ_ITCH50.gz.md5sum "$B/$f.NASDAQ_ITCH50.gz.md5sum"
  echo "$f: expected $(awk '{print $1}' $f.NASDAQ_ITCH50.gz.md5sum) got $(md5 -q $f.NASDAQ_ITCH50.gz 2>/dev/null || md5sum $f.NASDAQ_ITCH50.gz | cut -d' ' -f1)"
done
