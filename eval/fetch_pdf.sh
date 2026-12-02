#!/usr/bin/env sh
# Download the source document for the eval dataset and verify its checksum.
# NIST AI 100-1 is a U.S. government work (public domain).
set -eu

cd "$(dirname "$0")"
mkdir -p data

URL="https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf"
SHA256="7576edb531d9848825814ee88e28b1795d3a84b435b4b797d3670eafdc4a89f1"

curl -fsSL -o data/NIST.AI.100-1.pdf "$URL"
echo "$SHA256  data/NIST.AI.100-1.pdf" | sha256sum -c -
