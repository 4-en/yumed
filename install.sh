#!/bin/sh
# Installs or updates yumed: curl -fsSL https://yume.host/install.sh | sh
#
#   | sh -s -- --no-auto-update    do not install new versions automatically
#   | sh -s -- --version 0.5.1     a certain version, also without automatic updates
#
# It goes into ~/.local/bin, or into YUMED_INSTALL_DIR. No administrator rights are needed.
set -eu

releases=${YUMED_RELEASES:-https://github.com/4-en/yumed/releases}
bin=${YUMED_INSTALL_DIR:-$HOME/.local/bin}

fail() {
  echo "Error: $*" >&2
  exit 1
}

download() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$2" "$1"
  else
    fail "curl or wget is needed"
  fi || fail "could not download $1"
}

hash_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1"
  else
    shasum -a 256 "$1"
  fi | cut -d ' ' -f 1
}

# A function, so that nothing runs if the download of this script is cut off
main() {
  version=
  auto_update=
  while [ $# -gt 0 ]; do
    case $1 in
      --no-auto-update) auto_update=off ;;
      --version)
        [ $# -gt 1 ] || fail "--version needs a number"
        version=${2#v}
        auto_update=off
        shift
        ;;
      *) fail "unknown option $1" ;;
    esac
    shift
  done

  case "$(uname -s) $(uname -m)" in
    "Linux x86_64" | "Linux amd64") target=x86_64-unknown-linux-gnu ;;
    "Linux aarch64" | "Linux arm64") target=aarch64-unknown-linux-gnu ;;
    "Darwin arm64") target=aarch64-apple-darwin ;;
    "Darwin x86_64")
      # A terminal that runs in Rosetta says this too
      [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ] ||
        fail "there is no download for Intel Macs. See https://github.com/4-en/yumed for how to build yumed"
      target=aarch64-apple-darwin
      ;;
    *) fail "there is no download for $(uname -s) on $(uname -m). See https://github.com/4-en/yumed" ;;
  esac
  file=yumed-$target.tar.gz
  if [ -n "$version" ]; then from=$releases/download/v$version; else from=$releases/latest/download; fi

  mkdir -p "$bin"
  # In the same folder, so that the program can be replaced in one step
  temp=$(mktemp -d "$bin/.yumed-install.XXXXXX")
  trap 'rm -rf "$temp"' EXIT
  trap 'exit 1' INT TERM
  echo "Downloading yumed..."
  download "$from/SHA256SUMS" "$temp/SHA256SUMS"
  download "$from/$file" "$temp/$file"
  grep -qF "$(hash_of "$temp/$file")  $file" "$temp/SHA256SUMS" || fail "the download is damaged. Please try again"
  tar -xzf "$temp/$file" -C "$temp" ./yumed
  installed=$("$temp/yumed" --version) ||
    fail "yumed does not run on this system. It needs Ubuntu 22.04, Debian 12 or a similarly recent system"
  mv -f "$temp/yumed" "$bin/yumed"
  echo "$installed is installed in $bin."

  # Versions before 0.5.0 do not know this
  if "$bin/yumed" --help | grep -e --auto-update >/dev/null; then
    # Not the rest of this script as its input
    "$bin/yumed" --installed ${auto_update:+--auto-update "$auto_update"} </dev/null
  fi

  case ":$PATH:" in
    *":$bin:"*) start=yumed ;;
    *)
      start=$bin/yumed
      echo
      echo "To be able to write just \"yumed\", add this line to the settings of your shell, such as ~/.profile or ~/.zshrc:"
      echo "  export PATH=\"$bin:\$PATH\""
      ;;
  esac
  echo
  echo "Start it with: $start"
}

main "$@"
