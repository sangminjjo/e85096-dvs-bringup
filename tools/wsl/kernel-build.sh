#!/bin/sh
# Build the vendor 5.10 kernel for E850-96 (OV5647 + HDMI) natively on Windows WSL2 (x86-64), without Docker.
# Reproduces docs/E85096-LINUX510-BOOT.md 11.50 (2026-12-05).
#
#   sh tools/wsl/kernel-build.sh [WORKDIR]        (default WORKDIR=~/e850-build)
#
# Host packages (run once in a terminal, sudo asks for a password):
#   sudo apt-get install -y bison flex cpio bc libssl-dev libelf-dev debootstrap qemu-user \
#        qemu-user-binfmt binfmt-support android-sdk-libsparse-utils e2fsprogs device-tree-compiler fakeroot
# Output: WORKDIR/out (Image, *.ko, dtb, dtbo, ext-e850-vbus, ext-e850-cpuhp)
set -eu
W=${1:-$HOME/e850-build}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
K=$W/kernel
O=$W/out
mkdir -p "$W" "$W/bin" "$O"

# 1. Sources: Linaro android-exynos-5.10-linaro (tip 3b6b9ca5 = the kernel the docs use) and Android clang 14.0.7
[ -d "$K" ] || git clone --depth 1 -b android-exynos-5.10-linaro https://gitlab.com/Linaro/96boards/e850-96/kernel.git "$K"
[ -x "$W/clang-r450784e/bin/clang" ] || { mkdir -p "$W/clang-r450784e"; curl -sL \
    https://android.googlesource.com/platform/prebuilts/clang/host/linux-x86/+archive/refs/heads/master-kernel-build-2022/clang-r450784e.tar.gz |
    tar -xz -C "$W/clang-r450784e"; }
# scripts/link-vmlinux.sh calls `python`; Ubuntu 26.04 has only python3
ln -sf "$(command -v python3)" "$W/bin/python"
export PATH=$W/bin:$W/clang-r450784e/bin:$PATH

# 2. Patches (each script can run again safely). DVS (s5krc1s-pablo) patches are left out on purpose.
sh "$REPO/modules/ov5647-pablo/apply.sh" "$K"
sh "$REPO/modules/ov5647-pablo/bypass.sh" "$K"
sh "$REPO/modules/e850-hdmi/apply.sh" "$K"
sh "$REPO/modules/s3c2410-wdt/apply.sh" "$K"
sh "$REPO/modules/scsc-wifi/apply.sh" "$K"

# 3. Config: the Samsung build merges gki_defconfig + SoC base + board fragment (+ Mali); the SoC base is
#    not named in build.config.erd3830_t, but without it every Exynos driver (eMMC, DPU, camera) is missing
MK="make -C $K O=$O ARCH=arm64 LLVM=1 LLVM_IAS=1 CROSS_COMPILE=aarch64-linux-gnu- TARGET_SOC=s5e3830 KCFLAGS=-D__ANDROID_COMMON_KERNEL__"
C=$K/arch/arm64/configs
(cd "$K" && KCONFIG_CONFIG=$O/.config scripts/kconfig/merge_config.sh -m -r \
    $C/gki_defconfig $C/s5e3830-base_defconfig $C/erd3830_t_defconfig $C/erd3830_t_mali.cfg \
    "$REPO/tools/wsl/e850-linux.fragment")
$MK olddefconfig
for c in DEVTMPFS VT FRAMEBUFFER_CONSOLE CAMERA_CIS_OV5647_OBJ EXYNOS_DPU30 MMC_DW_EXYNOS USB_CONFIGFS_ACM; do
    grep -E "^CONFIG_$c=" "$O/.config" || { echo "missing CONFIG_$c" >&2; exit 1; }
done

# 4. Build (about 9 min with -j10 on a 16-thread laptop; 7.6 GB RAM was enough)
$MK -j10 Image modules dtbs

# 5. Out-of-tree modules: e850-vbus (USB device port, no PDIC on this board) and e850-cpuhp (hotplug)
for n in e850-vbus e850-cpuhp; do
    rm -rf "$O/ext-$n" && mkdir -p "$O/ext-$n"
    cp "$REPO/modules/$n/Kbuild" "$REPO/modules/$n/$n.c" "$O/ext-$n/"
    $MK M="$O/ext-$n" modules
done
ls -l "$O/arch/arm64/boot/Image" "$O"/ext-*/*.ko
echo "modules: $(wc -l < "$O/modules.order")"
