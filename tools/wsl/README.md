# Windows 11 + WSL2에서 E850-96 OV5647 Debian 이미지 만들기와 굽기

Mac과 Docker 없이 **Windows 11 + WSL2 Ubuntu**만으로 vendor 5.10 커널과 Debian 12 rootfs를 만들고, 출고 상태의 Android 10 보드를 OV5647 실시간 영상까지 바꾼 절차다. 기록과 측정값은 [docs/E85096-LINUX510-BOOT.md 11.50](../../docs/E85096-LINUX510-BOOT.md)에 있다(2026-12-05, Ubuntu 26.04).

**주의:** 굽기는 보드의 `boot`와 `userdata` 파티션을 덮어쓴다. Android 사용자 데이터가 지워진다. 굽기 전에 4번 백업을 꼭 한다.

| 파일 | 실행 위치 | 하는 일 |
|---|---|---|
| `kernel-build.sh` | WSL | 커널 소스와 clang 받기, 저장소 패치, 설정 합치기, Image/modules/dtbs, `e850-vbus`·`e850-cpuhp` |
| `e850-linux.fragment` | | 추가 설정: DEVTMPFS, VT/fbcon, BTF 끄기 |
| `wslify.sh` | WSL | `tools/linux510/build-bootimg.sh`, `build-rootfs.sh`(Docker용)의 WSL용 사본을 만든다 |
| `fbmini.py` | Windows Python | `fbmini.c`의 pyusb판. 이 LK에 `getvar` 질문을 보내지 않고 굽는다 |
| `acmw.py` | Windows Python | `tools/host/acm.py`의 pyserial판. USB ACM(COMx) 셸에 명령 보내기 |
| `fbgrab.py` | 보드 | HDMI 화면(`/dev/fb0`)을 `/tmp/hdmi.ppm`으로 저장 |

## 1. WSL 패키지 (한 번, 별도 Ubuntu 창에서)

```sh
sudo apt-get update && sudo apt-get install -y bison flex cpio bc libssl-dev libelf-dev debootstrap \
    qemu-user qemu-user-binfmt binfmt-support android-sdk-libsparse-utils e2fsprogs device-tree-compiler fakeroot
```

- Ubuntu 26.04에는 `qemu-user-static`이 없다. 대신 `qemu-user`와 `qemu-user-binfmt`를 설치한다.
- Claude Code의 `!` 명령으로는 sudo 비밀번호를 입력할 수 없다. 별도 터미널에서 실행한다.

## 2. 커널

```sh
sh tools/wsl/kernel-build.sh            # ~/e850-build 에 kernel/, clang-r450784e/, out/
```

## 3. 부트 이미지와 rootfs

```sh
sh tools/wsl/wslify.sh                                         # arm64 busybox도 받는다
python3 tools/linux510/wifi-fw-linaro.py ~/e850-build/rootfs-out/wifi-a13.tgz   # 선택: Wi-Fi 펌웨어
fakeroot sh ~/e850-build/build-bootimg-wsl.sh root=PARTLABEL=userdata        # -> ~/e850-build/boot-ov5647/boot.img
sudo sh ~/e850-build/build-rootfs-wsl.sh                                     # 별도 터미널, 약 10분
python3 tools/linux510/resparse.py ~/e850-build/rootfs-out/rootfs.simg ~/e850-build/rootfs-out/rootfs-split.simg
```

- 4번 백업의 `mmcblk0p15.img.gz`가 `~/e850-build/android10-backup/`에 있으면 initramfs에 함께 들어간다(`restore-android`). 그러니 4번 백업을 bootimg 빌드보다 먼저 해 두는 것이 좋다.

## 4. Android 10 백업 (root adb, 읽기만)

Windows의 `adb.exe`는 WSL에서 그대로 실행된다. 예를 들어 scrcpy(winget)를 설치하면 `adb.exe`가 PATH에 들어간다.

```sh
mkdir -p ~/e850-build/android10-backup && cd ~/e850-build/android10-backup
for p in boot dtbo vbmeta misc; do adb.exe exec-out "dd if=/dev/block/by-name/$p bs=1M 2>/dev/null" > $p.img; done
adb.exe exec-out "dd if=/dev/block/mmcblk0 bs=512 count=34 2>/dev/null" > gpt-head.img
adb.exe shell 'sha256sum /dev/block/by-name/boot'; sha256sum boot.img          # 같아야 한다
gzip -k -9 boot.img && cp boot.img.gz mmcblk0p15.img.gz
```

## 5. 굽기 (Windows)

1. `boot.img`, `rootfs-split.simg`, `fbmini.py`, `acmw.py`, `libusb-1.0.dll`을 Windows 폴더(예: `C:\Users\<me>\e850-flash`)에 복사한다. `libusb-1.0.dll`은 scrcpy 폴더에 있다.
2. Windows Python에 `pip install --user pyusb pyserial`을 한다.
3. `adb.exe reboot bootloader`로 LK fastboot에 들어간다. Windows에 `Exynos3830 LK Bootloader`(USB ID `18D1 0002`)가 **오류 상태**로 보이면 드라이버를 설치한다.
   - [Zadig](https://zadig.akeo.ie)를 실행하고 Options → List All Devices를 켠다.
   - 그 장치를 고르고, 드라이버를 WinUSB로 두고 Install Driver를 누른다(관리자 권한 필요).
   - 다른 장치를 고르지 않도록 주의한다.
4. 굽는다.
   ```text
   python fbmini.py getvar max-download-size     # < OKAY805306368
   python fbmini.py flash boot boot.img
   python fbmini.py flash userdata rootfs-split.simg   # 약 1분
   python fbmini.py reboot
   ```
   - `fastboot.exe flash`는 쓰지 않는다. 이 LK는 `getvar product` 같은 질문에 멈추고, 그러면 전원을 껐다 켜야 한다.

## 6. 부팅 뒤

- Windows에 `E850-96` composite 장치가 보이고, ACM이 COM 포트로 잡힌다(이번에는 COM5).
  ```text
  python acmw.py COM5 "uname -r; cat /etc/debian_version"
  python acmw.py COM5 "modprobe fimc-is && modprobe is-cis-ov5647; dmesg | grep cis_ov5647_probe"
  python acmw.py COM5 "systemd-run --unit=ovlive /usr/local/bin/ov5647-cap.py --live -n 0 -b 8"
  ```
- HDMI 모니터에 실시간 영상이 나온다(50~56 fps). 끄려면 `systemctl stop ovlive`를 한다.
- 브라우저로 보기: 보드에서 `python3 /var/tmp/ovweb.py --port 8080 --allow <PC 주소>`를 실행하고, `http://<보드>:8080/`을 연다.
  - 기본은 HDMI 화면 메모리를 찍어 640×480 PNG로 보낸다. YOLO 박스도 보인다.
  - `--shm /dev/shm/ovframe`을 주면 `ov5647-cap.py --live --share /dev/shm/ovframe`이 쓰는 320×240 카메라 프레임을 바로 보낸다. 픽셀 수가 1/4이고 HDMI를 거치지 않는다. YOLO 박스는 없다.
  - 응답마다 `Server-Timing`(grab: 프레임 복사, png: 압축, ms)을 붙인다. 브라우저 F12 → Network → Timing에서 보인다. `--bench`는 같은 값을 10장 평균으로 출력한다.
- 화면을 PC로 가져오려면 `fbgrab.py`를 보드의 `/var/tmp`에 둔다. 그다음 `python3 /var/tmp/fbgrab.py; gzip -c /tmp/hdmi.ppm | base64 -w 76`의 출력을 받아 PC에서 `base64 -d | gunzip`으로 푼다. 한 줄로 길게 보내면 잘리므로 76자 줄로 나눈다.
- 되돌리기: LK fastboot에서 `fbmini.py flash boot android10-backup\boot.img`를 한다(userdata는 이미 지워졌다).
