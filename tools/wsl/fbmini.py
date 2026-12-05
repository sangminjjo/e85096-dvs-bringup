"""fbmini.py - Python port of tools/linux510/fbmini.c for Windows (pyusb + libusb-1.0.dll).

The E850-96 Android 10 LK stops answering after unknown getvar queries, which the stock
fastboot sends before every flash (docs/E85096-LINUX510-BOOT.md 7.2, 7.7). This sends only
what it is told to:

    python fbmini.py getvar max-download-size
    python fbmini.py flash boot boot.img
    python fbmini.py flash userdata rootfs-split.simg
    python fbmini.py reboot
"""
import os
import sys

import usb.backend.libusb1
import usb.core
import usb.util

DLL = os.environ.get('LIBUSB_DLL', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libusb-1.0.dll'))
CHUNK = 1024 * 1024


def find():
    be = usb.backend.libusb1.get_backend(find_library=lambda _: DLL)
    if be is None:
        sys.exit('libusb backend not found: %s' % DLL)
    for dev in usb.core.find(find_all=True, backend=be):
        try:
            cfg = dev[0]        # descriptors only: Windows cannot open devices without WinUSB
        except (usb.core.USBError, NotImplementedError, IndexError):
            continue
        for intf in cfg:
            if (intf.bInterfaceClass, intf.bInterfaceSubClass, intf.bInterfaceProtocol) != (0xff, 0x42, 0x03):
                continue
            ep_in = ep_out = None
            for ep in intf:
                if usb.util.endpoint_type(ep.bmAttributes) != usb.util.ENDPOINT_TYPE_BULK:
                    continue
                if usb.util.endpoint_direction(ep.bEndpointAddress) == usb.util.ENDPOINT_IN:
                    ep_in = ep.bEndpointAddress
                else:
                    ep_out = ep.bEndpointAddress
            usb.util.claim_interface(dev, intf.bInterfaceNumber)
            return dev, ep_in, ep_out
    sys.exit('no fastboot device')


def reply(dev, ep_in, timeout_ms):
    """0 on OKAY, ('DATA', n) on DATA, -1 on FAIL or no reply."""
    while True:
        try:
            r = bytes(dev.read(ep_in, 256, timeout_ms)).decode('ascii', 'replace')
        except usb.core.USBError as e:
            print('no reply: %s' % e)
            return -1
        print('< ' + r)
        if r.startswith(('INFO', 'TEXT')):
            continue
        if r.startswith('OKAY'):
            return 0
        if r.startswith('DATA'):
            return ('DATA', int(r[4:], 16))
        return -1


def command(dev, ep_in, ep_out, cmd, timeout_ms):
    print('> ' + cmd)
    dev.write(ep_out, cmd.encode(), 5000)
    return reply(dev, ep_in, timeout_ms)


def download(dev, ep_in, ep_out, path):
    size = os.path.getsize(path)
    r = command(dev, ep_in, ep_out, 'download:%08x' % size, 5000)
    if r != ('DATA', size):
        sys.exit('download not accepted')
    done = 0
    with open(path, 'rb') as f:
        while done < size:
            buf = f.read(CHUNK)
            n = dev.write(ep_out, buf, 10000)
            if n != len(buf):
                sys.exit('data failed at %d' % done)
            done += n
            sys.stderr.write('\r%d / %d' % (done, size))
    sys.stderr.write('\n')
    return reply(dev, ep_in, 30000)


def main(a):
    if not a:
        sys.exit(__doc__)
    dev, ep_in, ep_out = find()
    if a[0] == 'getvar' and len(a) == 2:
        rc = command(dev, ep_in, ep_out, 'getvar:' + a[1], 5000)
    elif a[0] == 'flash' and len(a) == 3:
        rc = download(dev, ep_in, ep_out, a[2])
        if rc == 0:
            rc = command(dev, ep_in, ep_out, 'flash:' + a[1], 600000)
    elif a[0] == 'reboot' and len(a) == 1:
        rc = command(dev, ep_in, ep_out, 'reboot', 5000)
    else:
        sys.exit(__doc__)
    sys.exit(0 if rc == 0 else 1)


if __name__ == '__main__':
    main(sys.argv[1:])
