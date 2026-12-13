import os
import shutil

os.makedirs("scratch/pi_boot", exist_ok=True)

firstrun = """#!/bin/bash
set +e
id -u pi >/dev/null 2>&1 || useradd -m -s /bin/bash pi
echo "pi:raspberry" | chpasswd
usermod -aG sudo,adm,dialout,cdrom,audio,video,plugdev,games,users,input,netdev,gpio,i2c,spi pi 2>/dev/null || true
echo "pi ALL=(ALL) NOPASSWD: ALL" > /etc/sudoers.d/010_pi-nopasswd
chmod 0440 /etc/sudoers.d/010_pi-nopasswd

systemctl enable ssh
systemctl start ssh

raspi-config nonint do_wifi_country IN 2>/dev/null || true
rfkill unblock wifi 2>/dev/null || true
cat >/etc/NetworkManager/system-connections/Amrishawifi.nmconnection <<'EOF'
[connection]
id=Amrishawifi
type=wifi
autoconnect=true

[wifi]
mode=infrastructure
ssid=Amrishawifi

[wifi-security]
key-mgmt=wpa-psk
psk=61316331

[ipv4]
method=auto

[ipv6]
method=auto
EOF
chmod 600 /etc/NetworkManager/system-connections/Amrishawifi.nmconnection
systemctl restart NetworkManager 2>/dev/null || true

sed -i 's| systemd.run=/boot/firmware/firstrun.sh systemd.run_success_action=reboot systemd.unit=kernel-command-line.target||g' /boot/firmware/cmdline.txt 2>/dev/null || true
rm -f /boot/firmware/firstrun.sh /boot/firstrun.sh
exit 0
"""

with open("scratch/pi_boot/firstrun.sh", "w", newline="\n", encoding="utf-8") as f:
    f.write(firstrun)

with open("F:/cmdline.txt", "r", encoding="utf-8") as f:
    cmdline_orig = f.read().strip()

if "firstrun.sh" not in cmdline_orig:
    cmdline_new = (
        cmdline_orig
        + " systemd.run=/boot/firmware/firstrun.sh systemd.run_success_action=reboot systemd.unit=kernel-command-line.target\n"
    )
else:
    cmdline_new = cmdline_orig + "\n"

with open("scratch/pi_boot/cmdline.txt", "w", newline="\n", encoding="utf-8") as f:
    f.write(cmdline_new)

print("Generated scratch/pi_boot/firstrun.sh and cmdline.txt")
try:
    shutil.copyfile("scratch/pi_boot/firstrun.sh", "F:/firstrun.sh")
    shutil.copyfile("scratch/pi_boot/cmdline.txt", "F:/cmdline.txt")
    print("COPIED DIRECTLY TO F:/")
except Exception as e:
    print("MANUAL COPY NEEDED:", e)
