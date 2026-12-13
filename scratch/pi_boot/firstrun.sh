#!/bin/bash
set +e
id -u pi >/dev/null 2>&1 || useradd -m -s /bin/bash pi
echo "pi:raspberry" | chpasswd
usermod -aG sudo,adm,dialout,cdrom,audio,video,plugdev,games,users,input,netdev,gpio,i2c,spi pi 2>/dev/null || true
echo "pi ALL=(ALL) NOPASSWD: ALL" > /etc/sudoers.d/010_pi-nopasswd
chmod 0440 /etc/sudoers.d/010_pi-nopasswd

mkdir -p /home/pi/.ssh
echo "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICgpBoeDtFefW/gmZgHY9JCwwXMNfPnQeickrnjwG+uW amrisha zafreen@LAPTOP-D0EE0M50" > /home/pi/.ssh/authorized_keys
chown -R pi:pi /home/pi/.ssh
chmod 700 /home/pi/.ssh
chmod 600 /home/pi/.ssh/authorized_keys

systemctl enable ssh
systemctl start ssh

sed -i 's| systemd.run=/boot/firmware/firstrun.sh systemd.run_success_action=reboot systemd.unit=kernel-command-line.target||g' /boot/firmware/cmdline.txt 2>/dev/null || true
rm -f /boot/firmware/firstrun.sh /boot/firstrun.sh
exit 0
