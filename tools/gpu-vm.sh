#!/usr/bin/env bash
# A Nebius GPU VM of this repo's own, apart from any other project's VM.
#   tools/gpu-vm.sh up      create it (spot) if absent, start it if stopped; print lab@IP once ssh answers
#   tools/gpu-vm.sh status  state and lab@IP
#   tools/gpu-vm.sh down    delete it and its boot disk
# NAME (insystem-gpu), TYPE (gpu-h200-sxm/1gpu-16vcpu-200gb), KEY (~/.ssh/lab_ed25519.pub) override.
# The VM powers itself off 12 hours after boot.
set -euo pipefail
NAME=${NAME:-insystem-gpu}
TYPE=${TYPE:-gpu-h200-sxm/1gpu-16vcpu-200gb}
KEY=${KEY:-$HOME/.ssh/lab_ed25519.pub}
NEBIUS=$(command -v nebius || echo "$HOME/.nebius/bin/nebius")

# The instance named NAME as JSON, or nothing.
instance() {
  "$NEBIUS" compute instance list --format json | python3 -c '
import json, sys
items = json.load(sys.stdin).get("items") or []
hit = [i for i in items if i["metadata"]["name"] == sys.argv[1]]
print(json.dumps(hit[0]) if hit else "")' "$NAME"
}

# "STATE ID IP" of the instance.
describe() {
  instance | python3 -c '
import json, sys
t = sys.stdin.read().strip()
if not t:
    print("absent - -"); sys.exit()
i = json.loads(t); s = i.get("status") or {}
ips = [(n.get("public_ip_address") or {}).get("address", "") for n in s.get("network_interfaces") or []]
ip = next((a.split("/")[0] for a in ips if a), "-")
print(str(s.get("state", "?")).lower(), i["metadata"]["id"], ip)'
}

case ${1:-} in
  up)
    read -r state id ip < <(describe)
    if [ "$state" = absent ]; then
      subnet=$("$NEBIUS" vpc subnet list --format json | python3 -c 'import json,sys; print(json.load(sys.stdin)["items"][0]["metadata"]["id"])')
      user_data=$(printf '#cloud-config\nusers:\n  - name: lab\n    sudo: ALL=(ALL) NOPASSWD:ALL\n    shell: /bin/bash\n    ssh_authorized_keys:\n      - %s\nruncmd:\n  - [shutdown, -P, "+720"]\n' "$(cat "$KEY")")
      "$NEBIUS" compute instance create --name "$NAME" \
        --resources-platform "${TYPE%%/*}" --resources-preset "${TYPE#*/}" \
        --boot-disk-managed-disk-name "$NAME-boot" --boot-disk-managed-disk-type network_ssd \
        --boot-disk-managed-disk-size-gibibytes 400 \
        --boot-disk-managed-disk-source-image-family-image-family ubuntu24.04-cuda13.0 \
        --boot-disk-attach-mode READ_WRITE \
        --network-interfaces "[{\"name\":\"eth0\",\"ip_address\":{},\"public_ip_address\":{},\"subnet_id\":\"$subnet\"}]" \
        --cloud-init-user-data "$user_data" \
        --follows-spot-price --preemptible-on-preemption stop --recovery-policy fail >/dev/null
    elif [ "$state" = stopped ]; then
      "$NEBIUS" compute instance start "$id" >/dev/null
    fi
    for _ in $(seq 1 90); do
      read -r state id ip < <(describe)
      if [ "$ip" != - ] && ssh -i "${KEY%.pub}" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 "lab@$ip" true 2>/dev/null; then
        echo "lab@$ip"
        exit 0
      fi
      sleep 10
    done
    echo "$NAME: no ssh after 15 minutes ($state $ip)" >&2
    exit 1
    ;;
  status)
    read -r state id ip < <(describe)
    echo "$NAME $state lab@$ip"
    ;;
  down)
    read -r state id ip < <(describe)
    [ "$state" = absent ] || "$NEBIUS" compute instance delete "$id" >/dev/null
    echo "$NAME deleted"
    ;;
  *)
    sed -n '2,8p' "$0"
    exit 2
    ;;
esac
