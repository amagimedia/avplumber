# Sourced by stack.sh. GPU 0's line for demos/mixer/gpu_spec.py (MIXER_GPU), with the memory
# this stack's own running containers hold counted as free.
#
# Setup scales a desktop show by free VRAM. On a redeploy over a running stack the old mixer
# and browsers still hold their memory when stack.sh reads it, and Compose stops them only
# afterwards: a 96-input show on a 16 GB card was cut to 32 inputs. Waiting for the old stack
# to stop would mean taking every service down first, and sizing by total memory minus a fixed
# reserve would ignore what other programs on a desktop hold; the stack's own processes can
# be measured instead. Memory the driver does not attribute to a process is not counted, so
# a miss leaves the show smaller, never larger.

# The cgroup of process $1, which names its container's ID under Docker and Podman alike.
pid_cgroup() { cat "/proc/$1/cgroup" 2>/dev/null; }

# MiB held on GPU 0 by processes in the containers whose full IDs are the arguments. Compute and
# graphics processes alike: --query-compute-apps misses Chromium, which is graphics only.
gpu_held_mib() {
    local held=0 pid mib cgroup id
    while read -r pid mib; do
        cgroup=$(pid_cgroup "$pid") || continue
        for id; do
            if [[ -n $id && $cgroup == *"$id"* ]]; then
                held=$((held + mib))
                break
            fi
        done
    done < <(nvidia-smi -i 0 -q -d PIDS 2>/dev/null | awk '
        /^ *Process ID *:/ { pid = $NF }
        /^ *Used GPU Memory *:/ && pid != "" { if ($(NF-1) ~ /^[0-9]+$/) print pid, $(NF-1); pid = "" }')
    echo "$held"
}

# "name, compute_cap, memory.total, memory.free" as gpu_spec.QUERY asks, free raised by what the
# containers given as arguments hold; nothing when nvidia-smi fails.
gpu_line() {
    local line name cap total free
    line=$(nvidia-smi -i 0 --query-gpu=name,compute_cap,memory.total,memory.free \
        --format=csv,noheader,nounits 2>/dev/null) || return 0
    IFS=, read -r name cap total free <<< "$line"
    if (( $# )) && [[ ${free// /} =~ ^[0-9]+$ ]]; then
        line="$name,$cap,$total, $(( ${free// /} + $(gpu_held_mib "$@") ))"
    fi
    echo "$line"
}
