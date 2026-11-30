#!/usr/bin/env bash
# Run the portable mixer on a Linux GeForce desktop. With no arguments, build
# the services and start (or update) the show. Other Compose commands pass through.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
stack="$repo/docker-compose/mixer/deploy/l4/stack.sh"
export MIXER_INSTANCE_TYPE=geforce
export DMA_BROWSER_WINDOWS_PER_PROCESS="${DMA_BROWSER_WINDOWS_PER_PROCESS:-8}"
export WITH_MXL="${WITH_MXL:-0}"
export MIXER_STACK_ENV_FILE=/dev/null
# The host UID owns the directory. The mixer container creates the socket files.
export MIXER_DMABUF_MONITOR_DIR=/media/.desktop-monitors
export COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-avplumber-mixer-desktop}"
export MIXER_IMAGE_PREFIX="${MIXER_IMAGE_PREFIX:-avplumber-mixer-desktop}"
# The page has no password: only this machine reaches it unless MIXER_PUBLIC_BIND=0.0.0.0.
export MIXER_PUBLIC_BIND="${MIXER_PUBLIC_BIND:-127.0.0.1}"

fail() { echo "Desktop mixer: $*" >&2; exit 1; }
# This clone's images run on this machine's GPU 0: every build compiles the CUDA kernels for it
# alone, not for every generation a portable image carries. MIXER_CUDA_NATIVE_ARCH= (empty)
# builds the portable set; so does a host without nvidia-smi or whose nvidia-smi gives no compute
# capability ("[N/A]").
if [[ -z ${MIXER_CUDA_NATIVE_ARCH+set} ]] &&
        cap=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader 2>/dev/null) &&
        [[ $cap =~ ^[[:space:]]*([0-9]+)\.([0-9]+)[[:space:]]*$ ]]; then
    export MIXER_CUDA_NATIVE_ARCH="${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
fi

source "$repo/demos/mixer/desktop/session.sh"
# The show keeps its media directory. The desktop entry starts `app` without the MIXER_MEDIA_DIR the
# show was started with, and the GUI reads the show's monitors there; a rerun without it would move
# the show to another, empty directory. An explicit MIXER_MEDIA_DIR moves the show, except for `app`.
read -r show_running show_media <<< "$(show_media_dir)" || true
if [[ ${1:-} == app && $show_running == true && -n $show_media ]]; then
    [[ -z ${MIXER_MEDIA_DIR:-} || $MIXER_MEDIA_DIR -ef $show_media ]] ||
        echo "Desktop mixer: the show runs on $show_media; MIXER_MEDIA_DIR=$MIXER_MEDIA_DIR does not apply to app" >&2
    MIXER_MEDIA_DIR=$show_media
fi
export MIXER_MEDIA_DIR="${MIXER_MEDIA_DIR:-${show_media:-$repo/media/desktop}}"
export MIXER_MONITOR_DIR="$MIXER_MEDIA_DIR/.desktop-monitors"
export MIXER_DESKTOP_GUI_COMPOSE=1
export MIXER_GUI_SECCOMP="$repo/demos/mixer/desktop/seccomp/chromium.json"

check_host() {
    # Driver R615+, NVDEC/NVENC, EGL/GBM, modeset, Docker, Compose and the NVIDIA runtime, each with its fix.
    # MIXER_SKIP_HOST_CHECK=1 starts anyway, for a host whose layout the check does not know.
    [[ ${MIXER_SKIP_HOST_CHECK:-0} == 1 ]] || "$repo/docker-compose/mixer/host-setup.sh" check ||
        fail "fix the items above (docker-compose/mixer/host-setup.sh install sets up Ubuntu), then rerun;" \
             "MIXER_SKIP_HOST_CHECK=1 starts anyway"
    local info pci driver name free render
    info="$(nvidia-smi -i 0 --query-gpu=pci.bus_id,driver_version,name,memory.free,compute_cap --format=csv,noheader,nounits)" ||
        fail "nvidia-smi could not query GPU 0"
    IFS=, read -r pci driver name free cap <<< "$info"
    driver=${driver// /}
    cap=${cap// /}
    # nvidia-smi uses an eight-digit PCI domain; Linux sysfs uses four digits.
    pci=${pci,,}
    local -a nodes=(/sys/bus/pci/devices/"${pci: -12}"/drm/renderD*)
    render="${WLR_RENDER_DRM_DEVICE:-/dev/dri/${nodes[0]##*/}}"
    [[ -c "$render" ]] || fail "no NVIDIA DRM render node for GPU 0 ($pci); check nvidia-drm modesetting"
    export WLR_RENDER_DRM_DEVICE="$render"
    # Janus skips loopback when gathering ICE candidates, even for a local viewer.
    if [[ -z "${JANUS_HOST_IP:-}" ]]; then
        command -v ip >/dev/null || fail "install iproute2 or set JANUS_HOST_IP to the desktop's LAN address"
        local interface
        interface=$(ip -4 route show default | awk '!dev {for (i=1; i<NF; ++i) if ($i=="dev") dev=$(i+1)} END {print dev}')
        if [[ -n "$interface" ]]; then
            JANUS_HOST_IP=$(ip -o -4 addr show dev "$interface" scope global | awk 'NR==1 {split($4,a,"/"); print a[1]}')
        fi
    fi
    [[ -n "${JANUS_HOST_IP:-}" && "$JANUS_HOST_IP" != 127.* ]] ||
        fail "set JANUS_HOST_IP to a non-loopback IPv4 address on the desktop for WebRTC previews"
    export JANUS_HOST_IP
    echo "GPU ${name# } (compute $cap), driver $driver, ${free# } MiB free, render node $render; kernels for ${MIXER_CUDA_NATIVE_ARCH:+sm_}${MIXER_CUDA_NATIVE_ARCH:-every GPU generation}"
    echo "Janus WebRTC address: $JANUS_HOST_IP"
}

# Build the services and start (or update) the show; $1 (auto, on or off) selects the desktop app.
start_show() {
    check_host
    mkdir -p -m 700 "$MIXER_MONITOR_DIR"
    if configure_gui "$1"; then
        export COMPOSE_PROFILES="${COMPOSE_PROFILES:+$COMPOSE_PROFILES,}desktop-gui"
        # The app shows every AUX bus from the GPU: no encoder for them. MIXER_LOCAL_PREVIEWS=0
        # keeps their WebRTC streams, for a browser beside the app.
        export MIXER_LOCAL_PREVIEWS="${MIXER_LOCAL_PREVIEWS:-1}"
        echo "Opening the mixer on the local $MIXER_GUI_PLATFORM desktop."
    fi
    "$stack" build
    "$stack" up -d --no-build
    if [[ -n ${MIXER_GUI_PLATFORM:-} && ${COMPOSE_PROFILES:-} == *desktop-gui* ]]; then
        echo "Use Mixer → Setup for settings and Window → Processing Graph for live timing."
    else
        echo "To attach the desktop app later, run ./demos/mixer/desktop.sh app from a graphical login."
    fi
    echo "Open http://127.0.0.1:${MIXER_PUBLIC_PORT:-7681}/setup/ for media preparation and mixer status."
}

case "${1:-}" in
    app)
        # One click: the desktop entry starts the show too when it does not run.
        [[ $show_running == true ]] || { start_show on; exit; }
        check_host
        configure_gui on
        mkdir -p -m 700 "$MIXER_MONITOR_DIR"
        "$stack" build desktop-gui
        exec "$stack" up -d --no-deps desktop-gui
        ;;
    check) check_host; "$stack" config --quiet ;;
    smoke) check_host; exec "$stack" "$@" ;;
    "") start_show "${MIXER_DESKTOP_UI:-auto}" ;;
    up|start|restart|run) check_host; mkdir -p -m 700 "$MIXER_MONITOR_DIR"; exec "$stack" "$@" ;;
    down|stop) exec "$stack" --profile desktop-gui "$@" ;;
    *) exec "$stack" "$@" ;;
esac
