
BUILD_TYPE = Debug
HAVE_CUDA = 1
HAVE_VAAPI = 0
HAVE_DRM = 0
# Optional bundled deps/features
# Build NvOFFRUC-based frame interpolation node (requires CUDA + Optical_Flow_SDK_5.0.7 headers at build time,
# and libNvOFFRUC.so available at runtime)
HAVE_NVOF_FRUC ?= 1
# Path to NVIDIA Optical Flow SDK root dir (can be overridden by environment)
OPTICAL_FLOW_SDK_DIR_NAME ?= deps/Optical_Flow_SDK_5.0.7
# HAVE_CUDA does not require any system dependencies, but nvcc does
HAVE_NVCC = 0
# The NV12 encoder API used by nvjpeg_enc is unavailable in older CUDA
# toolkits. Enable the node independently from the other CUDA nodes.
HAVE_NVJPEG ?= 0
# nvJPEG2000 is a separate CUDA library (headers + libnvjpeg2k).
HAVE_NVJPEG2K ?= 0
# Shareable CUDA VMM pools require the CUDA Driver API SDK headers.
HAVE_CUDA_VMM_IPC ?= 0
# raw_video_file_cuda reads live MXL flows with libmxl (https://github.com/dmf-mxl/mxl), whose
# grains are v210: it also needs HAVE_CUDA and HAVE_NVCC.
HAVE_MXL ?= 0
ifeq ($(HAVE_MXL),1)
ifneq ($(HAVE_CUDA)$(HAVE_NVCC),11)
$(error HAVE_MXL=1 needs HAVE_CUDA=1 HAVE_NVCC=1)
endif
endif
# Build the retained drawing, tracking and reframing nodes. Model inference and
# its TensorRT flags live in out-of-tree nodes (see EXTRA_NODES_MK below).
# HAVE_TENSORRT and TENSORRT_ROOT are not read here; those fragments read them.
# Optional hardware integrations still use their HAVE_* flags.
# The old split flags remain aliases for downstream build compatibility.
NEURAL_NET_COMMON ?= 0
NEURAL_NET_SPECIFIC ?= 0
# Build only the CUDA draw/overlay nodes (static_text_overlay for the fabric examples).
NEURAL_NET_DRAW ?= 0
NEURAL_NET ?= $(if $(filter 1,$(NEURAL_NET_COMMON) $(NEURAL_NET_SPECIFIC)),1,0)
# Optional OpenTelemetry C++ API/SDK, for the metrics work. Off by default: nothing
# in the engine uses it yet. When 1, the source tree must exist at
# $(OPENTELEMETRY_ROOT) (deps/opentelemetry-cpp) and its libraries must be built
# into $(OPENTELEMETRY_LIB_DIR) (build with its own CMake:
# -DBUILD_TESTING=OFF -DWITH_ABI_VERSION_1=OFF ... see doc/DEVELOPING or the
# upstream README); the link list below covers api+sdk+metrics+trace+logs+common
# +resources. The engine never writes OTel output to stdout: the log lines stay
# AVP_LOG_FORMAT-controlled text/JSON on stderr.
HAVE_OTEL ?= 0
OPENTELEMETRY_ROOT ?= deps/opentelemetry-cpp
OPENTELEMETRY_LIB_DIR ?= /usr/local/lib
ifeq ($(HAVE_OTEL),1)
override CXXFLAGS += -DHAVE_OTEL=1 -I$(OPENTELEMETRY_ROOT)/api/include -I$(OPENTELEMETRY_ROOT)/sdk/include -I$(OPENTELEMETRY_ROOT)/exporters/ostream/include
override LFLAGS += -L$(OPENTELEMETRY_LIB_DIR) -Wl,-rpath,$(OPENTELEMETRY_LIB_DIR)
override LIBS_FLAGS += -lopentelemetry_api -lopentelemetry_sdk -lopentelemetry_common -lopentelemetry_resources -lopentelemetry_trace -lopentelemetry_metrics -lopentelemetry_logs -lopentelemetry_exporter_ostream_metrics -lopentelemetry_exporter_ostream_logs -lopentelemetry_exporter_ostream_trace
endif
# Build libfabric-backed fabric_source/fabric_sink implementations.
HAVE_LIBFABRIC ?= 0
NVCC ?= /usr/local/cuda/bin/nvcc
ifeq ($(HAVE_VAAPI),1)
HAVE_GL = 1
else
HAVE_GL = 0
endif

ifeq ($(BUILD_TYPE),Debug)
OPTIMIZATION_FLAGS = -O0 -ftrapv
else
OPTIMIZATION_FLAGS = -O3 -flto
endif

# macOS provides neither GNU ld's -rdynamic nor libdl, and Homebrew keeps Boost, OpenSSL and curl
# somewhere pkg-config knows. Everything else in this Makefile is POSIX.
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
# Boost.Stacktrace looks for `_GNU_SOURCE`; on Darwin `_Unwind_Backtrace` needs no such macro.
PLATFORM_CXXFLAGS = -DBOOST_STACKTRACE_GNU_SOURCE_NOT_REQUIRED
PLATFORM_LIBS =
# There is no gcc-ar/gcc-ranlib on macOS; clang builds use the toolchain's ar and ranlib.
PLATFORM_AR := $(shell which ar)
PLATFORM_RANLIB := $(shell which ranlib)
# IOSurface hand-off and the Metal compositor (src/metal/*.mm).
override LFLAGS += -framework CoreFoundation -framework IOSurface -framework Metal -framework CoreVideo -framework Foundation
BREW_PREFIX := $(shell brew --prefix 2>/dev/null)
ifneq ($(BREW_PREFIX),)
# -idirafter: Homebrew's headers (and its nlohmann/json) must not shadow the bundled ones.
override CXXFLAGS += -idirafter $(BREW_PREFIX)/include $(shell pkg-config --cflags openssl libcurl 2>/dev/null)
override LFLAGS += -L$(BREW_PREFIX)/lib -Wl,-rpath,$(BREW_PREFIX)/lib $(shell pkg-config --libs openssl libcurl 2>/dev/null)
endif
else
PLATFORM_CXXFLAGS = -rdynamic
PLATFORM_LIBS = -ldl
PLATFORM_AR := $(shell which gcc-ar)
PLATFORM_RANLIB := $(shell which gcc-ranlib)
endif

override CXXFLAGS += -g $(PLATFORM_CXXFLAGS) -fPIC -std=c++17 -Ideps/include -I/usr/local/include -Ideps/cpr/build/cpr_generated_includes $(OPTIMIZATION_FLAGS)
override LFLAGS += -L/usr/local/lib -Wl,-rpath,/usr/local/lib $(OPTIMIZATION_FLAGS)
PYTHON_MODULE_EXTRA_CXXFLAGS = -Ideps/json/single_include -Ideps/pybind11/include -Ideps/pybind11_json/include $(shell python3-config --includes) -fvisibility=hidden
# On Darwin an extension module must leave Python's own symbols to the interpreter that loads it.
PYTHON_MODULE_EXTRA_LFLAGS = $(shell python3-config --ldflags) $(if $(filter Darwin,$(UNAME_S)),-undefined dynamic_lookup)
PKG_CONFIG_PATH := /usr/local/lib/pkgconfig$(if PKG_CONFIG_PATH,:)$(PKG_CONFIG_PATH)

BUILD_DATE_FILE = builddate.h
#SRCDIR = $(dir $(firstword $(MAKEFILE_LIST)))src
SRCDIR = src

NODES_SRC = $(shell find $(SRCDIR)/nodes -maxdepth 1 -name '*.cpp')
PYTHON_NODE_SRCS = $(shell find $(SRCDIR)/nodes/python -maxdepth 1 -name '*.cpp')
# Objective-C++ sources (Metal/VideoToolbox) are macOS-only and listed explicitly: the node glob
# above sees .cpp only.
ifeq ($(UNAME_S),Darwin)
METAL_SRC = $(wildcard $(SRCDIR)/metal/*.mm)
METAL_OBJS = $(patsubst %.mm,objs/%.o,$(METAL_SRC))
endif

# Out-of-tree nodes are injected after the optional CUDA/PTX helpers and built-in
# source lists are defined. See the EXTRA_NODES_MK include near CPPSRC_LIB.

# Python node sources are needed in the node list/factories only for the python_module goal.
ifneq ($(filter python_module,$(MAKECMDGOALS)),)
NODES_SRC += $(PYTHON_NODE_SRCS)
endif
# Fabric transport nodes (fabric_source/fabric_sink fall back to stubs without HAVE_LIBFABRIC).
NODES_SRC += $(shell find $(SRCDIR)/nodes/fabric -maxdepth 1 -name '*.cpp')
# Optional module: decoded clips held in GPU memory (media wipe playback).
NODES_SRC += $(SRCDIR)/nodes/clip_cache/clip_cache.cpp

ifeq ($(NEURAL_NET),1)
NODES_SRC += $(SRCDIR)/nodes/neural_net/tracking/object_tracker.cpp
BYTETRACK_SRC = $(wildcard deps/bytetrack/src/*.cpp)
override CXXFLAGS += -I/usr/include/eigen3 -Ideps/bytetrack/include
NODES_SRC += $(SRCDIR)/nodes/neural_net/reframing/smooth_crop_viewport.cpp
endif

# hwaccel nodes moved from nodes/cuda to nodes/hwaccel
DRM_PRIME_TO_CUDA_SRC = $(SRCDIR)/nodes/hwaccel/drm_prime_to_cuda.cpp
IPC_CUDA_SOURCE_SRC = $(SRCDIR)/nodes/hwaccel/ipc_cuda_source.cpp
IPC_DMABUF_SOURCE_SRC = $(SRCDIR)/nodes/hwaccel/ipc_dmabuf_source.cpp

ifeq ($(EMBED_IN),obs)
NODES_SRC += $(shell find $(SRCDIR)/nodes/obs -maxdepth 1 -name '*.cpp')
override CXXFLAGS += -DEMBED_IN_OBS=1 -I$(LIBOBS_INCLUDE_DIR) -I$(LIBOBS_INCLUDE_DIR)/../deps/glad/include
endif

ifeq ($(BUILD_TYPE),Debug)
NODES_SRC += $(shell find $(SRCDIR)/nodes/debug -maxdepth 1 -name '*.cpp')
override CXXFLAGS += -DSYNCMETER=1
endif

# The python_module goal lists the Python nodes too (NODES_SRC above). It gets its own list so a
# plain build and the module in one tree, in either order, never reuse each other's list: the
# module built after `make build` used to come out without python_node_so and the other Python nodes.
ifneq ($(filter python_module,$(MAKECMDGOALS)),)
nodes_list_file = graph_factory.python.generated.cpp
else
nodes_list_file = graph_factory.generated.cpp
endif
CPPSRC = avplumber.cpp util.cpp avutils.cpp graph_core.cpp graph_mgmt.cpp stats.cpp output_control.cpp instance_shared.cpp hwaccel_mgmt.cpp EventLoop.cpp TickSource.cpp rest_client.cpp mixer/graph_ops.cpp mixer/orchestrator/core.cpp mixer/orchestrator/scene.cpp mixer/orchestrator/cut.cpp mixer/orchestrator/fade.cpp mixer/orchestrator/wipe.cpp mixer/orchestrator/move.cpp mixer/transition_control.cpp mixer/backends/cuda/transition_control.cpp
DEPS_LIBS = deps/cpr/build/lib/libcpr.a deps/avcpp/build/src/libavcpp.a
# Python extension links via PYTHON_MODULE_EXTRA_LFLAGS (python3-config; -lpython3 is not a valid soname on many distros).
# Boost.System is header-only since Boost 1.69; Fedora 44 (Boost 1.90) ships no libboost_system stub to link.
LIBS_FLAGS = -lpthread -lcurl -lssl -lcrypto -lboost_thread -lavcodec -lavfilter -lavutil -lavformat -lavdevice -lswscale -lswresample $(PLATFORM_LIBS) -lz

ifeq ($(HAVE_LIBFABRIC),1)
override CXXFLAGS += -DHAVE_LIBFABRIC=1
override LIBS_FLAGS += -lfabric
else
override CXXFLAGS += -DHAVE_LIBFABRIC=0
endif

ifeq ($(HAVE_JACK),1)
NODES_SRC += $(shell find $(SRCDIR)/nodes/jack -maxdepth 1 -name '*.cpp')
override CXXFLAGS += -DHAVE_JACK=1
override LIBS_FLAGS += -ljack
endif

# CUDA module image build.
#
# Default to fatbin so one recorder image carries native SASS for the GPU
# generations we deploy today: Turing/T4 (sm_75), Ampere/A100 (sm_80),
# Ampere/A10 (sm_86), and Ada/L4 (sm_89). A PTX fallback for the highest
# configured arch remains embedded for newer compatible drivers. The generated
# file/header names keep the historical .ptx.h and *_ptx symbols because all
# loaders already pass these bytes to cuModuleLoadDataEx(), which accepts PTX,
# cubin, and fatbin images.
#
# CUDA_FATBIN_PTX_SASS_ARCHS get machine code compiled from that PTX instead of
# a front-end pass of their own: the code the driver would JIT-compile from it,
# without the first-start stall (cuda_rect_scale.cu takes ~55 s to JIT on an
# RTX 5080, until the kernel changes). It costs one ptxas run per kernel and arch.
# sm_120 serves desktop and workstation Blackwell (RTX 50, RTX PRO); sm_121 runs
# it too. Other newer GPUs still JIT the PTX. nvcc before 12.8 has no sm_120:
# build with CUDA_FATBIN_PTX_SASS_ARCHS= there.
CUDA_MODULE_IMAGE_FORMAT ?= fatbin
CUDA_FATBIN_ARCHS ?= 75 80 86 89
CUDA_FATBIN_PTX_ARCH ?= 89
CUDA_FATBIN_PTX_SASS_ARCHS ?= 120
# CUDA_NATIVE_ARCH (120 for an RTX 50, 89 for an L4, ...): machine code for that GPU alone, for a
# build that runs where it is built (demos/mixer/desktop.sh); cuda_rect_scale.cu then takes one
# ptxas run instead of five. The compute_$(CUDA_FATBIN_PTX_ARCH) PTX stays, for a newer GPU.
ifneq ($(CUDA_NATIVE_ARCH),)
ifeq ($(shell [ $(CUDA_NATIVE_ARCH) -gt $(CUDA_FATBIN_PTX_ARCH) ] && echo newer),newer)
CUDA_FATBIN_ARCHS :=
CUDA_FATBIN_PTX_SASS_ARCHS := $(CUDA_NATIVE_ARCH)
else
CUDA_FATBIN_ARCHS := $(CUDA_NATIVE_ARCH)
CUDA_FATBIN_PTX_SASS_ARCHS :=
endif
endif
CUDA_FATBIN_GENCODE_FLAGS = $(foreach arch,$(CUDA_FATBIN_ARCHS),-gencode arch=compute_$(arch),code=sm_$(arch)) -gencode arch=compute_$(CUDA_FATBIN_PTX_ARCH),code=compute_$(CUDA_FATBIN_PTX_ARCH) $(foreach arch,$(CUDA_FATBIN_PTX_SASS_ARCHS),-gencode arch=compute_$(CUDA_FATBIN_PTX_ARCH),code=sm_$(arch))

ifeq ($(CUDA_MODULE_IMAGE_FORMAT),fatbin)
CUDA_MODULE_IMAGE_NVCC_FLAGS = -fatbin $(CUDA_FATBIN_GENCODE_FLAGS)
else ifeq ($(CUDA_MODULE_IMAGE_FORMAT),ptx)
CUDA_MODULE_IMAGE_NVCC_FLAGS = -ptx
else
$(error Unsupported CUDA_MODULE_IMAGE_FORMAT=$(CUDA_MODULE_IMAGE_FORMAT); expected fatbin or ptx)
endif

# CUDA kernel build function: compile .cu to a CUDA module image, embed as C header via xxd
# Usage: $(eval $(call ptx_kernel,cu_source,symbol_prefix,dependent_objects))
define ptx_kernel
ALL_PTX_H += objs/$(patsubst %.cu,%.ptx.h,$(1))

objs/$(patsubst %.cu,%.ptx,$(1)): $(1)
	@mkdir -p $$(dir $$@)
	$$(NVCC) $$(CUDA_MODULE_IMAGE_NVCC_FLAGS) -o $$@ $$<

objs/$(patsubst %.cu,%.ptx.h,$(1)): objs/$(patsubst %.cu,%.ptx,$(1))
	@mkdir -p $$(dir $$@)
	@if [ ! -s $$< ]; then echo "Error: CUDA module image $$< is empty or missing" >&2; exit 1; fi
	xxd -i $$< | sed -E 's/unsigned int [a-zA-Z0-9_]*_ptx_len/const unsigned int $(2)_len/; s/unsigned char [a-zA-Z0-9_]*_ptx/const unsigned char $(2)/' > $$@
	@if [ ! -s $$@ ]; then echo "Error: Generated header $$@ is empty" >&2; exit 1; fi

$(3): objs/$(patsubst %.cu,%.ptx.h,$(1))
endef

ALL_PTX_H =

ifeq ($(HAVE_CUDA)$(HAVE_GL)$(HAVE_NVCC),111)
NODES_SRC += $(SRCDIR)/nodes/hwaccel/cuda_to_egl_image.cpp
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/hwaccel/yuv_to_rgba_surface.cu,avpl_yuv_rgba_ptx,objs/src/nodes/hwaccel/cuda_to_egl_image.o))
endif

DRAW_NODES_ENABLED := $(if $(filter 1,$(NEURAL_NET) $(NEURAL_NET_DRAW)),1,0)

ifeq ($(HAVE_CUDA)$(DRAW_NODES_ENABLED),11)
NODES_SRC += $(SRCDIR)/nodes/neural_net/draw/cuda_overlay_base.cpp
NODES_SRC += $(SRCDIR)/nodes/neural_net/draw/draw_bbox.cpp
NODES_SRC += $(SRCDIR)/nodes/neural_net/draw/draw_bbox_labels.cpp
NODES_SRC += $(SRCDIR)/nodes/neural_net/draw/draw_segmask.cpp
NODES_SRC += $(SRCDIR)/nodes/neural_net/draw/draw_keypoints.cpp
NODES_SRC += $(SRCDIR)/nodes/neural_net/draw/draw_text.cpp
NODES_SRC += $(SRCDIR)/nodes/neural_net/draw/draw_trail.cpp
NODES_SRC += $(SRCDIR)/nodes/neural_net/draw/ml_debug.cpp
NODES_SRC += $(SRCDIR)/nodes/neural_net/draw/face_debug_overlay.cpp
NODES_SRC += $(SRCDIR)/nodes/neural_net/draw/static_text_overlay.cpp
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/neural_net/draw/draw_bbox.cu,avpl_draw_bbox_ptx,objs/src/nodes/neural_net/draw/draw_bbox.o))
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/neural_net/draw/draw_text.cu,avpl_draw_text_ptx,objs/src/nodes/neural_net/draw/draw_text.o objs/src/nodes/neural_net/draw/draw_bbox_labels.o objs/src/nodes/neural_net/draw/static_text_overlay.o))
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/neural_net/draw/draw_segmask.cu,avpl_draw_segmask_ptx,objs/src/nodes/neural_net/draw/draw_segmask.o))
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/neural_net/draw/draw_keypoints.cu,avpl_draw_keypoints_ptx,objs/src/nodes/neural_net/draw/draw_keypoints.o))
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/neural_net/draw/draw_trail.cu,avpl_draw_trail_ptx,objs/src/nodes/neural_net/draw/draw_trail.o))
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/neural_net/draw/ml_debug.cu,avpl_ml_debug_ptx,objs/src/nodes/neural_net/draw/ml_debug.o objs/src/nodes/neural_net/draw/face_debug_overlay.o))
# The draw kernels share their item structs and device functions: a kernel image is rebuilt when either changes.
$(foreach kernel,draw_bbox draw_text draw_keypoints draw_trail ml_debug,objs/$(SRCDIR)/nodes/neural_net/draw/$(kernel).ptx): \
	$(SRCDIR)/nodes/neural_net/draw/draw_batch_shared.hpp $(SRCDIR)/nodes/neural_net/draw/draw_primitives.cuh
endif

ifeq ($(HAVE_CUDA)$(HAVE_NVCC),11)
NODES_SRC += $(SRCDIR)/nodes/hwaccel/cuda_to_v210.cpp
NODES_SRC += $(SRCDIR)/nodes/hwaccel/packed_to_cuda.cpp
NODES_SRC += $(SRCDIR)/nodes/hwaccel/host_to_cuda.cpp
NODES_SRC += $(SRCDIR)/nodes/hwaccel/cuda_alpha_layer.cpp
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/hwaccel/v210_pack.cu,avpl_v210_pack_ptx,objs/src/nodes/hwaccel/cuda_to_v210.o objs/src/nodes/hwaccel/raw_video_file_cuda.o objs/src/nodes/hwaccel/packed_to_cuda.o))
objs/$(SRCDIR)/nodes/hwaccel/v210_pack.ptx: $(SRCDIR)/nodes/hwaccel/pack_helpers.cuh
# host_to_cuda and cuda_alpha_layer (the mixer's alpha inputs): any decoder's
# layout, or a key and fill pair, to the alpha layer.
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/hwaccel/alpha_convert.cu,avpl_alpha_convert_ptx,objs/src/nodes/hwaccel/host_to_cuda.o objs/src/nodes/hwaccel/cuda_alpha_layer.o))
objs/$(SRCDIR)/nodes/hwaccel/alpha_convert.ptx: $(SRCDIR)/nodes/hwaccel/alpha_convert_table.h $(SRCDIR)/nodes/hwaccel/pack_helpers.cuh $(SRCDIR)/nodes/hwaccel/graphic_color.h
# CudaPinnedUploader's unpack of packed pictures: v210, which raw_video_file_cuda offers as
# pixel_format v210, and UYVY and RGB, which is all packed_to_cuda does.
override CXXFLAGS += -DHAVE_V210_KERNELS=1
ifeq ($(HAVE_MXL),1)
override CXXFLAGS += -DHAVE_MXL=1
override LIBS_FLAGS += -lmxl
endif
override CXXFLAGS += -DHAVE_CUDA_RECT_SCALE=1
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/hwaccel/cuda_rect_scale.cu,avpl_rect_scale_ptx,objs/src/nodes/hwaccel/cuda_rect_draw.o))
objs/$(SRCDIR)/nodes/hwaccel/cuda_rect_scale.ptx: $(SRCDIR)/nodes/hwaccel/cuda_rect_table.h $(SRCDIR)/nodes/hwaccel/graphic_color.h $(SRCDIR)/nodes/hwaccel/cuda_rect_affine.cuh
NODES_SRC += $(SRCDIR)/nodes/scene_cut/luma_diff.cpp
NODES_SRC += $(SRCDIR)/nodes/scene_cut/hog_diff.cpp
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/scene_cut/luma_diff.cu,avpl_luma_diff_ptx,objs/src/nodes/scene_cut/luma_diff.o))
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/scene_cut/hog_diff.cu,avpl_hog_diff_ptx,objs/src/nodes/scene_cut/hog_diff.o))
endif

CUDA_ROOT ?= /usr/local/cuda
ifeq ($(HAVE_CUDA),1)
NODES_SRC += $(IPC_CUDA_SOURCE_SRC)
NODES_SRC += $(SRCDIR)/nodes/hwaccel/raw_video_file_cuda.cpp
NODES_SRC += $(SRCDIR)/nodes/hwaccel/cuda_rect_overlay.cpp
NODES_SRC += $(SRCDIR)/nodes/hwaccel/cuda_transform.cpp
NODES_SRC += $(SRCDIR)/nodes/hwaccel/cuda_rect_draw.cpp
override CPPSRC += cuda.cpp timeline_cuda.cpp
override CXXFLAGS += -DHAVE_CUDA=1 -Iobjs -I$(CUDA_ROOT)/include -I$(CUDA_ROOT)/targets/x86_64-linux/include
override LFLAGS += -L$(CUDA_ROOT)/targets/x86_64-linux/lib -Wl,-rpath,$(CUDA_ROOT)/targets/x86_64-linux/lib
override DEPS_LIBS += deps/cuda_loader/cuda_drvapi_dynlink.o
objs/$(SRCDIR)/timeline_cuda.o: override CXXFLAGS += -Ideps/cuda_loader
else
# The mixer's compositor nodes draw with cuda_rect_draw.
NODES_SRC := $(filter-out $(SRCDIR)/nodes/mixer_compositor.cpp $(SRCDIR)/nodes/mixer_keyer.cpp,$(NODES_SRC))
endif

ifeq ($(HAVE_CUDA_VMM_IPC),1)
ifneq ($(HAVE_CUDA),1)
$(error HAVE_CUDA_VMM_IPC=1 requires HAVE_CUDA=1)
endif
objs/src/nodes/mixer_compositor.o: override CXXFLAGS += -DHAVE_CUDA_VMM_IPC=1
NODES_SRC += $(SRCDIR)/nodes/hwaccel/cuda_ipc.cpp
override CPPSRC += nodes/hwaccel/CudaVmmMemory.cpp
# The VMM adapter uses the CUDA SDK headers, while existing nodes use the bundled loader.
objs/src/nodes/hwaccel/CudaVmmMemory.o: override CXXFLAGS += -fno-lto
endif

ifeq ($(HAVE_CUDA)$(HAVE_NVJPEG),11)
ifneq (,$(wildcard $(SRCDIR)/nodes/nvjpeg_enc.cpp))
override LIBS_FLAGS += -lnvjpeg -lcudart
endif
else
NODES_SRC := $(filter-out $(SRCDIR)/nodes/nvjpeg_enc.cpp,$(NODES_SRC))
endif

ifeq ($(HAVE_CUDA)$(HAVE_NVJPEG2K),11)
ifneq (,$(wildcard $(SRCDIR)/nodes/nvjpeg2k_enc.cpp))
override CXXFLAGS += -DHAVE_NVJPEG2K=1
override LIBS_FLAGS += -lnvjpeg2k -lcudart
endif
else
NODES_SRC := $(filter-out $(SRCDIR)/nodes/nvjpeg2k_enc.cpp $(SRCDIR)/nodes/nvjpeg2k_dec.cpp,$(NODES_SRC))
endif

# NvOFFRUC (Frame Rate Up-Conversion) node, built only when headers are present
ifeq ($(HAVE_CUDA)$(HAVE_NVOF_FRUC)$(NEURAL_NET),111)
ifneq (,$(wildcard $(OPTICAL_FLOW_SDK_DIR_NAME)/NvOFFRUC/Interface/NvOFFRUC.h))
NODES_SRC += $(SRCDIR)/nodes/neural_net/nvof/nvof_fruc.cpp
override CXXFLAGS += -DHAVE_NVOF_FRUC=1 -I$(OPTICAL_FLOW_SDK_DIR_NAME)/NvOFFRUC/Interface
else
override CXXFLAGS += -DHAVE_NVOF_FRUC=0
endif
endif

# CudaCameraMotion node — NVOF dense optical-flow camera path (Phase 2).
# Built when HAVE_NVOF=1 + CUDA + the dense-API headers are vendored.
# libnvidia-opticalflow.so is driver-provided and dlopen'd lazily at runtime
# (see cuda_camera_motion.cpp) rather than linked, so the built binary/module
# still loads and runs on non-GPU hosts (NO_GPU).
HAVE_NVOF ?= 0
HAVE_OPENCV ?= 0
NVOF_DENSE_HEADERS = $(OPTICAL_FLOW_SDK_DIR_NAME)/NvOFInterface/nvOpticalFlowCuda.h
ifeq ($(HAVE_CUDA)$(HAVE_NVOF),11)
ifneq (,$(wildcard $(NVOF_DENSE_HEADERS)))
NODES_SRC += $(SRCDIR)/nodes/scene_cut/cuda_camera_motion.cpp
override CXXFLAGS += -DHAVE_NVOF=1 -I$(OPTICAL_FLOW_SDK_DIR_NAME)/NvOFInterface
ifeq ($(HAVE_NVCC),1)
override CXXFLAGS += -DHAVE_CCM_GPU_IRLS=1
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/scene_cut/cuda_camera_motion.cu,avpl_camera_motion_ptx,objs/src/nodes/scene_cut/cuda_camera_motion.o))
else
override CXXFLAGS += -DHAVE_CCM_GPU_IRLS=0
endif
ifeq ($(HAVE_OPENCV),1)
OPENCV4_CFLAGS := $(shell pkg-config --cflags opencv4 2>/dev/null)
OPENCV4_LIBS := $(shell pkg-config --libs opencv4 2>/dev/null)
ifeq ($(strip $(OPENCV4_CFLAGS)$(OPENCV4_LIBS)),)
$(error HAVE_OPENCV=1 but pkg-config opencv4 is unavailable)
endif
override CXXFLAGS += -DHAVE_OPENCV=1 $(OPENCV4_CFLAGS)
override LIBS_FLAGS += $(OPENCV4_LIBS)
else
override CXXFLAGS += -DHAVE_OPENCV=0
endif
else
$(warning HAVE_NVOF=1 but dense headers missing at $(NVOF_DENSE_HEADERS); skipping cuda_camera_motion)
endif
endif

ifeq ($(HAVE_DRM),1)
NODES_SRC += $(IPC_DMABUF_SOURCE_SRC)
endif

ifeq ($(HAVE_DRM)$(HAVE_GL),11)
NODES_SRC += $(SRCDIR)/nodes/hwaccel/drm_prime_to_egl_image.cpp
endif

# drm_prime_to_cuda requires CUDA + GL + DRM
ifeq ($(HAVE_CUDA)$(HAVE_GL)$(HAVE_DRM),111)
NODES_SRC += $(DRM_PRIME_TO_CUDA_SRC)
endif

# Cached EGLImage input sampled directly by a CUDA overlay kernel.
ifeq ($(HAVE_CUDA)$(HAVE_GL)$(HAVE_DRM)$(HAVE_NVCC),1111)
NODES_SRC += $(SRCDIR)/nodes/hwaccel/ipc_dmabuf_sink.cpp
NODES_SRC += $(SRCDIR)/nodes/hwaccel/egl_image_cuda_overlay.cpp
$(eval $(call ptx_kernel,$(SRCDIR)/nodes/hwaccel/egl_image_cuda_overlay.cu,avpl_egl_cuda_overlay_ptx,objs/src/nodes/hwaccel/egl_image_cuda_overlay.o))
endif

ifeq ($(HAVE_VAAPI),1)
override CXXFLAGS += -DHAVE_VAAPI=1
override LIBS_FLAGS += -lva
endif

ifeq ($(HAVE_GL),1)
override CXXFLAGS += -DHAVE_GL=1
override LIBS_FLAGS += -lGL -lEGL -lGLESv2
endif

# Downstream projects can inject node sources without forking. A fragment passed
# through EXTRA_NODES_MK may use ptx_kernel() and add sources/include directories.
# Direct EXTRA_NODES_SRC/EXTRA_NODES_INCLUDES arguments remain supported.
# generate_node_list is path-agnostic, so DECLNODE() macros in external sources
# are registered automatically.
ifneq ($(strip $(EXTRA_NODES_MK)),)
include $(EXTRA_NODES_MK)
endif
NODES_SRC += $(EXTRA_NODES_SRC)
override CXXFLAGS += $(addprefix -I,$(EXTRA_NODES_INCLUDES))

EXE = avplumber
STATIC_LIBRARY = libavplumber.a
CPPSRC_LIB = $(addprefix src/,$(CPPSRC)) $(nodes_list_file) $(NODES_SRC) $(METAL_SRC) $(BYTETRACK_SRC)
CPPSRC_EXE = src/main.cpp $(CPPSRC_LIB)
# Python extension translation units (not linked into the avplumber binary/static library).
CPPSRC_PYTHON = src/avplumber_pybind.cpp
CPPSRC_COMPILE := $(CPPSRC_EXE)
CPPSRC_ALL = $(CPPSRC_COMPILE) $(CPPSRC_PYTHON)

PYTHON_EXT_SUFFIX := $(shell python3-config --extension-suffix 2>/dev/null)
# Must match PYBIND11_MODULE name in src/avplumber_pybind.cpp (avplumber.py imports _avplumber).
PYTHON_MODULE := _avplumber$(PYTHON_EXT_SUFFIX)
# Build python-specific variants for translation units that depend on PYTHON_MODULE.
PYTHON_MODULE_DEFINE_SRCS = src/avplumber.cpp src/graph_mgmt.cpp $(PYTHON_NODE_SRCS)
PYTHON_MODULE_DEFINE_OBJS = $(patsubst src/%.cpp,objs/python/src/%.o,$(PYTHON_MODULE_DEFINE_SRCS))
PYTHON_MODULE_COMMON_OBJS = $(filter %.o,$(filter-out $(patsubst %.cpp,objs/%.o,$(PYTHON_MODULE_DEFINE_SRCS)),$(patsubst %.cpp,objs/%.o,$(CPPSRC_LIB)))) $(METAL_OBJS)
PYTHON_MODULE_OBJS = $(PYTHON_MODULE_COMMON_OBJS) $(PYTHON_MODULE_DEFINE_OBJS) objs/src/app_version.o $(patsubst %.cpp,objs/%.o,$(CPPSRC_PYTHON))

DEPFLAGS = -MT $@ -MMD -MP -MF $(DEPDIR)/$*.Td
DEPDIR := objs
POSTCOMPILE = @mv -f $(DEPDIR)/$*.Td $(DEPDIR)/$*.d && touch $@

.PHONY: builddate build static_library python_module install clean
.DEFAULT_GOAL := build

builddate:
	( /bin/date '+#define COMPILE_DATE "%Y-%m-%d %H:%M:%S %z"' && \
	echo '#define GIT_VERSION "$(shell git describe --abbrev --dirty --always --tags)"' ) > $(BUILD_DATE_FILE)


$(BUILD_DATE_FILE): builddate

$(patsubst %.cpp,objs/%.o,$(CPPSRC_PYTHON)): objs/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(PYTHON_MODULE_EXTRA_CXXFLAGS) -DPYTHON_MODULE $(DEPFLAGS) -c -o $@ $<
	$(POSTCOMPILE)

$(filter %.o,$(patsubst %.cpp,objs/%.o,$(CPPSRC_COMPILE))): objs/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c -o $@ $<
	$(POSTCOMPILE)

# Objective-C++ (Metal/VideoToolbox), macOS only.
$(METAL_OBJS): objs/%.o: %.mm
	@mkdir -p $(dir $@)
	$(CXX) -x objective-c++ $(CXXFLAGS) $(DEPFLAGS) -c -o $@ $<
	$(POSTCOMPILE)

# Own dependency files under objs/python: these translation units are compiled twice (once
# plain, once with -DPYTHON_MODULE) and must not share .d paths with the plain objects.
# Without this the module silently kept objects built against an older header.
PYTHON_DEPFLAGS = -MT $@ -MMD -MP -MF objs/python/$*.Td
PYTHON_POSTCOMPILE = @mv -f objs/python/$*.Td objs/python/$*.d && touch $@

$(PYTHON_MODULE_DEFINE_OBJS): objs/python/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(PYTHON_MODULE_EXTRA_CXXFLAGS) -DPYTHON_MODULE $(PYTHON_DEPFLAGS) -c -o $@ $<
	$(PYTHON_POSTCOMPILE)

objs/src/app_version.o: src/app_version.cpp builddate $(BUILD_DATE_FILE)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c -o $@ $< -include $(BUILD_DATE_FILE)


# Switching the VMM option changes the registered nodes and compositor allocation path.
vmm_stamp := objs/.cuda-vmm-ipc-$(HAVE_CUDA_VMM_IPC)
$(vmm_stamp):
	@mkdir -p $(@D)
	@rm -f objs/.cuda-vmm-ipc-0 objs/.cuda-vmm-ipc-1
	@touch $@

objs/src/nodes/mixer_compositor.o $(nodes_list_file): $(vmm_stamp)

$(nodes_list_file): ./generate_node_list Makefile src/edge_types.hpp $(NODES_SRC)
	./generate_node_list $(NODES_SRC) > $(nodes_list_file)

$(EXE): $(filter %.o,$(patsubst %.cpp,objs/%.o,$(CPPSRC_EXE))) $(METAL_OBJS) objs/src/app_version.o $(DEPS_LIBS) $(ALL_PTX_H)
	$(CXX) $(CXXFLAGS) $(LFLAGS) -o $@ $^ $(LIBS_FLAGS)

build: $(EXE) compile_flags.txt


$(STATIC_LIBRARY): $(filter %.o,$(patsubst %.cpp,objs/%.o,$(CPPSRC_LIB))) $(METAL_OBJS) objs/src/app_version.o $(DEPS_LIBS) $(ALL_PTX_H)
	@rm -f $@.tmp
	ar -rcs $@.tmp $^
	mv -f $@.tmp $@

static_library: $(STATIC_LIBRARY)

$(PYTHON_MODULE): $(PYTHON_MODULE_OBJS) $(DEPS_LIBS) $(ALL_PTX_H)
	$(CXX) $(CXXFLAGS) $(LFLAGS) $(PYTHON_MODULE_EXTRA_LFLAGS) -shared -o $@ $(PYTHON_MODULE_OBJS) $(DEPS_LIBS) $(LIBS_FLAGS)

python_module: $(PYTHON_MODULE)

install: build
	mkdir -p "$(DESTDIR)/apps/tools"
	cp "$(EXE)" "$(DESTDIR)/apps/tools/"

clean:
	rm $(EXE) $(STATIC_LIBRARY) $(PYTHON_MODULE) $(BUILD_DATE_FILE) graph_factory.generated.cpp graph_factory.python.generated.cpp compile_flags.txt || true
	rm -r objs || true

clean_deps:
	rm -r deps/cpr/build || true
	rm -r deps/avcpp/build || true
	rm deps/cuda_loader/*.o || true

deps/cpr/build/lib/libcpr.a:
	mkdir -p deps/cpr/build
	cd deps/cpr/build && cmake -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) -DCMAKE_CXX_FLAGS="$(CXXFLAGS)" -DCMAKE_EXE_LINKER_FLAGS="$(LFLAGS)" -DUSE_SYSTEM_CURL=ON -DCPR_FORCE_USE_SYSTEM_CURL=ON -DBUILD_CPR_TESTS=OFF -DCPR_BUILD_TESTS=OFF -DCPR_BUILD_TESTS_SSL=OFF -DCMAKE_AR=$(PLATFORM_AR) -DCMAKE_RANLIB=$(PLATFORM_RANLIB) .. && make VERBOSE=1

deps/avcpp/build/src/libavcpp.a:
	rm -r deps/avcpp/build || true
	mkdir -p deps/avcpp/build
	cd deps/avcpp/build && PKG_CONFIG_PATH=$(PKG_CONFIG_PATH) cmake -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) -DCMAKE_CXX_FLAGS="$(CXXFLAGS)" -DCMAKE_EXE_LINKER_FLAGS="$(LFLAGS)" -DCMAKE_AR=$(PLATFORM_AR) -DCMAKE_RANLIB=$(PLATFORM_RANLIB) ..
	$(MAKE) -C deps/avcpp/build avcpp-static VERBOSE=1

deps/cuda_loader/cuda_drvapi_dynlink.o: deps/cuda_loader/cuda_drvapi_dynlink.c
	$(CXX) $(CXXFLAGS) -c -o $@ $<

# PTX build rules are generated by ptx_kernel calls above

compile_flags.txt:
	echo "$(CXXFLAGS)" | tr ' ' '\n' > $@

# anything that requires cpr headers must be compiled after cpr is configured
objs/src/rest_client.o: deps/cpr/build/lib/libcpr.a

.PRECIOUS: objs/%.d

include $(wildcard $(filter %.d,$(patsubst %.cpp,objs/%.d,$(CPPSRC_COMPILE) $(CPPSRC_PYTHON))) $(patsubst %.mm,objs/%.d,$(METAL_SRC)))
include $(wildcard $(patsubst %.o,%.d,$(PYTHON_MODULE_DEFINE_OBJS)))
