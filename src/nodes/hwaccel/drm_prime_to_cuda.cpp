#define EGL_EGLEXT_PROTOTYPES 1
#include <EGL/egl.h>
#include <EGL/eglext.h>

#include "../node_common.hpp"
#include "../../hwaccel.hpp"
#include "../../cuda.hpp"
#include "../../../deps/cuda_loader/cuda_drvapi_dynlink_gl.h"
#include "cuda_rect_sampler.h"
#include "cuda_rect_texture.h"
#include "cuda_stream.hpp"
#include "DeferredRelease.hpp"
#include "EglDmabufDisplay.hpp"

#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <memory>

extern "C" {
#include <libavutil/buffer.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/hwcontext_drm.h>
#include <libdrm/drm_fourcc.h>
}

class DRMPrimeToCUDA: public NodeSISO<av::VideoFrame, av::VideoFrame>, public IReturnsObjects, public IInputsObjects {
protected:
    std::shared_ptr<HWAccelDevice> hwaccel_;
    AVBufferRef* hw_frames_ctx_ = nullptr;
    int width_ = 0;
    int height_ = 0;
    AVPixelFormat sw_fmt_ = AV_PIX_FMT_NONE;
    bool drop_alpha_ = true;
    // Consumers get the mapped EGL frame itself; the producer (Chromium's capture) has already
    // copied the page into it. Pitch-linear imports become ordinary device-pointer frames; tiled
    // (array) imports carry a texture object (cuda_rect_texture.h) that only the compositor reads.
    // The output frame keeps the DRM input frame alive, so the producer's release ack goes out
    // when the last consumer lets go.

    // EGL state; egl_.dpy is EGL_NO_DISPLAY until initialized
    EglDmabufDisplay egl_;

    // CUDA state
    AVCUDADeviceContext* cuda_dev_ctx_ = nullptr;

    // One EGL image + CUDA registration per physical DMA-BUF allocation. The
    // producer recycles a small pool of buffers, so after warm-up every frame
    // reuses a mapped EGL frame instead of a fresh import (EGL image, CUDA
    // registration and map, unregister, destroy) per frame.
    struct ImportKey {
        dev_t st_dev = 0;
        ino_t st_ino = 0;
        uint32_t width = 0, height = 0, pitch = 0, fourcc = 0;
        uint64_t modifier = 0, offset = 0;
        bool operator==(const ImportKey &o) const {
            return st_dev == o.st_dev && st_ino == o.st_ino && width == o.width && height == o.height &&
                   pitch == o.pitch && fourcc == o.fourcc && modifier == o.modifier && offset == o.offset;
        }
    };
    struct ImportEntry {
        // Cleanup can outlive the importer node; keep its CUDA context alive.
        explicit ImportEntry(std::shared_ptr<HWAccelDevice> device): device(std::move(device)) {}
        std::shared_ptr<HWAccelDevice> device;
        ImportKey key;
        int dup_fd = -1;                    // keeps the allocation (and its inode) alive while cached
        EGLImageKHR image = EGL_NO_IMAGE_KHR;
        CUgraphicsResource resource = nullptr;
        CUeglFrame frame{};
        CUtexObject tex = 0;                // array frame: sampling handle
        CUtexObject filtered_tex = 0;       // array frame: the same array filtered linearly, 0 if not made
        CUtexObject linear_light_tex = 0;   // array frame: filtered linearly after sRGB decoding, 0 if not made
        int64_t last_used_ms = 0;
        // Release happens when the cache AND every output frame referencing the entry are gone.
        CUcontext cuda_ctx = nullptr;
        EGLDisplay egl_dpy = EGL_NO_DISPLAY;
        PFNEGLDESTROYIMAGEKHRPROC destroy_image = nullptr;
        ~ImportEntry() {
            if (resource || tex) {
                cuCtxPushCurrent(cuda_ctx);
                if (tex) cuTexObjectDestroy(tex);
                if (filtered_tex) cuTexObjectDestroy(filtered_tex);
                if (linear_light_tex) cuTexObjectDestroy(linear_light_tex);
                if (resource) cuGraphicsUnregisterResource(resource);
                CUcontext dummy; cuCtxPopCurrent(&dummy);
            }
            if (image != EGL_NO_IMAGE_KHR && egl_dpy != EGL_NO_DISPLAY && destroy_image)
                destroy_image(egl_dpy, image);
            if (dup_fd >= 0) close(dup_fd);
        }
    };
    std::vector<std::shared_ptr<ImportEntry>> imports_;
    std::shared_ptr<DeferredRelease<ImportEntry>> cleanup_;
    std::shared_ptr<DeferredRelease<ImportEntry>::Budget> import_budget_;
    // Owner of an output frame's buffer: pins the import entry and the DRM input frame.
    struct MappedOwner {
        std::shared_ptr<ImportEntry> entry;
        AVBufferRef *input = nullptr;
    };
    static void freeMappedOwner(void *opaque, uint8_t *) {
        auto *owner = static_cast<MappedOwner *>(opaque);
        av_buffer_unref(&owner->input);   // closes the fds and queues the release ack
        delete owner;                     // may be the entry's last reference
    }
    size_t max_imports_ = 64;
    int64_t import_ttl_ms_ = 3000;
    int64_t last_purge_ms_ = 0;
    std::atomic<uint64_t> cache_hits_{0}, fresh_imports_{0}, expired_imports_{0}, evicted_imports_{0};
    // Every allocation the producer has shown, registered now or not: a registration of one seen
    // before is a re-import (it expired or was evicted), of an unseen one a new allocation. A
    // producer that recycles a fixed pool stops adding allocations once the pool is seen.
    static constexpr size_t kSeenLimit = 4096;
    std::vector<ImportKey> seen_;
    std::atomic<uint64_t> allocations_{0}, reimports_{0};
    // An allocation whose texture cannot be created is not cached: each of its frames tries again.
    std::atomic<uint64_t> texture_failures_{0};

    bool ensureEGL() {
        if (egl_.dpy != EGL_NO_DISPLAY) return true;
        const auto display = EglDmabufDisplay::open("drm2cuda");
        if (display) egl_ = *display;
        return display.has_value();
    }

    static AVPixelFormat swfmt_from_fourcc(uint32_t fourcc, bool drop_alpha) {
        // Alpha is opt-in; X formats have padding rather than alpha even when
        // requested. The four bytes keep their DRM byte order.
        switch (fourcc) {
            case DRM_FORMAT_ABGR8888: return drop_alpha ? AV_PIX_FMT_RGB0 : AV_PIX_FMT_RGBA;
            case DRM_FORMAT_ARGB8888: return drop_alpha ? AV_PIX_FMT_BGR0 : AV_PIX_FMT_BGRA;
            case DRM_FORMAT_XBGR8888: return AV_PIX_FMT_RGB0;
            case DRM_FORMAT_XRGB8888: return AV_PIX_FMT_BGR0;
            default: return AV_PIX_FMT_NONE;
        }
    }

    bool ensureCudaFramesCtx(int w, int h, AVPixelFormat swfmt) {
        if (!hwaccel_) return false;
        if (w <= 0 || h <= 0) return false;
        if (hw_frames_ctx_ && w == width_ && h == height_ && swfmt == sw_fmt_) return true;

        av_buffer_unref(&hw_frames_ctx_);
        hw_frames_ctx_ = av_hwframe_ctx_alloc(hwaccel_->deviceContext());
        if (!hw_frames_ctx_) {
            logstream << "drm2cuda: av_hwframe_ctx_alloc failed";
            return false;
        }
        AVHWFramesContext *frmctx = (AVHWFramesContext *)(hw_frames_ctx_->data);
        frmctx->format = AV_PIX_FMT_CUDA;
        frmctx->sw_format = swfmt;
        frmctx->width = w;
        frmctx->height = h;
        int r = av_hwframe_ctx_init(hw_frames_ctx_);
        if (r != 0) {
            logstream << "drm2cuda: av_hwframe_ctx_init failed: " << av::error2string(r);
            av_buffer_unref(&hw_frames_ctx_);
            return false;
        }
        width_ = w;
        height_ = h;
        sw_fmt_ = swfmt;
        return true;
    }

    // `purge_idle`: a caller that knows a burst of allocations is over (a show's start-up, a page
    // reload) asks for the imports nothing uses and nothing has used for that many milliseconds to
    // go now, instead of after import_ttl_ms and whenever the next frame happens to arrive.
    std::atomic<int64_t> purge_idle_request_ms_{-1};
    void purgeIdle(int64_t now_ms, int64_t idle_ms) {
        size_t released = 0;
        for (auto it = imports_.begin(); it != imports_.end();) {
            if (it->use_count() == 1 && now_ms - (*it)->last_used_ms >= idle_ms) {
                it = imports_.erase(it); // last release only queues worker cleanup
                ++released;
            } else
                ++it;
        }
        expired_imports_ += released;
        if (released)
            logstream << "drm2cuda: released " << released << " idle import(s) on request, " << imports_.size() << " kept";
    }

    void purgeImports(int64_t now_ms, bool all) {
        if (!all && !import_ttl_ms_) return; // retain a recycling producer's allocation pool
        if (!all && last_purge_ms_ && now_ms - last_purge_ms_ < std::min<int64_t>(1000, import_ttl_ms_)) return;
        last_purge_ms_ = now_ms;
        for (auto it = imports_.begin(); it != imports_.end();) {
            if (all || (it->use_count() == 1 && now_ms - (*it)->last_used_ms >= import_ttl_ms_)) {
                if (!all) ++expired_imports_;
                it = imports_.erase(it); // last release only queues worker cleanup
            } else
                ++it;
        }
    }

    std::shared_ptr<ImportEntry> findOrImport(const AVDRMFrameDescriptor *desc, int width, int height, int64_t now_ms) {
        const AVDRMLayerDescriptor &layer = desc->layers[0];
        const AVDRMPlaneDescriptor &pl = layer.planes[0];
        if (pl.object_index < 0 || pl.object_index >= desc->nb_objects) return nullptr;
        const AVDRMObjectDescriptor &obj = desc->objects[pl.object_index];
        struct stat st{};
        if (fstat(obj.fd, &st) != 0) {
            logstream << "drm2cuda: fstat(fd) failed: " << std::strerror(errno);
            return nullptr;
        }
        ImportKey key{st.st_dev, st.st_ino, (uint32_t)width, (uint32_t)height, (uint32_t)pl.pitch,
                      layer.format, obj.format_modifier, (uint64_t)pl.offset};
        for (auto &e : imports_) {
            if (e->key == key) {
                e->last_used_ms = now_ms;
                ++cache_hits_;
                auto entry = e; // expiry can erase other slots and invalidate the vector reference
                purgeImports(now_ms, false);
                return entry;
            }
        }
        purgeImports(now_ms, false);
        avp::timeline::Scope importing("dmabuf import");   // an allocation the cache has not seen
        if (std::find(seen_.begin(), seen_.end(), key) != seen_.end()) {
            ++reimports_;
        } else {
            ++allocations_;
            if (seen_.size() < kSeenLimit) seen_.push_back(key);
        }
        if (imports_.size() >= max_imports_) {
            auto oldest = imports_.end();
            for (auto it = imports_.begin(); it != imports_.end(); ++it) {
                if (it->use_count() == 1 &&
                    (oldest == imports_.end() || (*it)->last_used_ms < (*oldest)->last_used_ms))
                    oldest = it;
            }
            // Never forget a registration still used by a frame: returning
            // allocations must find it rather than create a second registration.
            if (oldest == imports_.end()) {
                avp::timeline::mark("dmabuf import refused: all in use");
                return nullptr;
            }
            imports_.erase(oldest);
            ++evicted_imports_;
        }
        auto entry = cleanup_->tryMake(import_budget_, hwaccel_);
        if (!entry) {
            avp::timeline::mark("dmabuf import refused: budget");
            return nullptr; // process() releases the input and its browser slot.
        }
        if (!ensureEGL()) return nullptr;
        ImportEntry &e = *entry;
        e.key = key;
        e.last_used_ms = now_ms;
        e.cuda_ctx = cuda_dev_ctx_->cuda_ctx;
        e.egl_dpy = egl_.dpy;
        e.destroy_image = egl_.destroy;
        e.dup_fd = dup(obj.fd);
        if (e.dup_fd < 0) {
            logstream << "drm2cuda: dup(fd) failed: " << std::strerror(errno);
            return nullptr;
        }
        EGLAttrib attrs[32];
        int a = 0;
        attrs[a++] = EGL_WIDTH;  attrs[a++] = (EGLint)width;
        attrs[a++] = EGL_HEIGHT; attrs[a++] = (EGLint)height;
        attrs[a++] = EGL_LINUX_DRM_FOURCC_EXT; attrs[a++] = (EGLint)layer.format;
        attrs[a++] = EGL_DMA_BUF_PLANE0_FD_EXT; attrs[a++] = e.dup_fd;
        attrs[a++] = EGL_DMA_BUF_PLANE0_PITCH_EXT; attrs[a++] = (EGLint)pl.pitch;
        attrs[a++] = EGL_DMA_BUF_PLANE0_OFFSET_EXT; attrs[a++] = (EGLint)pl.offset;
        if (egl_.have_modifiers && obj.format_modifier) {
            attrs[a++] = EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT; attrs[a++] = (EGLint)(obj.format_modifier & 0xFFFFFFFFu);
            attrs[a++] = EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT; attrs[a++] = (EGLint)(obj.format_modifier >> 32);
        }
        attrs[a++] = EGL_NONE;
        e.image = eglCreateImage(egl_.dpy, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, (EGLClientBuffer)NULL, attrs);
        if (e.image == EGL_NO_IMAGE_KHR) {
            logstream << "drm2cuda: eglCreateImage failed width=" << width << " height=" << height
                      << " EGL error=" << eglGetError();
            return nullptr;
        }

        bool ok = !CHECK_CU(cuCtxPushCurrent(cuda_dev_ctx_->cuda_ctx));
        if (ok) {
            ok = !CHECK_CU(cuGraphicsEGLRegisterImage(&e.resource, e.image, CU_GRAPHICS_REGISTER_FLAGS_READ_ONLY)) &&
                 !CHECK_CU(cuGraphicsResourceGetMappedEglFrame(&e.frame, e.resource, 0, 0));
            CUcontext dummy; cuCtxPopCurrent(&dummy);
        }
        if (ok && (e.frame.planeCount != 1 || e.frame.width != (unsigned)width || e.frame.height != (unsigned)height ||
                   e.frame.cuFormat != CU_AD_FORMAT_UNSIGNED_INT8 || e.frame.numChannels != 4 ||
                   (e.frame.frameType != CU_EGL_FRAME_TYPE_ARRAY && e.frame.frameType != CU_EGL_FRAME_TYPE_PITCH))) {
            logstream << "drm2cuda: unsupported EGL frame planes=" << e.frame.planeCount << " size=" << e.frame.width
                      << "x" << e.frame.height << " channels=" << e.frame.numChannels
                      << " type=" << (int)e.frame.frameType;
            ok = false;
        }
        if (ok && e.frame.frameType == CU_EGL_FRAME_TYPE_ARRAY) {
            // Sampling handle for the compositor: exact texels, unnormalized coordinates.
            CUDA_RESOURCE_DESC res{};
            CUDA_TEXTURE_DESC td{};
            avp::mixer::rectTextureDesc(e.frame.frame.pArray[0], res, td);
            cuCtxPushCurrent(cuda_dev_ctx_->cuda_ctx);
            ok = !CHECK_CU(cuTexObjectCreate(&e.tex, &res, &td, nullptr));
            if (ok) {
                // For the compositor's multisample and area filters; without it they read exact texels.
                avp::mixer::rectFilteredTextureDesc(e.frame.frame.pArray[0], res, td);
                if (CHECK_CU(cuTexObjectCreate(&e.filtered_tex, &res, &td, nullptr))) e.filtered_tex = 0;
                // For layers that ask for `linear_light`; without it they convert exact texels.
                avp::mixer::rectLinearLightTextureDesc(e.frame.frame.pArray[0], res, td);
                if (CHECK_CU(cuTexObjectCreate(&e.linear_light_tex, &res, &td, nullptr))) e.linear_light_tex = 0;
            }
            CUcontext dummy; cuCtxPopCurrent(&dummy);
            if (!ok) {
                e.tex = 0;
                const uint64_t failures = ++texture_failures_;
                if (failures == 1 || failures % 64 == 0)
                    logstream << "drm2cuda: texture object creation failed, frame dropped (" << failures << " so far)";
            }
        }
        if (!ok)
            return nullptr;
        ++fresh_imports_;
        if (fresh_imports_ <= 2 || fresh_imports_ % 64 == 0)
            logstream << "drm2cuda: imported allocation " << width << "x" << height << " type="
                      << (e.frame.frameType == CU_EGL_FRAME_TYPE_PITCH ? "pitch" : "array")
                      << " cached=" << imports_.size() + 1 << " hits=" << cache_hits_.load()
                      << " imports=" << fresh_imports_.load();
        imports_.push_back(entry);
        return entry;
    }

    // The output frame points at the mapped EGL frame and pins the input DRM frame.
    bool wrapMapped(const std::shared_ptr<ImportEntry> &e, const av::VideoFrame &in, int width, int height,
                     av::VideoFrame &dst) {
        if (!in.raw()->buf[0]) return false;
        const bool pitch = e->frame.frameType == CU_EGL_FRAME_TYPE_PITCH;
        auto *owner = new MappedOwner{e, av_buffer_ref(in.raw()->buf[0])};
        if (!owner->input) { delete owner; return false; }
        AVFrame *f = dst.raw();
        f->buf[0] = av_buffer_create(reinterpret_cast<uint8_t *>(owner), 0, freeMappedOwner, owner, AV_BUFFER_FLAG_READONLY);
        if (!f->buf[0]) { freeMappedOwner(owner, nullptr); return false; }
        f->format = AV_PIX_FMT_CUDA;
        f->width = width;
        f->height = height;
        if (pitch) {
            f->data[0] = reinterpret_cast<uint8_t *>(e->frame.frame.pPitch[0]);
            f->linesize[0] = (int)e->frame.pitch;
            return true;
        }
        f->opaque_ref = av_buffer_alloc(sizeof(avp::mixer::FilteredTextureFrameDesc));
        if (!f->opaque_ref) return false;
        auto *both = reinterpret_cast<avp::mixer::FilteredTextureFrameDesc *>(f->opaque_ref->data);
        *both = avp::mixer::FilteredTextureFrameDesc{};
        both->filtered = e->filtered_tex;
        both->filtered_linear = e->linear_light_tex;
        avp::mixer::TextureFrameDesc *d = &both->desc;
        d->tex = e->tex;
        d->width = width;
        d->height = height;
        // A tagged texture handle, never dereferenced as memory (cuda_rect_texture.h).
        f->data[0] = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(avp::mixer::textureDataTag(e->tex)));   // NOLINT(performance-no-int-to-ptr)
        f->linesize[0] = width * 4;
        return true;
    }

    bool import_to_cuda(const AVDRMFrameDescriptor* desc, int width, int height, AVPixelFormat swfmt,
                        const av::VideoFrame &in, av::VideoFrame &dst) {
        if (!ensureCudaFramesCtx(width, height, swfmt)) return false;
        std::shared_ptr<ImportEntry> e = findOrImport(desc, width, height, wallclock.pts());
        return e && wrapMapped(e, in, width, height, dst);
    }

public:
    using NodeSISO::NodeSISO;
    Parameters getObject(const std::string key) override {
        if (key != "import_stats") throw Error("drm_prime_to_cuda: unknown object " + key);
        const auto counts = cleanup_->counts();
        return {{"hits", cache_hits_.load()}, {"imports", fresh_imports_.load()},
                {"expired", expired_imports_.load()}, {"evicted", evicted_imports_.load()},
                {"allocations", allocations_.load()}, {"reimports", reimports_.load()},
                {"instance_imports_alive", counts.first}, {"instance_cleanup_pending", counts.second},
                {"admission_dropped", cleanup_->declined(import_budget_)}, {"texture_failed", texture_failures_.load()}};
    }
    void stop() override {
        cleanup_->close(import_budget_);
        NodeSingleInput<av::VideoFrame>::stop();
    }
    void setObject(const std::string key, const Parameters &value) override {
        if (key != "purge_idle") throw Error("drm_prime_to_cuda: unknown object " + key);
        const int64_t idle_ms = value.get<int64_t>();
        if (idle_ms < 0) throw Error("drm_prime_to_cuda: purge_idle is a number of milliseconds");
        purge_idle_request_ms_.store(idle_ms, std::memory_order_release);
    }
    virtual void process() {
        // A page that has stopped painting sends nothing: wake a few times a second for a request.
        av::VideoFrame in = this->source_->get(250);
        const int64_t purge_idle_ms = purge_idle_request_ms_.exchange(-1, std::memory_order_acq_rel);
        if (purge_idle_ms >= 0 && cuda_dev_ctx_) purgeIdle(wallclock.pts(), purge_idle_ms);
        if (!in) return;
        if (in.raw()->format != AV_PIX_FMT_DRM_PRIME) {
            // pass through if not DRM PRIME
            this->sink_->put(in);
            return;
        }

        const AVDRMFrameDescriptor *desc = (const AVDRMFrameDescriptor*)in.raw()->data[0];
        if (!desc) {
            logstream << "drm2cuda: missing DRM descriptor";
            return;
        }
        if (desc->nb_layers < 1 || desc->layers[0].nb_planes < 1) {
            logstream << "drm2cuda: unsupported layer/plane count";
            return;
        }

        AVPixelFormat swfmt = swfmt_from_fourcc(desc->layers[0].format, drop_alpha_);
        if (swfmt == AV_PIX_FMT_NONE) {
            logstream << "drm2cuda: unsupported DRM fourcc " << desc->layers[0].format;
            return;
        }

        av::VideoFrame out;
        out.setTimeBase(in.timeBase());
        out.raw()->pts = in.raw()->pts;
        out.raw()->color_range = in.raw()->color_range;
        out.raw()->colorspace = in.raw()->colorspace;
        // Keep the capture identity tags.
        if (av_dict_copy(&out.raw()->metadata, in.raw()->metadata, 0) < 0)
            throw Error("drm_prime_to_cuda: cannot copy frame metadata");

        int w = in.width();
        int h = in.height();
        bool ok = import_to_cuda(desc, w, h, swfmt, in, out);
        if (!ok) return;

        out.raw()->hw_frames_ctx = av_buffer_ref(hw_frames_ctx_);
        out.setComplete(true);
        this->sink_->put(out);
    }
    DRMPrimeToCUDA(std::unique_ptr<typename NodeSISO<av::VideoFrame,av::VideoFrame>::SourceType> &&source,
                   std::unique_ptr<typename NodeSISO<av::VideoFrame,av::VideoFrame>::SinkType> &&sink)
        : NodeSISO<av::VideoFrame, av::VideoFrame>(std::move(source), std::move(sink)) {}

    ~DRMPrimeToCUDA() {
        if (cuda_dev_ctx_) purgeImports(0, true);
        av_buffer_unref(&hw_frames_ctx_);
        // The default EGLDisplay is process-global: other nodes and output frames still in
        // flight own images on it, so never eglTerminate (same rule as drm_prime_to_egl_image).
    }

    static std::shared_ptr<DRMPrimeToCUDA> create(NodeCreationInfo &nci) {
        EdgeManager &edges = nci.edges;
        const Parameters &params = nci.params;
        std::shared_ptr<Edge<av::VideoFrame>> src = edges.find<av::VideoFrame>(params["src"]);
        std::shared_ptr<Edge<av::VideoFrame>> dst = edges.find<av::VideoFrame>(params["dst"]);
        auto r = std::make_shared<DRMPrimeToCUDA>(make_unique<EdgeSource<av::VideoFrame>>(src), make_unique<EdgeSink<av::VideoFrame>>(dst));
        r->drop_alpha_ = params.value("drop_alpha", true);
        const int max_imports = params.value("max_imports", 64);
        r->import_ttl_ms_ = params.value("import_ttl_ms", int64_t(3000));
        if (max_imports <= 0 || r->import_ttl_ms_ < 0)
            throw Error("drm_prime_to_cuda: max_imports must be positive and import_ttl_ms nonnegative (0 retains imports)");
        r->max_imports_ = size_t(max_imports);
        using CleanupObjects = InstanceSharedObjects<DeferredRelease<ImportEntry>>;
        // One unregister per frame of 30 fps at most: each holds a driver lock for about 10 ms.
        CleanupObjects::emplace(nci.instance, "drm_import_cleanup", CleanupObjects::PolicyIfExists::Ignore,
                                std::chrono::milliseconds(33));
        r->cleanup_ = CleanupObjects::get(nci.instance, "drm_import_cleanup");
        // Include retired imports awaiting destruction, not just cache entries.
        r->import_budget_ = std::make_shared<DeferredRelease<ImportEntry>::Budget>(2 * r->max_imports_);
        if (!params.count("hwaccel")) {
            throw Error("drm_prime_to_cuda requires hwaccel parameter (CUDA device)");
        }
        auto shared = InstanceSharedObjects<HWAccelDevice>::get(nci.instance, params["hwaccel"]);
        if (!shared) {
            throw Error("drm_prime_to_cuda: failed to get hwaccel");
        }
        // Output frames carry this device. FFmpeg leaves the shared device's stream at NULL, the legacy
        // default stream, and the compositor orders its draw after each source frame's stream: on the
        // shared device that wait would cover all work on the legacy stream. A private non-blocking
        // stream, on which this node queues nothing, makes the wait free.
        r->hwaccel_ = avp::mixer::makeCudaStreamDevice(shared, params.value("name", std::string("drm_prime_to_cuda")));
        AVHWDeviceContext* devctx = (AVHWDeviceContext *)(r->hwaccel_->deviceContext()->data);
        r->cuda_dev_ctx_ = (AVCUDADeviceContext*)(devctx->hwctx);
        if (!r->cuda_dev_ctx_) {
            throw Error("drm_prime_to_cuda: CUDA device context missing");
        }
        return r;
    }
};

DECLNODE(drm_prime_to_cuda, DRMPrimeToCUDA);
