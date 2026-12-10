#pragma once
// Host side of alpha_convert.cu: a staged picture in its decoder's own layout to the mixer's alpha
// layer, as CudaPinnedUploader's conversion. It builds the kernel's reader from libavutil's pixel
// format descriptor (alpha_convert_table.h), so which formats it takes is that table's business,
// and writes premultiplied bgra or the canvas's Y'CbCr with A and Ac planes (yuva_frame.hpp).
// A key and fill pair already on the device (two decoded frames) goes through the same kernels
// with no staging: convertFrames().
#define AVP_ALPHA_HOST 1
#include "alpha_convert_table.h"
#include "CudaPinnedUploader.hpp"
#include "../../frame_color_tags.hpp"
#include "graphic_color.h"
#include "yuva_frame.hpp"

#include "../../../objs/src/nodes/hwaccel/alpha_convert.ptx.h"

// What the nodes that make alpha layers (host_to_cuda, cuda_alpha_layer) share: how they are
// told what to make, and how the frames they make are tagged.

/// How a picture's colour relates to its alpha: as its own tag says (straight without one: what
/// decoders and NDI deliver), or as declared.
enum class AlphaMode { Auto, Straight, Premultiplied };
inline AlphaMode parseAlphaMode(const std::string &name, const std::string &who) {
    if (name == "auto") return AlphaMode::Auto;
    if (name == "straight") return AlphaMode::Straight;
    if (name == "premultiplied") return AlphaMode::Premultiplied;
    throw Error(who + ": alpha_mode must be auto, straight or premultiplied, not " + name);
}
inline const char *alphaModeName(AlphaMode mode) {
    return mode == AlphaMode::Auto ? "auto" : mode == AlphaMode::Straight ? "straight" : "premultiplied";
}

/// The mode a `conversion` object asks for (`node.object.set`: {"alpha_mode": ...}), what an operator
/// switches while frames flow when a source's edges look wrong.
inline AlphaMode conversionAlphaMode(const std::string &key, const Parameters &value, const std::string &who) {
    if (key != "conversion") throw Error(who + ": unknown object " + key);
    if (!value.is_object() || !value.count("alpha_mode") || !value["alpha_mode"].is_string())
        throw Error(who + ": conversion needs alpha_mode");
    return parseAlphaMode(value["alpha_mode"].get<std::string>(), who);
}

/// A node's `storage` bgra or yuva with `canvas_format` and `canvas_color`: what its alpha layers
/// are stored and coloured as.
struct AlphaLayerStorage {
    std::string name = "bgra";
    AVPixelFormat format = AV_PIX_FMT_BGRA;   // of the frames: bgra, or the canvas format of yuva
    AVColorTransferCharacteristic canvas = AVCOL_TRC_BT709;

    static bool names(const std::string &storage) { return storage == "bgra" || storage == "yuva"; }
    static AlphaLayerStorage parse(const Parameters &params, const std::string &who) {
        AlphaLayerStorage r;
        r.name = params.value("storage", "bgra");
        if (!names(r.name)) throw Error(who + ": an alpha layer's storage is bgra or yuva, not " + r.name);
        if (r.name == "bgra") return r;
        // The canvas the alpha layers are for: they are stored and coloured as it is.
        const std::string canvas = params.value("canvas_format", "");
        r.format = av_get_pix_fmt(canvas.c_str());
        if (!avp::mixer::yuvaCanvasFormat(r.format))
            throw Error(who + ": storage yuva needs canvas_format nv12, nv16, p010le or p210le, not " + canvas);
        r.canvas = avp::mixer::graphicTransfer(params.value("canvas_color", "sdr"));
        if (r.canvas == AVCOL_TRC_UNSPECIFIED) throw Error(who + ": canvas_color must be sdr, hlg or pq");
        if (r.canvas != AVCOL_TRC_BT709 && av_pix_fmt_desc_get(r.format)->comp[0].depth < 10)
            throw Error(who + ": an hlg or pq canvas is 10-bit: canvas_format p010le or p210le");
        return r;
    }
};

/// Tags `frame`, an alpha layer just converted, with `color`. It is the node's own colour now and
/// not its source's, whose matrix and range do not carry over; and whatever the source's
/// convention, the conversion multiplied: no declared tag says otherwise.
inline void tagAlphaLayer(AVFrame *frame, const FrameColorTags &color) {
    frame->colorspace = AVCOL_SPC_UNSPECIFIED;
    frame->color_range = AVCOL_RANGE_UNSPECIFIED;
    color.apply(frame);
#if AVP_HAVE_FRAME_ALPHA_MODE
    frame->alpha_mode = AVALPHA_MODE_PREMULTIPLIED;
#endif
}

class AlphaConverter: public DeviceConvert {
    AVCUDADeviceContext *cuda_;
    CUmodule module_ = nullptr;
    CUfunction kernel_ = nullptr;
    AVPixelFormat format_, storage_;
    int width_, height_;
    bool interlaced_;
    AvpAlphaReader reader_{};
    AvpAlphaTarget target_{};
    AVPixelFormat key_format_ = AV_PIX_FMT_NONE;   // a key and fill pair: what the key's frames are
    bool key_full_ = false;
    avp::mixer::YuvaLayout yuva_;

    template <typename Call> void inContext(Call &&call) {
        if (const CUresult r = cuCtxPushCurrent(cuda_->cuda_ctx); r != CUDA_SUCCESS)
            throw Error(std::string("alpha conversion: cuCtxPushCurrent: ") + getCudaDrvErrorString(r));
        std::string error;
        try {
            call();
        } catch (const std::exception &e) {
            error = e.what();
        }
        CUcontext previous;
        cuCtxPopCurrent(&previous);
        if (!error.empty()) throw Error(error);
    }

public:
    /// Pictures of `format` (of a reader family: avp::mixer::alphaFormatProblem says so) and this
    /// size into frames of `storage`: AV_PIX_FMT_BGRA, or a canvas format (yuvaCanvasFormat) of
    /// transfer `canvas`, which makes alpha layers.
    AlphaConverter(const std::shared_ptr<HWAccelDevice> &device, AVPixelFormat format, int width, int height,
                   AVPixelFormat storage, AVColorTransferCharacteristic canvas, bool interlaced):
        cuda_(static_cast<AVCUDADeviceContext *>(reinterpret_cast<AVHWDeviceContext *>(device->deviceContext()->data)->hwctx)),
        format_(format), storage_(storage), width_(width), height_(height), interlaced_(interlaced) {
        const bool bgra = storage == AV_PIX_FMT_BGRA;
        if (!bgra && !avp::mixer::yuvaCanvasFormat(storage))
            throw Error(std::string("alpha conversion: no alpha layer is stored as ") + av_get_pix_fmt_name(storage));
        target_ = avp::mixer::alphaTarget(storage, avp::mixer::kernelTransfer(canvas), avp::mixer::kGraphicSdrWhite,
                                          avp::mixer::kGraphicHdrPeak, interlaced);
        if (!bgra) yuva_ = avp::mixer::yuvaLayout(storage, width, height);
        setSource(AVCOL_SPC_UNSPECIFIED, AVCOL_RANGE_UNSPECIFIED, false);
        inContext([&] {
            const std::string image(avpl_alpha_convert_ptx, avpl_alpha_convert_ptx + avpl_alpha_convert_ptx_len);
            CUresult r = cuModuleLoadDataEx(&module_, image.c_str(), 0, nullptr, nullptr);
            const char *entry = bgra ? "alpha_to_bgra" : avp::mixer::alphaYuvaHdr(target_) ? "alpha_to_yuva_hdr" : "alpha_to_yuva";
            if (r == CUDA_SUCCESS && (r = cuModuleGetFunction(&kernel_, module_, entry)) != CUDA_SUCCESS)
                cuModuleUnload(module_);
            if (r != CUDA_SUCCESS) throw Error(std::string("alpha conversion: loading the kernels: ") + getCudaDrvErrorString(r));
        });
    }
    AlphaConverter(const AlphaConverter &) = delete;
    AlphaConverter &operator=(const AlphaConverter &) = delete;
    ~AlphaConverter() override {
        if (module_ && cuCtxPushCurrent(cuda_->cuda_ctx) == CUDA_SUCCESS) {
            cuModuleUnload(module_);
            CUcontext previous;
            cuCtxPopCurrent(&previous);
        }
    }

    /// What the next pictures are: their Y'CbCr matrix and range (unspecified: BT.709 from 720 rows
    /// up, BT.601 below; limited range) and whether their colour is premultiplied already.
    void setSource(AVColorSpace space, AVColorRange range, bool premultiplied) {
        reader_ = avp::mixer::alphaReader(format_, width_, height_, space, range, premultiplied);
        if (key_format_ != AV_PIX_FMT_NONE) avp::mixer::alphaKeyReader(reader_, key_format_, key_full_, premultiplied);
        avp::mixer::alphaIdentity(reader_, target_);
    }

    /// The pictures are the fill of a key and fill pair whose key frames are `format`
    /// (avp::mixer::alphaKeyProblem says whether its luma can be read): alpha is the key's luma,
    /// of full range or a key signal's limited one. Before setSource().
    void setKey(AVPixelFormat format, bool full_range) {
        key_format_ = format;
        key_full_ = full_range;
    }

    /// Bytes a frame needs behind its own planes: an alpha layer's A and Ac, nothing for bgra.
    size_t extraFrameBytes() const { return yuva_.bytes; }

    void launch(CUstream stream, CUdeviceptr staged, const RawPictureLayout &layout, AVFrame *frame, CUdeviceptr extra) override {
        for (int i = 0; i < 4; ++i) {
            reader_.plane[i] = staged + layout.plane_offset[i];
            reader_.pitch[i] = layout.row_bytes[i];
        }
        launchInto(stream, frame, extra);
    }

    /// A key and fill pair on the device (CUDA frames of the formats given to the constructor and
    /// setKey(), of this size) into `frame`, whose extra bytes are at `extra`: queued on the
    /// device's own stream, behind whatever wrote the two pictures there, and waited for, so all
    /// three frames may be let go on return.
    void convertFrames(const AVFrame *fill, const AVFrame *key, AVFrame *frame, CUdeviceptr extra) {
        for (int i = 0; i < 4; ++i) {
            reader_.plane[i] = reinterpret_cast<CUdeviceptr>(fill->data[i]);
            reader_.pitch[i] = fill->linesize[i];
        }
        reader_.key_plane = reinterpret_cast<CUdeviceptr>(key->data[0]);
        reader_.key_pitch = key->linesize[0];
        inContext([&] {
            launchInto(cuda_->stream, frame, extra);
            if (const CUresult r = cuStreamSynchronize(cuda_->stream); r != CUDA_SUCCESS)
                throw Error(std::string("alpha conversion: cuStreamSynchronize: ") + getCudaDrvErrorString(r));
        });
    }

private:
    // Queues the kernel that makes `frame` of the picture the reader's planes point at.
    void launchInto(CUstream stream, AVFrame *frame, CUdeviceptr extra) {
        for (int i = 0; i < 4; ++i) {
            target_.plane[i] = reinterpret_cast<CUdeviceptr>(frame->data[i]);
            target_.pitch[i] = frame->linesize[i];
        }
        if (yuva_.bytes) {
            if (!extra) throw Error("alpha conversion: the frame has no room for its alpha planes");
            avp::mixer::attachYuvaPlanes(frame, extra, yuva_);
            target_.plane[2] = extra;
            target_.plane[3] = extra + yuva_.ac_offset;
            target_.pitch[2] = yuva_.a_pitch;
            target_.pitch[3] = yuva_.ac_pitch;
        }
        unsigned grid_x, grid_y;
        avp::mixer::alphaGrid(width_, height_, yuva_.bytes ? target_.log2_ch : 0, grid_x, grid_y);
        void *args[] = {&reader_, &target_};
        if (const CUresult r = cuLaunchKernel(kernel_, grid_x, grid_y, 1, avp::mixer::kAlphaBlockX, avp::mixer::kAlphaBlockY, 1, 0,
                                              stream, args, nullptr); r != CUDA_SUCCESS)
            throw Error(std::string("alpha conversion: cuLaunchKernel: ") + getCudaDrvErrorString(r));
    }
};
