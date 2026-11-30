// PinnedFrameMemory on a real GPU, counting the driver calls it makes: decoder pools made ahead and
// kept across a reopen, the budget, and host_to_cuda's staged uploader. Exits 77 without CUDA or FFV1.
#include "cuda.hpp"
#include "nodes/hwaccel/CudaPinnedUploader.hpp"
#include "pinned_frame_memory.hpp"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace {

constexpr int kWidth = 320, kHeight = 240, kFrames = 12;

tcuMemHostAlloc *real_alloc = nullptr;
tcuMemFreeHost *real_free = nullptr;
std::atomic<bool> refusing{false};
std::atomic<int> allocs{0}, frees{0};
CUresult CUDAAPI hostAlloc(void **block, size_t bytes, unsigned int flags) {
    ++allocs;
    return refusing ? CUDA_ERROR_OUT_OF_MEMORY : real_alloc(block, bytes, flags);
}
CUresult CUDAAPI freeHost(void *block) {
    ++frees;
    return real_free(block);
}

bool waitFor(const std::function<bool()> &done) {
    for (int i = 0; i < 500; ++i) {
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return done();
}

using Codec = std::unique_ptr<AVCodecContext, void (*)(AVCodecContext *)>;
Codec codecContext(const AVCodec *codec) {
    return Codec(avcodec_alloc_context3(codec), [](AVCodecContext *c) { avcodec_free_context(&c); });
}

// Pictures with alpha, every one different, and their lossless FFV1 packets.
struct Clip {
    std::vector<av::VideoFrame> pictures;
    std::vector<AVPacket *> packets;
    AVCodecParameters *stream = avcodec_parameters_alloc();
    ~Clip() {
        for (AVPacket *&packet: packets) av_packet_free(&packet);
        avcodec_parameters_free(&stream);
    }
    bool encode() {
        const AVCodec *ffv1 = avcodec_find_encoder(AV_CODEC_ID_FFV1);
        if (!ffv1) return false;
        Codec encoder = codecContext(ffv1);
        encoder->width = kWidth;
        encoder->height = kHeight;
        encoder->pix_fmt = AV_PIX_FMT_YUVA444P;
        encoder->time_base = {1, 25};
        if (avcodec_open2(encoder.get(), ffv1, nullptr) < 0) return false;
        avcodec_parameters_from_context(stream, encoder.get());
        for (int n = 0; n <= kFrames; ++n) {
            if (n < kFrames) {
                av::VideoFrame picture;
                AVFrame *raw = picture.raw();
                raw->format = AV_PIX_FMT_YUVA444P;
                raw->width = kWidth;
                raw->height = kHeight;
                raw->pts = n;
                assert(av_frame_get_buffer(raw, 0) >= 0);
                for (int p = 0; p < 4; ++p)
                    for (int y = 0; y < kHeight; ++y)
                        for (int x = 0; x < kWidth; ++x) raw->data[p][y * raw->linesize[p] + x] = uint8_t(n * 31 + p * 7 + x + y * 3);
                assert(avcodec_send_frame(encoder.get(), raw) >= 0);
                pictures.push_back(picture);
            } else {
                avcodec_send_frame(encoder.get(), nullptr);
            }
            for (;;) {
                AVPacket *packet = av_packet_alloc();
                if (avcodec_receive_packet(encoder.get(), packet) < 0) {
                    av_packet_free(&packet);
                    break;
                }
                packets.push_back(packet);
            }
        }
        return packets.size() == size_t(kFrames);
    }
};

// Decodes and checks every picture; returns how many came from page-locked blocks. `made_ahead`: blocks
// to wait for after prepare(); `last`: receives the last frame, kept out of the decoder.
int decode(const Clip &clip, const std::shared_ptr<avp::PinnedFrameMemory> &memory, const std::shared_ptr<HWAccelDevice> &device,
           const char *name, int made_ahead, AVFrame *last = nullptr) {
    auto pool = std::make_shared<avp::PinnedFramePool>(memory, device, name, 4);
    const int before = allocs;
    pool->prepare(clip.stream);
    if (made_ahead) assert(waitFor([&] { return allocs - before >= made_ahead; }));
    const AVCodec *ffv1 = avcodec_find_decoder(AV_CODEC_ID_FFV1);
    Codec decoder = codecContext(ffv1);
    avcodec_parameters_to_context(decoder.get(), clip.stream);
    decoder->thread_count = 2;
    decoder->thread_type = FF_THREAD_FRAME;
    decoder->opaque = pool.get();
    decoder->get_buffer2 = [](AVCodecContext *c, AVFrame *frame, int flags) {
        return static_cast<avp::PinnedFramePool *>(c->opaque)->getBuffer(c, frame, flags);
    };
    assert(avcodec_open2(decoder.get(), ffv1, nullptr) >= 0);
    int pinned = 0, n = 0;
    AVFrame *frame = av_frame_alloc();
    const auto receive = [&] {
        while (avcodec_receive_frame(decoder.get(), frame) >= 0) {
            const AVFrame *source = clip.pictures[n++].raw();
            pinned += memory->holds(frame);
            for (int p = 0; p < 4; ++p)
                for (int y = 0; y < kHeight; ++y)
                    assert(!std::memcmp(frame->data[p] + y * frame->linesize[p], source->data[p] + y * source->linesize[p], kWidth));
            if (last && n == kFrames)
                av_frame_move_ref(last, frame);
            else
                av_frame_unref(frame);
        }
    };
    for (AVPacket *packet: clip.packets) {
        assert(avcodec_send_packet(decoder.get(), packet) >= 0);
        receive();
    }
    avcodec_send_packet(decoder.get(), nullptr);
    receive();
    av_frame_free(&frame);
    assert(n == kFrames);
    return pinned;
}

// A device-to-host (`host`) or device-to-device copy of `rows` rows of `width` bytes.
CUDA_MEMCPY2D copy2D(CUdeviceptr src, size_t src_pitch, void *dst, size_t dst_pitch, size_t width, size_t rows, bool host) {
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = src;
    copy.srcPitch = src_pitch;
    copy.dstMemoryType = host ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
    if (host) copy.dstHost = dst;
    else copy.dstDevice = reinterpret_cast<CUdeviceptr>(dst);
    copy.dstPitch = dst_pitch;
    copy.WidthInBytes = width;
    copy.Height = rows;
    return copy;
}

// The staged picture is the frame: plane by plane, device to device.
struct CopyConvert: DeviceConvert {
    void launch(CUstream stream, CUdeviceptr staged, const RawPictureLayout &layout, AVFrame *frame, CUdeviceptr) override {
        for (int i = 0; i < 4 && layout.row_bytes[i]; ++i) {
            const CUDA_MEMCPY2D copy = copy2D(staged + CUdeviceptr(layout.plane_offset[i]), size_t(layout.row_bytes[i]),
                                              frame->data[i], size_t(frame->linesize[i]), size_t(layout.row_bytes[i]),
                                              size_t(layout.rows[i]), false);
            if (cuMemcpy2DAsync(&copy, stream) != CUDA_SUCCESS) throw Error("test conversion: cuMemcpy2DAsync");
        }
    }
};

// A BGRA picture in libavcodec's own (pageable) buffers, every byte set from `seed`.
av::VideoFrame bgra(uint8_t seed) {
    av::VideoFrame frame;
    AVFrame *raw = frame.raw();
    raw->format = AV_PIX_FMT_BGRA;
    raw->width = kWidth;
    raw->height = kHeight;
    assert(av_frame_get_buffer(raw, 0) >= 0);
    for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth * 4; ++x) raw->data[0][y * raw->linesize[0] + x] = uint8_t(seed + y * 7 + x);
    return frame;
}

// `page_locked`: what the uploader is told the picture is (it is pageable all the same).
void assertUploaded(CUcontext context, CudaPinnedUploader &uploader, uint8_t seed, bool page_locked = false) {
    const av::VideoFrame host = bgra(seed);
    const av::VideoFrame device = uploader.uploadPicture(host.raw(), page_locked);
    std::vector<uint8_t> back(size_t(kWidth) * 4 * kHeight);
    assert(cuCtxPushCurrent(context) == CUDA_SUCCESS);
    const CUDA_MEMCPY2D copy = copy2D(reinterpret_cast<CUdeviceptr>(device.raw()->data[0]), size_t(device.raw()->linesize[0]),
                                      back.data(), size_t(kWidth) * 4, size_t(kWidth) * 4, kHeight, true);
    assert(cuMemcpy2D(&copy) == CUDA_SUCCESS);
    CUcontext previous;
    cuCtxPopCurrent(&previous);
    for (int y = 0; y < kHeight; ++y)
        assert(!std::memcmp(back.data() + y * kWidth * 4, host.raw()->data[0] + y * host.raw()->linesize[0], kWidth * 4));
}

}   // namespace

int main() {
    AVBufferRef *context_ref = nullptr;
    Clip clip;
    if (global_cuda.has_errors || av_hwdevice_ctx_create(&context_ref, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr, 0) < 0 ||
        !clip.encode()) {
        std::puts("no CUDA device or no FFV1 encoder");
        return 77;
    }
    auto device = std::make_shared<HWAccelDevice>(context_ref);
    const CUcontext context = static_cast<AVCUDADeviceContext *>(
        reinterpret_cast<AVHWDeviceContext *>(device->deviceContext()->data)->hwctx)->cuda_ctx;
    real_alloc = cuMemHostAlloc;
    real_free = cuMemFreeHost;
    cuMemHostAlloc = &hostAlloc;
    cuMemFreeHost = &freeHost;
    {
        // Made ahead, read where decoded.
        auto memory = std::make_shared<avp::PinnedFrameMemory>();
        assert(decode(clip, memory, device, "clip", 4) == kFrames);
        // Closed and reopened (a restart): the same blocks, no driver call either way.
        std::this_thread::sleep_for(std::chrono::milliseconds(200));   // nothing the keeper was doing is left
        const int made = allocs;
        const size_t bytes = memory->bytes();
        assert(frees == 0 && memory->spareBytes() == bytes);
        AVFrame *held = av_frame_alloc();
        assert(decode(clip, memory, device, "clip", 0, held) == kFrames);
        assert(allocs == made && frees == 0 && memory->bytes() == bytes);
        // Reopened while the old pool's last frame is out (FFmpeg returns none of its blocks before
        // it): blocks of its own, made ahead, besides the spare ones.
        const int spare = int(memory->spareBytes() / (bytes / size_t(made)));
        assert(spare < 4);
        assert(decode(clip, memory, device, "clip", 4 - spare) == kFrames);
        assert(memory->bytes() > bytes && frees == 0);
        av_frame_free(&held);   // the old pool's blocks come back, spare
        assert(memory->spareBytes() == memory->bytes());
    }
    // The memory gone, its spare blocks went back to the driver.
    assert(frees == allocs);
    {
        // Past the budget: no block is made, and every frame comes whole all the same.
        auto memory = std::make_shared<avp::PinnedFrameMemory>();
        memory->setBudget(1);
        const int made = allocs;
        assert(decode(clip, memory, device, "budgeted clip", 0) == 0);
        assert(allocs == made && memory->bytes() == 0);
    }
    CopyConvert convert;
    {
        // The uploader's block: asked for after kStagingSwitch pageable pictures, given back after as
        // many page-locked ones; pictures are right before it is ready and after.
        auto memory = std::make_shared<avp::PinnedFrameMemory>();
        CudaPinnedUploader uploader(device, AV_PIX_FMT_BGRA, kWidth, kHeight, AV_PIX_FMT_BGRA, &convert, memory, "uploader");
        for (int n = 1; n < CudaPinnedUploader::kStagingSwitch; ++n) assertUploaded(context, uploader, uint8_t(n));
        assert(!uploader.staging());
        assertUploaded(context, uploader, 1);
        assert(uploader.staging() && waitFor([&] { return memory->bytes() > 0; }));
        assertUploaded(context, uploader, 2);
        assert(memory->spareBytes() == 0);   // the uploader holds it
        for (int n = 1; n < CudaPinnedUploader::kStagingSwitch; ++n) assertUploaded(context, uploader, uint8_t(n), true);
        assertUploaded(context, uploader, 3);   // one pageable picture among them: the block is kept
        assert(uploader.staging() && memory->spareBytes() == 0);
        for (int n = 1; n <= CudaPinnedUploader::kStagingSwitch; ++n) assertUploaded(context, uploader, uint8_t(n), true);
        assert(!uploader.staging() && memory->bytes() > 0 && memory->spareBytes() == memory->bytes());
    }
    {
        // The driver refuses page-locked memory: every picture goes up from its own planes.
        refusing = true;
        auto memory = std::make_shared<avp::PinnedFrameMemory>();
        CudaPinnedUploader uploader(device, AV_PIX_FMT_BGRA, kWidth, kHeight, AV_PIX_FMT_BGRA, &convert, memory, "refused uploader");
        const int made = allocs;
        for (int n = 1; n < CudaPinnedUploader::kStagingSwitch; ++n) assertUploaded(context, uploader, uint8_t(n));
        assert(allocs == made);   // not asked for yet
        for (uint8_t seed = 10; seed < 15; ++seed) {
            assertUploaded(context, uploader, seed);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        assert(memory->bytes() == 0 && allocs - made >= 1 && allocs - made <= 2);   // asked again after a second, not per picture
        refusing = false;
    }
    cuMemHostAlloc = real_alloc;
    cuMemFreeHost = real_free;
    std::puts("ok");
    return 0;
}
