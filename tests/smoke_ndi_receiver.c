// Run in isolation with the NDI SDK and patched FFmpeg (see doc/mixer.md).
// A real local publisher sends a single graphic, holds it, changes it, then
// goes offline briefly and finally stays offline past the watchdog.
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <Processing.NDI.Lib.h>
#include <libavdevice/avdevice.h>
#include <libavformat/avformat.h>
#include <libavutil/time.h>

static NDIlib_send_instance_t sender;
static int64_t deadline, next_action, reconnects;
static int connected, phase;
static const NDIlib_send_create_t settings = { .p_ndi_name = "avp-recovery-test" };

static void picture(void)
{
    static uint8_t pixels[320 * 180 * 4];
    NDIlib_video_frame_v2_t video = {
        .xres = 320, .yres = 180, .FourCC = NDIlib_FourCC_video_type_BGRA,
        .frame_rate_N = 25, .frame_rate_D = 1, .picture_aspect_ratio = 16.0f / 9,
        .frame_format_type = NDIlib_frame_format_type_progressive,
        .timecode = NDIlib_send_timecode_synthesize, .p_data = pixels, .line_stride_in_bytes = 320 * 4,
    };
    memset(pixels, 255, sizeof(pixels));
    for (size_t i = 0; i < sizeof(pixels); i += 4)
        pixels[i] = phase * 70;
    NDIlib_send_send_video_v2(sender, &video);
}

static int status(AVFormatContext *s, int type, void *data, size_t size)
{
    if (type == MKBETAG('N','D','I','S')) {
        const int64_t *stats = data;
        assert(size == 4 * sizeof(*stats));
        if (connected != stats[0])
            fprintf(stderr, "connected=%lld frames=%lld dropped=%lld reconnects=%lld\n",
                    (long long)stats[0], (long long)stats[1], (long long)stats[2], (long long)stats[3]);
        connected = stats[0];
        reconnects = stats[3];
    }
    return 0;
}

// Drive the test from the input's polling thread so no sender needs to run outside the test.
static int poll_sender(void *opaque)
{
    int64_t now = av_gettime_relative();
    if (now >= deadline) return 1;
    if (now < next_action) return 0;
    if (phase == 2 && !sender) {
        sender = NDIlib_send_create(&settings);
        assert(sender);
        fprintf(stderr, "Sender restarted as %s\n", NDIlib_send_get_source_name(sender)->p_ndi_name);
    }
    if (phase < 3 && sender && connected && NDIlib_send_get_no_connections(sender, 0)) {
        picture();
        phase++;
        next_action = INT64_MAX;
    }
    return 0;
}

static AVFormatContext *open_graphic(void)
{
    AVFormatContext *s = avformat_alloc_context();
    AVDictionary *opts = NULL;
    const AVInputFormat *fmt = av_find_input_format("libndi_newtek");
    assert(fmt && s);
    s->interrupt_callback.callback = poll_sender;
    s->control_message_cb = status;
    av_dict_set(&opts, "disconnect_timeout", "10", 0);
    av_dict_set(&opts, "video_only", "1", 0);
    av_dict_set(&opts, "probesize", "32", 0);
    av_dict_set(&opts, "color_format", "bgra", 0);
    av_dict_set(&opts, "extra_ips", "127.0.0.1", 0);
    av_dict_set(&opts, "wait_sources", "5", 0);
    const char *name = NDIlib_send_get_source_name(sender)->p_ndi_name;
    fprintf(stderr, "Opening %s\n", name);
    assert(avformat_open_input(&s, name, fmt, &opts) == 0);
    assert(!av_dict_count(opts));
    assert(avformat_find_stream_info(s, NULL) >= 0);
    return s;
}

int main(void)
{
    assert(NDIlib_initialize());
    sender = NDIlib_send_create(&settings);
    assert(sender);
    avdevice_register_all();
    AVPacket *pkt = av_packet_alloc();
    deadline = av_gettime_relative() + 50000000;
    AVFormatContext *s = open_graphic();
    assert(av_read_frame(s, pkt) == 0 && phase == 1);
    av_packet_unref(pkt);
    fprintf(stderr, "First picture received, holding for 12 seconds\n");
    next_action = av_gettime_relative() + 12000000;
    assert(av_read_frame(s, pkt) == 0 && phase == 2 && !reconnects);
    av_packet_unref(pkt);
    NDIlib_send_destroy(sender);
    sender = NULL;
    next_action = av_gettime_relative() + 2500000;
    int ret = av_read_frame(s, pkt);
    if (ret == AVERROR(ETIMEDOUT)) {
        // The sender can relaunch on a new endpoint. Reopen by name just as
        // the input group's automatic restart does after the grace period.
        assert(sender && phase == 2 && !connected);
        avformat_close_input(&s);
        s = open_graphic();
        ret = av_read_frame(s, pkt);
    } else {
        assert(reconnects == 1);
    }
    assert(ret == 0 && phase == 3);
    av_packet_unref(pkt);
    NDIlib_send_destroy(sender);
    sender = NULL;
    int64_t start = av_gettime_relative();
    assert(av_read_frame(s, pkt) == AVERROR(ETIMEDOUT));
    assert(av_gettime_relative() - start >= 10000000);
    av_packet_free(&pkt);
    avformat_close_input(&s);
    NDIlib_destroy();
    puts("NDI receiver recovery passed");
    return 0;
}
