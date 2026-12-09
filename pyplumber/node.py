from __future__ import annotations

import threading

class NodeBase():
    def __init__(self, args: dict):
        self._avplumber = None
        self._args = args
        self._wrapper = None

    def _avplumber_initialized(self):
        pass

    def process(self):
        pass

    def doStart(self):
        pass

    def doStop(self):
        pass

    def start(self):
        assert self._wrapper is not None, "Node not added to manager"
        self._wrapper.start()

    def stop(self):
        assert self._wrapper is not None, "Node not added to manager"
        self._wrapper.stop()

    @property
    def parameters(self):
        return self._args

    def add_to_avplumber(self, avplumber: 'AVPlumber'):
        self._avplumber = avplumber
        self._avplumber_initialized()


class PythonNode(NodeBase):
    TYPE = "python_node"

    def __init__(self, args: dict):
        explicit_type = args.get("type")
        src_edges = args.get("src")
        no_inputs = src_edges is None
        single_input = isinstance(src_edges, str)
        multi_input = isinstance(src_edges, list)
        dst_edges = args.get("dst")
        no_outputs = dst_edges is None
        single_output = isinstance(dst_edges, str)
        multi_output = isinstance(dst_edges, list)

        if explicit_type is not None:
            self.TYPE = explicit_type
        else:
            if single_input and single_output:
                self.TYPE = "python_node_siso"
            elif single_input and multi_output:
                self.TYPE = "python_node_simo"
            elif multi_input and single_output:
                self.TYPE = "python_node_miso"
            elif multi_input and multi_output:
                self.TYPE = "python_node_mimo"
            elif no_inputs and single_output:
                self.TYPE = "python_node_so"
            elif no_inputs and multi_output:
                self.TYPE = "python_node_mo"
            elif single_input and no_outputs:
                self.TYPE = "python_node_si"
            elif multi_input and no_outputs:
                self.TYPE = "python_node_mi"
            else:
                raise ValueError(f"Invalid number of source or destination edges: {src_edges} / {dst_edges}")

        data_type = args.get("data_type", "VideoFrame")
        self._src_data_type = args.get("src_data_type", data_type)
        self._dst_data_type = args.get("dst_data_type", data_type)
        params = args | { "type": self.TYPE, "type_python": self.__class__.__name__ }
        super().__init__(params)
        self._wrapper = None

    def python_node_created(self, wrapper):
        self._wrapper = wrapper

    def process(self):
        raise NotImplementedError("process() must be implemented in subclass")

    def _avplumber_initialized(self):
        super()._avplumber_initialized()
        src_edges = self.parameters.get("src", [])
        if isinstance(src_edges, str):
            self._src = self._avplumber.getEdge(src_edges, self._src_data_type)
            assert self._src is not None, f"Source edge {src_edges} not found"
        else:
            self._src = {}
            for src_edge in src_edges:
                self._src[src_edge] = self._avplumber.getEdge(src_edge, self._src_data_type)
                assert self._src[src_edge] is not None, f"Source edge {src_edge} not found"

        dst_edges = self.parameters.get("dst", [])
        if isinstance(dst_edges, str):
            self._dst = self._avplumber.getEdge(dst_edges, self._dst_data_type)
            assert self._dst is not None, f"Destination edge {dst_edges} not found"
        else:
            self._dst = {}
            for dst_edge in dst_edges:
                self._dst[dst_edge] = self._avplumber.getEdge(dst_edge, self._dst_data_type)
                assert self._dst[dst_edge] is not None, f"Destination edge {dst_edge} not found"


class InternalNode(NodeBase):
    def __init__(self, parameters: dict, *args, **kwargs):
        params = parameters | kwargs | { "type": self.TYPE }
        super().__init__(params)


class Input(InternalNode):
    """Live ingest (``input``): reads a feed once, forward, as it arrives: SRT, UDP, RTP, RTMP,
    RTSP, RIST, an MXL or NDI flow (``pyplumber.live_inputs.is_live_input``). No seeking, looping,
    pausing or speed control; keeps the source's timestamps. Takes ``dst`` or ``routing``.
    It may also read a file once, front to back, when nothing plays it back."""
    TYPE = "input"


class InputRec(InternalNode):
    """Playback (``input_rec``): files, recordings and replays. Seeks, loops, starts and stops
    at timestamps, pauses, changes speed, joins seek teams, and starts timestamps at zero unless
    ``keep_source_ts``. Not for live feeds (``pyplumber.live_inputs.is_live_input``): use ``Input``."""
    TYPE = "input_rec"


class Demux(InternalNode):
    TYPE = "demux"


class DecVideo(InternalNode):
    TYPE = "dec_video"


class CudaToV210(InternalNode):
    TYPE = "cuda_to_v210"


class DecAudio(InternalNode):
    TYPE = "dec_audio"


class SpeedAudio(InternalNode):
    TYPE = "speed_audio"


class SpeedVideo(InternalNode):
    TYPE = "speed_video"


class ForceFPS(InternalNode):
    TYPE = "force_fps"


class ForceKeyFrame(InternalNode):
    TYPE = "force_keyframe"


class Pause(InternalNode):
    TYPE = "pause"


PauseAudio = Pause


class RealtimeVideoFrame(InternalNode):
    TYPE = "realtime<av::VideoFrame>"


class Realtime(InternalNode):
    TYPE = "realtime"


class ClipCache(InternalNode):
    TYPE = "clip_cache"


class RepeatLastFrame(InternalNode):
    TYPE = "repeat_last_frame"


class RescaleVideo(InternalNode):
    TYPE = "rescale_video"


class ResampleAudio(InternalNode):
    TYPE = "resample_audio"


class FilterVideo(InternalNode):
    TYPE = "filter_video"


class IpcDmabufSource(InternalNode):
    TYPE = "ipc_dmabuf_source"


class IpcDmabufSink(InternalNode):
    TYPE = "ipc_dmabuf_sink"


class IOSurfaceSink(InternalNode):
    TYPE = "iosurface_sink"


class IOSurfaceSource(InternalNode):
    TYPE = "iosurface_source"


class MetalTestPattern(InternalNode):
    TYPE = "metal_test_pattern"


class MetalRectOverlay(InternalNode):
    TYPE = "metal_rect_overlay"


class MetalCompositor(InternalNode):
    TYPE = "metal_compositor"


class MetalUpload(InternalNode):
    TYPE = "metal_upload"


class MetalTransition(InternalNode):
    TYPE = "metal_transition"


class MetalKeyer(InternalNode):
    TYPE = "metal_keyer"


class DrmPrimeToCuda(InternalNode):
    TYPE = "drm_prime_to_cuda"


class RawVideoFileCuda(InternalNode):
    TYPE = "raw_video_file_cuda"


class PackedToCuda(InternalNode):
    TYPE = "packed_to_cuda"


class DrmPrimeToEglImage(InternalNode):
    TYPE = "drm_prime_to_egl_image"


class EglImageCudaOverlay(InternalNode):
    TYPE = "egl_image_cuda_overlay"


class CudaToEglImage(InternalNode):
    TYPE = "cuda_to_egl_image"


class Split(InternalNode):
    TYPE = "split"


class JoinMetadata(InternalNode):
    TYPE = "join_metadata"


class SoftJoinMetadataFrame(InternalNode):
    TYPE = "soft_join_metadata_frame"


class SoftJoinMetadata(SoftJoinMetadataFrame):
    """Backward-compatible alias for soft_join_metadata_frame. """
    TYPE = "soft_join_metadata"


class SoftJoinVideoFrame(InternalNode):
    TYPE = "soft_join_video_frame"


class ObjectTracker(InternalNode):
    TYPE = "object_tracker"


class LumaDiff(InternalNode):
    TYPE = "luma_diff"


class HogDiff(InternalNode):
    TYPE = "hog_diff"


class CudaSceneDiff(InternalNode):
    TYPE = "cuda_scene_diff"


class CudaCameraMotion(InternalNode):
    TYPE = "cuda_camera_motion"


class LumaSceneCut(InternalNode):
    TYPE = "luma_scene_cut"


class DrawTrail(InternalNode):
    TYPE = "draw_trail"


class DrawBBox(InternalNode):
    TYPE = "draw_bbox"


class DrawBBoxLabels(InternalNode):
    TYPE = "draw_bbox_labels"


class DrawSegMask(InternalNode):
    TYPE = "draw_segmask"


class DrawKeypoints(InternalNode):
    TYPE = "draw_keypoints"


class MlDebug(InternalNode):
    TYPE = "ml_debug"


class SmoothTimestamps(InternalNode):
    TYPE = "smooth_timestamps"


class SmoothCropViewport(InternalNode):
    TYPE = "smooth_crop_viewport"


class CropMetadataCuda(InternalNode):
    TYPE = "crop_metadata_cuda"


class AssumeVideoFormat(InternalNode):
    TYPE = "assume_video_format"


class AssumeAudioFormat(InternalNode):
    TYPE = "assume_audio_format"


class EncVideo(InternalNode):
    TYPE = "enc_video"


class NvjpegEnc(InternalNode):
    TYPE = "nvjpeg_enc"


class Nvjpeg2kEnc(InternalNode):
    TYPE = "nvjpeg2k_enc"


class Nvjpeg2kDec(InternalNode):
    TYPE = "nvjpeg2k_dec"


class Bsf(InternalNode):
    TYPE = "bsf"


class PacketRelay(InternalNode):
    TYPE = "packet_relay"


class Mux(InternalNode):
    TYPE = "mux"


class Output(InternalNode):
    TYPE = "output"


class MuxNb(InternalNode):
    TYPE = "mux_nb"


class OutputNb(InternalNode):
    TYPE = "output_nb"

class OneToMany(InternalNode):
    TYPE = "one_to_many"
class OneToManyNb(InternalNode):
    TYPE = "one_to_many_nb"
class SourceSwitcher(InternalNode):
    TYPE = "source_switcher"
class PreheatVideoRouter(InternalNode):
    TYPE = "preheat_video_router"
class CudaRectOverlay(InternalNode):
    TYPE = "cuda_rect_overlay"
class CudaTransform(InternalNode):
    TYPE = "cuda_transform"
class MixerCompositor(InternalNode):
    TYPE = "mixer_compositor"
class MixerDelivery(InternalNode):
    TYPE = "mixer_delivery"
class MixerKeyer(InternalNode):
    TYPE = "mixer_keyer"
class ResampleAudio(InternalNode):
    TYPE = "resample_audio"
class ResampleAudioForwardChannels(InternalNode):
    TYPE = "resample_audio_forward_channels"
class FilterAudio(InternalNode):
    TYPE = "filter_audio"
class EncAudio(InternalNode):
    TYPE = "enc_audio"
class AudioMixer(InternalNode):
    TYPE = "audio_mixer"
class WriteAudioEnvelope(InternalNode):
    TYPE = "write_audio_envelope"


class NullSink(InternalNode):
    TYPE = "null_sink"


class SentinelVideo(InternalNode):
    TYPE = "sentinel_video"


class SentinelAudio(InternalNode):
    TYPE = "sentinel_audio"


class PictureBufferSink(InternalNode):
    TYPE = "picture_buffer_sink"


class FakeVideoFormat(InternalNode):
    TYPE = "fake_video_format"


class FakeAudioMetadata(InternalNode):
    TYPE = "fake_audio_metadata"
