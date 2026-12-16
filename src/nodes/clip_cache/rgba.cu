// The loader supplies packed CUDA RGBA with a device-dependent row pitch.
// JPEG receives RGB only. A single word tells the host whether to keep alpha
// (bit 0: at least one visible pixel, bit 1: at least one non-opaque pixel).
extern "C" __global__ void split_rgba(const unsigned char* input, int pitch, int width, int height,
                                      unsigned char* rgb, unsigned char* alpha, unsigned* flags) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned bits = 0;
    if (x < width && y < height) {
        const int i = y * width + x;
        const uchar4 pixel = reinterpret_cast<const uchar4*>(input + y * pitch)[x];
        rgb[3*i] = pixel.x;
        rgb[3*i+1] = pixel.y;
        rgb[3*i+2] = pixel.z;
        alpha[i] = pixel.w;
        bits = (pixel.w != 0) | ((pixel.w != 255) << 1);
    }
    const unsigned visible = __ballot_sync(0xffffffffu, bits & 1);
    const unsigned translucent = __ballot_sync(0xffffffffu, bits & 2);
    if (threadIdx.x == 0)
        atomicOr(flags, unsigned(visible != 0) | ((translucent != 0) << 1));
}

// Null RGB denotes a transparent frame. Null alpha with RGB is opaque.
extern "C" __global__ void merge_rgba(unsigned char* output, int pitch, int width, int height,
                                      const unsigned char* rgb, const unsigned char* alpha) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const int i = y * width + x;
    reinterpret_cast<uchar4*>(output + y * pitch)[x] =
        rgb ? make_uchar4(rgb[3*i], rgb[3*i+1], rgb[3*i+2], alpha ? alpha[i] : 255)
            : make_uchar4(0, 0, 0, 0);
}
