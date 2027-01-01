// GodsEye Replayer offline decoder bridge for FFmpeg 7.1.6.
// One WebAssembly instance per pass. All external data stays in linear memory.
#include <libavcodec/avcodec.h>
#include <libavutil/mem.h>
#include <stdint.h>
#include <string.h>
#define EXPORT(x) __attribute__((export_name(#x)))
#ifndef GE_CODEC_ID
#define GE_CODEC_ID AV_CODEC_ID_HEVC
#endif
static AVCodecContext *ctx;
static AVPacket *pkt;
static AVFrame *frame;
static uint8_t *pixels;
static int width, height;
EXPORT(setup) uint8_t *setup(int w, int h, int bytes) {
    if (w <= 0 || h <= 0 || w > 8192 || h > 8192 || w*h > 4096*2160 ||
        ((w|h) & 1) || bytes<=0 || bytes>1048576) return NULL;
    const AVCodec *codec=avcodec_find_decoder(GE_CODEC_ID);
    if (!codec || !(ctx=avcodec_alloc_context3(codec))) return NULL;
    ctx->width=width=w; ctx->height=height=h;
    ctx->max_pixels=4352*2304;
    ctx->thread_count=1; ctx->thread_type=0;
    ctx->extradata_size=bytes;
    ctx->extradata=av_mallocz(bytes+AV_INPUT_BUFFER_PADDING_SIZE);
    frame=av_frame_alloc();
    pkt=av_packet_alloc();
    pixels=av_malloc(w*h*3/2);
    return frame && pkt && pixels ? ctx->extradata : NULL;
}
EXPORT(begin) int begin(void) { return avcodec_open2(ctx,ctx->codec,NULL); }
EXPORT(packet) uint8_t *packet(int size,int index) {
    av_packet_unref(pkt);
    if(size<=0|| size>64*1024*1024 || av_new_packet(pkt,size)<0) return NULL;
    pkt->pts=index;
    return pkt->data;
}
EXPORT(push) int push(int end){return avcodec_send_packet(ctx,end ? NULL : pkt);}
EXPORT(output) uint8_t *output(void){return pixels;}
EXPORT(pull) int pull(void) {
    int v=avcodec_receive_frame(ctx,frame);
    if(v==AVERROR(EAGAIN)||v==AVERROR_EOF) return -2;
    if(v<0) return -3;
    if(frame->width!=width||frame->height!=height) return -4;
    const int bits=frame->format==AV_PIX_FMT_YUV420P10LE?10:
                  (frame->format==AV_PIX_FMT_YUV420P || frame->format==AV_PIX_FMT_YUVJ420P)?8:0;
    if(!bits) return -5;
    uint8_t *dst=pixels;
    for(int p=0;p<3;++p) {
        const int w=p?width/2:width,h=p?height/2:height;
        for(int y=0;y<h;++y) {
            const uint8_t *src=frame->data[p]+y*frame->linesize[p];
            if(bits==8) memcpy(dst,src,w);
            else for(int x=0;x<w;++x) dst[x]=((const uint16_t*)src)[x]>>2;
            dst+=w;
        }
    }
    int id=(int)frame->pts;
    av_frame_unref(frame);
    return id;
}
