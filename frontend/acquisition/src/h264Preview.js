/* global VideoDecoder, EncodedVideoChunk */
// H.264 preview over /video_ws?codec=auto: CV01 packets decoded with WebCodecs.
// The packet layout is documented in multi_camera/acquisition/preview_h264.py.

const HEADER_BYTES = 20;
const CODEC_H264 = 1;
const FLAG_KEYFRAME = 0x01;
const NAL_SPS = 7;
// Frames the decoder may lag behind before the stream skips to the next keyframe.
const MAX_DECODE_QUEUE = 10;

// Browsers offer WebCodecs only in secure contexts: https, or http on localhost.
export function webCodecsAvailable() {
    return typeof VideoDecoder !== "undefined" && typeof EncodedVideoChunk !== "undefined";
}

// The CV01 packet in an ArrayBuffer, or null for anything else (a JPEG).
export function parseCv01Packet(buffer) {
    if (buffer.byteLength < HEADER_BYTES) return null;
    const view = new DataView(buffer);
    if (view.getUint32(0) !== 0x43563031) return null; // "CV01"
    return {
        codec: view.getUint8(4),
        isKeyFrame: (view.getUint8(5) & FLAG_KEYFRAME) !== 0,
        width: view.getUint16(8),
        height: view.getUint16(10),
        ptsUs: view.getInt32(12) * 4294967296 + view.getUint32(16),
        payload: new Uint8Array(buffer, HEADER_BYTES),
    };
}

// The WebCodecs codec string ("avc1.42C01F") of the SPS in an Annex-B access unit, or null.
export function avcCodecString(annexB) {
    for (let i = 0; i + 6 < annexB.length; i++) {
        if (annexB[i] === 0 && annexB[i + 1] === 0 && annexB[i + 2] === 1
            && (annexB[i + 3] & 0x1f) === NAL_SPS) {
            const hex = Array.from(annexB.subarray(i + 4, i + 7))
                .map((b) => b.toString(16).padStart(2, "0"));
            return "avc1." + hex.join("").toUpperCase();
        }
    }
    return null;
}

// Decodes CV01 packets and passes each VideoFrame to onFrame, which must close it. onError is
// called once, when this browser cannot decode the stream.
export class H264PreviewDecoder {
    constructor(onFrame, onError) {
        this.onError = onError;
        this.codec = null;
        this.waitingForKeyFrame = true;
        this.decoder = new VideoDecoder({ output: onFrame, error: (e) => this.fail(e) });
    }

    fail(error) {
        if (this.onError === null) return;
        const onError = this.onError;
        this.close();
        onError(error);
    }

    decode(packet) {
        if (this.onError === null) return;
        if (packet.codec !== CODEC_H264) {
            this.fail(new Error("Unsupported preview codec " + packet.codec));
            return;
        }
        if (!packet.isKeyFrame
            && (this.waitingForKeyFrame || this.decoder.decodeQueueSize > MAX_DECODE_QUEUE)) {
            this.waitingForKeyFrame = true;
            return;
        }
        try {
            if (packet.isKeyFrame) {
                const codec = avcCodecString(packet.payload);
                if (codec !== null && codec !== this.codec) {
                    this.decoder.configure({ codec, optimizeForLatency: true });
                    this.codec = codec;
                }
            }
            this.decoder.decode(new EncodedVideoChunk({
                type: packet.isKeyFrame ? "key" : "delta",
                timestamp: packet.ptsUs,
                data: packet.payload,
            }));
            this.waitingForKeyFrame = false;
        } catch (e) {
            this.fail(e);
        }
    }

    close() {
        this.onError = null;
        if (this.decoder.state !== "closed") this.decoder.close();
    }
}
