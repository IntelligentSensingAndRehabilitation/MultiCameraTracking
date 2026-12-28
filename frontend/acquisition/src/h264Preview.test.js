import { avcCodecString, H264PreviewDecoder, parseCv01Packet } from "./h264Preview";

const SPS_PPS_IDR = [0, 0, 0, 1, 0x67, 0x42, 0xc0, 0x1f, 0, 0, 0, 1, 0x68, 0xce, 0, 0, 1, 0x65, 0x88];
const P = [0, 0, 0, 1, 0x41, 0x9a];

function packet(payload, flags, codec = 1) {
    const header = [0x43, 0x56, 0x30, 0x31, codec, flags, 0, 1, 5, 160, 4, 56, 0, 0, 0, 1, 0, 0, 0, 2];
    return new Uint8Array([...header, ...payload]).buffer;
}

it("parses the 20-byte big-endian header", () => {
    const parsed = parseCv01Packet(packet(SPS_PPS_IDR, 3));
    expect(parsed).toMatchObject({ codec: 1, isKeyFrame: true, width: 1440, height: 1080 });
    expect(parsed.ptsUs).toBe(4294967298);
    expect(Array.from(parsed.payload)).toEqual(SPS_PPS_IDR);
});

it("does not take a JPEG for a packet", () => {
    expect(parseCv01Packet(new Uint8Array(64).fill(0xff).buffer)).toBeNull();
    expect(parseCv01Packet(new Uint8Array([0xff, 0xd8]).buffer)).toBeNull();
});

it("reads the codec string from the SPS", () => {
    expect(avcCodecString(new Uint8Array(SPS_PPS_IDR))).toBe("avc1.42C01F");
    expect(avcCodecString(new Uint8Array(P))).toBeNull();
});

describe("H264PreviewDecoder", () => {
    let fake;

    beforeEach(() => {
        fake = { state: "unconfigured", decodeQueueSize: 0, configured: [], chunks: [] };
        global.VideoDecoder = class {
            constructor(init) {
                fake.init = init;
                fake.configure = (config) => fake.configured.push(config.codec);
                fake.decode = (chunk) => fake.chunks.push(chunk.type);
                fake.close = () => { fake.state = "closed"; };
                return fake;
            }
        };
        global.EncodedVideoChunk = class {
            constructor(init) { Object.assign(this, init); }
        };
    });

    afterEach(() => {
        delete global.VideoDecoder;
        delete global.EncodedVideoChunk;
    });

    const key = () => parseCv01Packet(packet(SPS_PPS_IDR, 3));
    const delta = () => parseCv01Packet(packet(P, 0));

    it("starts at a keyframe and skips to one when it lags", () => {
        const decoder = new H264PreviewDecoder(() => {}, () => {});
        [delta(), key(), delta(), key()].forEach((p) => decoder.decode(p));
        expect(fake.chunks).toEqual(["key", "delta", "key"]);
        expect(fake.configured).toEqual(["avc1.42C01F"]);

        fake.decodeQueueSize = 100;
        decoder.decode(delta());
        fake.decodeQueueSize = 0;
        decoder.decode(delta());
        expect(fake.chunks).toHaveLength(3);
        decoder.decode(key());
        expect(fake.chunks).toHaveLength(4);
    });

    it("reports a failure once and then ignores packets", () => {
        const onError = jest.fn();
        const decoder = new H264PreviewDecoder(() => {}, onError);
        fake.init.error(new Error("no H.264 here"));
        decoder.decode(key());
        fake.init.error(new Error("again"));
        expect(onError).toHaveBeenCalledTimes(1);
        expect(fake.chunks).toEqual([]);
        expect(fake.state).toBe("closed");
    });
});
