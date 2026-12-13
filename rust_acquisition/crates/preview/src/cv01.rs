//! The `CV01` binary envelope for H.264 preview packets on
//! `/api/v1/video_ws?codec=h264|auto` (issue #155, DV29).
//!
//! Every binary WebSocket message of an H.264 preview stream is one 20-byte
//! header followed by one H.264 access unit in Annex-B form (start codes
//! `00 00 00 01` / `00 00 01`). A keyframe access unit carries its SPS and
//! PPS in front of the IDR slice, so a client can start decoding at any
//! keyframe without out-of-band configuration.
//!
//! Clients tell the two preview formats apart by the first bytes of a
//! message: `FF D8` is a legacy JPEG, `43 56 30 31` (`"CV01"`) this envelope.
//!
//! # Header layout (all integers big-endian)
//!
//! | Offset | Size | Field | Value |
//! |---|---|---|---|
//! | 0 | 4 | `magic` | `"CV01"` |
//! | 4 | 1 | `codec` | [`CODEC_H264`] = 1 |
//! | 5 | 1 | `flags` | bit 0 [`FLAG_KEYFRAME`] (IDR), bit 1 [`FLAG_CONFIG`] (SPS/PPS present), bits 2-3 clockwise rotation / 90 (always 0 here) |
//! | 6 | 1 | `stream_index` | 0 (one composed preview stream) |
//! | 7 | 1 | `stream_count` | 1 |
//! | 8 | 2 | `width` | coded width in pixels |
//! | 10 | 2 | `height` | coded height in pixels |
//! | 12 | 8 | `pts_us` | signed; presentation time in microseconds since the stream started |
//!
//! The layout is the one the clients parse: `PreviewPacketCodec.kt` in
//! capture-app (`HEADER_BYTES = 20`) and its Dart, Swift and JavaScript
//! counterparts. Issue #155 and capture-system#140 call the header "16-byte",
//! which is too short for the fields they list; a 16-byte header would make
//! every client drop the first start code of the payload.

/// The four magic bytes, `"CV01"`.
pub const MAGIC: [u8; 4] = *b"CV01";
/// Bytes in the header.
pub const HEADER_LEN: usize = 20;
/// `codec` value for H.264.
pub const CODEC_H264: u8 = 1;
/// `flags` bit: the access unit contains an IDR slice.
pub const FLAG_KEYFRAME: u8 = 0x01;
/// `flags` bit: the access unit contains an SPS and a PPS.
pub const FLAG_CONFIG: u8 = 0x02;

/// One `CV01` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    /// Codec of the payload ([`CODEC_H264`]).
    pub codec: u8,
    /// [`FLAG_KEYFRAME`] and/or [`FLAG_CONFIG`].
    pub flags: u8,
    /// The stream this packet belongs to (always 0 here).
    pub stream_index: u8,
    /// Streams multiplexed on the connection (always 1 here).
    pub stream_count: u8,
    /// Coded width in pixels.
    pub width: u16,
    /// Coded height in pixels.
    pub height: u16,
    /// Presentation time in microseconds.
    pub pts_us: i64,
}

impl Header {
    /// `true` if [`FLAG_KEYFRAME`] is set.
    pub fn is_keyframe(&self) -> bool {
        self.flags & FLAG_KEYFRAME != 0
    }

    /// The header bytes.
    pub fn to_bytes(&self) -> [u8; HEADER_LEN] {
        let mut out = [0_u8; HEADER_LEN];
        out[0..4].copy_from_slice(&MAGIC);
        out[4] = self.codec;
        out[5] = self.flags;
        out[6] = self.stream_index;
        out[7] = self.stream_count;
        out[8..10].copy_from_slice(&self.width.to_be_bytes());
        out[10..12].copy_from_slice(&self.height.to_be_bytes());
        out[12..20].copy_from_slice(&self.pts_us.to_be_bytes());
        out
    }

    /// Parse a message: the header and the payload after it. `None` if the
    /// message is shorter than the header or does not start with [`MAGIC`].
    pub fn parse(message: &[u8]) -> Option<(Self, &[u8])> {
        let (head, payload) = message.split_first_chunk::<HEADER_LEN>()?;
        if head[0..4] != MAGIC {
            return None;
        }
        let u16_at = |i: usize| u16::from_be_bytes([head[i], head[i + 1]]);
        let mut pts = [0_u8; 8];
        pts.copy_from_slice(&head[12..20]);
        let header = Self {
            codec: head[4],
            flags: head[5],
            stream_index: head[6],
            stream_count: head[7],
            width: u16_at(8),
            height: u16_at(10),
            pts_us: i64::from_be_bytes(pts),
        };
        Some((header, payload))
    }
}

/// One H.264 preview message: the header for `access_unit` (flags derived
/// from its NAL units, `keyframe` also set when the encoder flagged the
/// packet as a keyframe) followed by the access unit itself.
pub fn h264_message(access_unit: &[u8], keyframe: bool, width: u16, height: u16, pts_us: i64) -> Vec<u8> {
    let mut flags = annexb_flags(access_unit);
    if keyframe {
        flags |= FLAG_KEYFRAME;
    }
    let header = Header {
        codec: CODEC_H264,
        flags,
        stream_index: 0,
        stream_count: 1,
        width,
        height,
        pts_us,
    };
    let mut out = Vec::with_capacity(HEADER_LEN + access_unit.len());
    out.extend_from_slice(&header.to_bytes());
    out.extend_from_slice(access_unit);
    out
}

/// The `nal_unit_type` of every NAL unit of an Annex-B byte stream, in order.
pub fn annexb_nal_types(stream: &[u8]) -> Vec<u8> {
    let mut types = Vec::new();
    let mut i = 0;
    while i + 3 <= stream.len() {
        if stream[i] == 0 && stream[i + 1] == 0 && stream[i + 2] == 1 {
            if let Some(&byte) = stream.get(i + 3) {
                types.push(byte & 0x1f);
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    types
}

/// [`FLAG_KEYFRAME`] if the stream has an IDR slice (type 5), plus
/// [`FLAG_CONFIG`] if it has both an SPS (7) and a PPS (8).
pub fn annexb_flags(stream: &[u8]) -> u8 {
    let types = annexb_nal_types(stream);
    let mut flags = 0;
    if types.contains(&5) {
        flags |= FLAG_KEYFRAME;
    }
    if types.contains(&7) && types.contains(&8) {
        flags |= FLAG_CONFIG;
    }
    flags
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPS: &[u8] = &[0, 0, 0, 1, 0x67, 0x42, 0xc0, 0x1f];
    const PPS: &[u8] = &[0, 0, 0, 1, 0x68, 0xce, 0x3c, 0x80];
    const IDR: &[u8] = &[0, 0, 1, 0x65, 0x88, 0x84];
    const P: &[u8] = &[0, 0, 0, 1, 0x41, 0x9a, 0x02];

    #[test]
    fn header_round_trips_and_has_the_documented_layout() {
        let header = Header {
            codec: CODEC_H264,
            flags: FLAG_KEYFRAME | FLAG_CONFIG,
            stream_index: 0,
            stream_count: 1,
            width: 1920,
            height: 1080,
            pts_us: 0x0102_0304_0506_0708,
        };
        let bytes = header.to_bytes();
        assert_eq!(
            bytes,
            [b'C', b'V', b'0', b'1', 1, 3, 0, 1, 0x07, 0x80, 0x04, 0x38, 1, 2, 3, 4, 5, 6, 7, 8]
        );
        let mut message = bytes.to_vec();
        message.extend_from_slice(b"payload");
        let (parsed, payload) = Header::parse(&message).unwrap();
        assert_eq!(parsed, header);
        assert_eq!(payload, b"payload");
        assert!(parsed.is_keyframe());
    }

    #[test]
    fn jpeg_and_short_messages_are_not_cv01() {
        let mut jpeg = [0_u8; 32];
        jpeg[..4].copy_from_slice(&[0xff, 0xd8, 0xff, 0xe0]);
        assert!(Header::parse(&jpeg).is_none());
        assert!(Header::parse(b"CV01").is_none());
        assert!(Header::parse(b"CV01\x01\x03\x00\x01\x00\x10\x00\x10\x00\x00\x00\x00").is_none(), "16 bytes");
    }

    #[test]
    fn nal_types_and_flags() {
        let key = [SPS, PPS, IDR].concat();
        assert_eq!(annexb_nal_types(&key), [7, 8, 5]);
        assert_eq!(annexb_flags(&key), FLAG_KEYFRAME | FLAG_CONFIG);
        assert_eq!(annexb_nal_types(P), [1]);
        assert_eq!(annexb_flags(P), 0);
        assert_eq!(annexb_flags(&[SPS, IDR].concat()), FLAG_KEYFRAME);
    }

    #[test]
    fn message_marks_encoder_keyframes() {
        let message = h264_message(P, true, 640, 480, 7);
        let (header, payload) = Header::parse(&message).unwrap();
        assert_eq!(header.flags, FLAG_KEYFRAME);
        assert_eq!((header.width, header.height, header.pts_us), (640, 480, 7));
        assert_eq!(payload, P);
        let message = h264_message(&[SPS, PPS, IDR].concat(), false, 2, 2, 0);
        assert_eq!(Header::parse(&message).unwrap().0.flags, FLAG_KEYFRAME | FLAG_CONFIG);
    }
}
