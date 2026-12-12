//! An owning wrapper for one Matroska file written by libavformat.
//!
//! The muxer writes through a custom `AVIOContext` onto a boxed
//! [`MkvOutput`] (any `Write + Seek + Send`). That gives three things the
//! plain file protocol cannot:
//!
//! * the original [`std::io::Error`] of a failed write reaches the caller
//!   (libav only keeps an `AVERROR` code);
//! * tests inject I/O faults at open, first write, mid-segment and finalize
//!   (DV19) without touching the file system's permissions;
//! * tags whose value is only known at finalize can be written, see below.
//!
//! # Timing
//!
//! Packets are stamped by the muxer, not by the encoder: packet `i` of a file
//! gets PTS = DTS = `i` and duration 1 in the encoder time base (`den/num`
//! seconds), so every file starts at 0 and is CFR by construction. libavformat
//! rescales to Matroska's 1 ms `TimestampScale`; the exact rate is carried by
//! `DefaultDuration` (written from the stream's frame rate), and by the
//! `MCT_FPS_RATIONAL` tag the caller passes in. `Cues` and `Duration` are
//! written by the trailer.
//!
//! # Late tags
//!
//! libavformat writes the `Tags` element with the header, but
//! `MCT_TRUNCATED`, `MCT_SINK_DROPPED` and `MCT_LANE_FAILED` are only known
//! when a file is finalized. The header therefore carries
//! [`LATE_TAG_SLOTS`] placeholder tags of fixed size. [`MkvMuxer::finish`]
//! overwrites a placeholder in place with a real tag (name and value padded
//! with NUL bytes, which EBML strings allow) and turns every unused
//! placeholder into an EBML `Void` element of the same size, so a normally
//! finished file shows no trace of them. A file that was never finished
//! (process killed) keeps its `MCT_RESERVED_SLOT_n` tags.

use std::ffi::c_void;
use std::fmt;
use std::io::{self, Seek, SeekFrom, Write};
use std::ptr;

use super::enc::Encoder;
use super::{check, init, sys, AvError, Dict};

/// Where a Matroska file is written. Implemented for every
/// `Write + Seek + Send` type.
pub trait MkvOutput: Write + Seek + Send {}

impl<T: Write + Seek + Send> MkvOutput for T {}

/// Number of tags that can be added at finalize.
pub const LATE_TAG_SLOTS: usize = 3;
/// Longest name of a late tag, in bytes.
pub const LATE_TAG_NAME_LEN: usize = 20;
/// Longest value of a late tag, in bytes.
pub const LATE_TAG_VALUE_LEN: usize = 24;

/// Bytes of the file start kept in memory to locate the late-tag slots.
const HEAD_CAPTURE_LIMIT: usize = 1 << 16;
/// Size of the `AVIOContext` buffer.
const IO_BUFFER_SIZE: usize = 1 << 16;

/// EBML element IDs used to locate and rewrite the slots.
const ID_SIMPLE_TAG: [u8; 2] = [0x67, 0xC8];
const ID_TAG_NAME: [u8; 2] = [0x45, 0xA3];
const ID_TAG_STRING: [u8; 2] = [0x44, 0x87];
const ID_VOID: u8 = 0xEC;
const ID_TAGS: [u8; 4] = [0x12, 0x54, 0xC3, 0x67];
/// A CRC-32 element header: its ID and the size of its four-byte payload.
const ID_CRC32_WITH_SIZE: [u8; 2] = [0xBF, 0x84];

/// An error from the muxer.
#[derive(Debug)]
pub enum MuxError {
    /// The output failed; this is the error it returned.
    Io(io::Error),
    /// libavformat failed for another reason.
    Av(AvError),
    /// A late tag does not fit a slot.
    LateTag(String),
}

impl fmt::Display for MuxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Av(e) => write!(f, "{e}"),
            Self::LateTag(e) => write!(f, "late MKV tag: {e}"),
        }
    }
}

impl std::error::Error for MuxError {}

/// The state the `AVIOContext` callbacks work on.
struct IoState {
    out: Box<dyn MkvOutput>,
    /// Current write position, maintained across seeks.
    pos: u64,
    /// The first error the output returned. Once set, every write fails.
    error: Option<io::Error>,
    /// A copy of the first [`HEAD_CAPTURE_LIMIT`] bytes of the file, kept
    /// current through rewrites: the header region, where the tags are.
    head: Vec<u8>,
}

impl IoState {
    /// Mirror a write at the current position into the head copy.
    fn capture(&mut self, data: &[u8]) {
        let Ok(start) = usize::try_from(self.pos) else { return };
        if start < HEAD_CAPTURE_LIMIT {
            let end = (start + data.len()).min(HEAD_CAPTURE_LIMIT);
            if self.head.len() < end {
                self.head.resize(end, 0);
            }
            self.head[start..end].copy_from_slice(&data[..end - start]);
        }
    }

    fn fail(&mut self, error: io::Error) -> libc::c_int {
        let code = sys::AVERROR(error.raw_os_error().unwrap_or(libc::EIO));
        if self.error.is_none() {
            self.error = Some(error);
        }
        code
    }
}

/// The buffer pointer of the avio write callback: `*mut u8` up to FFmpeg 6,
/// `*const u8` since FFmpeg 7.
trait WriteBuf {
    fn into_const(self) -> *const u8;
}

impl WriteBuf for *mut u8 {
    fn into_const(self) -> *const u8 {
        self
    }
}

impl WriteBuf for *const u8 {
    fn into_const(self) -> *const u8 {
        self
    }
}

unsafe extern "C" fn write_cb<B: WriteBuf>(opaque: *mut c_void, buf: B, size: libc::c_int) -> libc::c_int {
    // SAFETY: `opaque` is the `IoState` the muxer owns, and libavformat only
    // calls back from inside a muxer method, which holds `&mut MkvMuxer`.
    let state = unsafe { &mut *opaque.cast::<IoState>() };
    if state.error.is_some() {
        return sys::AVERROR(libc::EIO);
    }
    let len = usize::try_from(size).unwrap_or(0);
    // SAFETY: libavformat passes `size` readable bytes at `buf`.
    let data = unsafe { std::slice::from_raw_parts(buf.into_const(), len) };
    match state.out.write_all(data) {
        Ok(()) => {
            state.capture(data);
            state.pos += len as u64;
            size
        }
        Err(error) => state.fail(error),
    }
}

unsafe extern "C" fn seek_cb(opaque: *mut c_void, offset: i64, whence: libc::c_int) -> i64 {
    // SAFETY: as in `write_cb`.
    let state = unsafe { &mut *opaque.cast::<IoState>() };
    if whence & sys::AVSEEK_SIZE != 0 {
        return i64::from(sys::AVERROR(libc::ENOSYS));
    }
    let target = match whence {
        libc::SEEK_SET => match u64::try_from(offset) {
            Ok(o) => SeekFrom::Start(o),
            Err(_) => return i64::from(sys::AVERROR(libc::EINVAL)),
        },
        libc::SEEK_CUR => SeekFrom::Current(offset),
        libc::SEEK_END => SeekFrom::End(offset),
        _ => return i64::from(sys::AVERROR(libc::EINVAL)),
    };
    if state.error.is_some() {
        return i64::from(sys::AVERROR(libc::EIO));
    }
    match state.out.seek(target) {
        Ok(pos) => {
            state.pos = pos;
            i64::try_from(pos).unwrap_or(i64::MAX)
        }
        Err(error) => i64::from(state.fail(error)),
    }
}

/// Where one late-tag slot sits in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slot {
    /// Offset of the `SimpleTag` element (its ID).
    element: usize,
    /// Length of the `SimpleTag` size field.
    size_len: usize,
    /// Payload size of the `SimpleTag`.
    size: usize,
    /// Offset of the tag name's bytes.
    name: usize,
    /// Offset of the tag value's bytes.
    value: usize,
}

fn slot_name(index: usize) -> String {
    let name = format!("MCT_RESERVED_SLOT_{index:02}");
    debug_assert_eq!(name.len(), LATE_TAG_NAME_LEN);
    name
}

/// Read an EBML variable-length size at the start of `bytes`:
/// `(value, encoded length)`.
fn read_vint(bytes: &[u8]) -> Option<(usize, usize)> {
    let first = *bytes.first()?;
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || bytes.len() < len {
        return None;
    }
    let mut value = u64::from(first) & (0xFF_u64 >> len);
    for byte in &bytes[1..len] {
        value = (value << 8) | u64::from(*byte);
    }
    Some((usize::try_from(value).ok()?, len))
}

/// Encode `value` as an EBML size of exactly `len` bytes, if it fits.
fn write_vint(value: usize, len: usize) -> Option<Vec<u8>> {
    if !(1..=8).contains(&len) {
        return None;
    }
    let bits = 7 * len as u32;
    let value = value as u64;
    // The all-ones pattern is reserved for "unknown size".
    if bits < 64 && value >= (1u64 << bits) - 1 {
        return None;
    }
    let marked = value | (1u64 << bits);
    Some(marked.to_be_bytes()[8 - len..].to_vec())
}

/// Find slot `index` in the captured file head.
fn locate_slot(head: &[u8], index: usize) -> Option<Slot> {
    let name_bytes = slot_name(index).into_bytes();
    let name = head.windows(name_bytes.len()).position(|w| w == name_bytes)?;
    // The name is the payload of a TagName element with a one-byte size.
    let name_element = name.checked_sub(3)?;
    if head[name_element..name_element + 2] != ID_TAG_NAME
        || usize::from(head[name_element + 2]) != (0x80 | name_bytes.len())
    {
        return None;
    }
    // The TagName is the first child of its SimpleTag, whose size field has
    // 1 to 8 bytes.
    let (element, size_len, size) = (1..=8usize).find_map(|size_len| {
        let element = name_element.checked_sub(2 + size_len)?;
        if head[element..element + 2] != ID_SIMPLE_TAG {
            return None;
        }
        let (size, len) = read_vint(&head[element + 2..])?;
        (len == size_len).then_some((element, size_len, size))
    })?;
    let end = name_element.checked_add(size)?;
    if end > head.len() {
        return None;
    }
    // Walk the children (all have two-byte IDs) to the TagString.
    let mut at = name_element;
    while at + 3 <= end {
        let id = [head[at], head[at + 1]];
        let (child_size, len) = read_vint(&head[at + 2..end])?;
        let body = at + 2 + len;
        if id == ID_TAG_STRING {
            return (child_size == LATE_TAG_VALUE_LEN && body + child_size <= end)
                .then_some(Slot { element, size_len, size, name, value: body });
        }
        at = body.checked_add(child_size)?;
    }
    None
}

/// The CRC-32 EBML uses (IEEE 802.3, reflected, as zlib).
fn crc32(data: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for byte in data {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

/// The rewrite of the `Tags` element's CRC-32 that keeps it valid after
/// `patches` are applied: `(offset, 4 bytes)`.
///
/// libavformat writes a CRC-32 element as the first child of every level-1
/// element; it covers the rest of the element's content and is stored little
/// endian. The `Tags` element is found in the head copy as the occurrence of
/// its ID whose stored CRC matches its content, which also proves that the
/// copy is current. `None` if there is no such element (for example with the
/// muxer's `write_crc32` option off, or a header larger than the copy).
fn tags_crc_patch(head: &[u8], patches: &[(usize, Vec<u8>)]) -> Option<(usize, Vec<u8>)> {
    let (crc_at, content, end) = head.windows(ID_TAGS.len()).enumerate().find_map(|(at, id)| {
        if id != ID_TAGS {
            return None;
        }
        let (size, size_len) = read_vint(&head[at + ID_TAGS.len()..])?;
        let body = at + ID_TAGS.len() + size_len;
        let end = body.checked_add(size)?;
        if end > head.len() || size < 6 || head[body..body + 2] != ID_CRC32_WITH_SIZE {
            return None;
        }
        let stored = u32::from_le_bytes(head[body + 2..body + 6].try_into().ok()?);
        (crc32(&head[body + 6..end]) == stored).then_some((body + 2, body + 6, end))
    })?;
    let mut patched = head[content..end].to_vec();
    for (offset, bytes) in patches {
        let patch_end = offset + bytes.len();
        if *offset < content || patch_end > end {
            return None;
        }
        patched[offset - content..patch_end - content].copy_from_slice(bytes);
    }
    Some((crc_at, crc32(&patched).to_le_bytes().to_vec()))
}

/// `true` if the file starts with a header whose `Tags` element has a valid
/// CRC-32 (test support).
#[cfg(test)]
pub(crate) fn tags_crc_is_valid(file: &[u8]) -> bool {
    tags_crc_patch(&file[..file.len().min(HEAD_CAPTURE_LIMIT)], &[]).is_some()
}

/// One Matroska file being written.
pub struct MkvMuxer {
    fmt: *mut sys::AVFormatContext,
    avio: *mut sys::AVIOContext,
    io: *mut IoState,
    encoder_time_base: sys::AVRational,
    stream_time_base: sys::AVRational,
    slots: Vec<Slot>,
    packets: u64,
    header_written: bool,
    finished: bool,
}

// SAFETY: the muxer owns its libavformat context, I/O context and I/O state
// exclusively, and the output is `Send`.
unsafe impl Send for MkvMuxer {}

impl MkvMuxer {
    /// Start a file on `output`: one video track with the parameters of
    /// `encoder` (which must be open), CFR at `fps`, the given global tags,
    /// and the late-tag slots. The header is written and flushed before this
    /// returns.
    pub fn create(
        output: Box<dyn MkvOutput>,
        encoder: &Encoder,
        fps: (u32, u32),
        tags: &[(String, String)],
    ) -> Result<Self, MuxError> {
        init();
        let av = MuxError::Av;
        let rate = sys::AVRational {
            num: libc::c_int::try_from(fps.0).unwrap_or(0),
            den: libc::c_int::try_from(fps.1).unwrap_or(0),
        };
        if rate.num <= 0 || rate.den <= 0 {
            return Err(av(AvError::new(
                sys::AVERROR(libc::EINVAL),
                format!("frame rate {}/{}", fps.0, fps.1),
            )));
        }
        let io = Box::into_raw(Box::new(IoState {
            out: output,
            pos: 0,
            error: None,
            head: Vec::new(),
        }));
        // From here on `this` owns everything; early returns free it in Drop.
        let mut this = Self {
            fmt: ptr::null_mut(),
            avio: ptr::null_mut(),
            io,
            encoder_time_base: sys::AVRational { num: rate.den, den: rate.num },
            stream_time_base: sys::AVRational { num: 1, den: 1000 },
            slots: Vec::new(),
            packets: 0,
            header_written: false,
            finished: false,
        };
        // SAFETY: plain libavformat calls on pointers checked for null. The
        // I/O state outlives the AVIOContext (both are freed in Drop, the
        // context first).
        unsafe {
            check(
                sys::avformat_alloc_output_context2(
                    &mut this.fmt,
                    ptr::null_mut(),
                    c"matroska".as_ptr(),
                    ptr::null(),
                ),
                "avformat_alloc_output_context2(matroska)",
            )
            .map_err(av)?;
            let buffer = sys::av_malloc(IO_BUFFER_SIZE).cast::<u8>();
            if buffer.is_null() {
                return Err(av(AvError::new(sys::AVERROR(libc::ENOMEM), "av_malloc")));
            }
            this.avio = sys::avio_alloc_context(
                buffer,
                IO_BUFFER_SIZE as libc::c_int,
                1,
                io.cast::<c_void>(),
                None,
                Some(write_cb),
                Some(seek_cb),
            );
            if this.avio.is_null() {
                sys::av_free(buffer.cast::<c_void>());
                return Err(av(AvError::new(sys::AVERROR(libc::ENOMEM), "avio_alloc_context")));
            }
            (*this.fmt).pb = this.avio;
            (*this.fmt).flags |= sys::AVFMT_FLAG_CUSTOM_IO;

            let stream = sys::avformat_new_stream(this.fmt, ptr::null());
            if stream.is_null() {
                return Err(av(AvError::new(sys::AVERROR(libc::ENOMEM), "avformat_new_stream")));
            }
            check(
                sys::avcodec_parameters_from_context((*stream).codecpar, encoder.context()),
                "avcodec_parameters_from_context",
            )
            .map_err(av)?;
            (*(*stream).codecpar).codec_tag = 0;
            (*stream).time_base = this.encoder_time_base;
            (*stream).avg_frame_rate = rate;
            (*stream).r_frame_rate = rate;

            let mut metadata = Dict::new();
            for (key, value) in tags {
                metadata.set(key, value).map_err(av)?;
            }
            let placeholder = ".".repeat(LATE_TAG_VALUE_LEN);
            for index in 0..LATE_TAG_SLOTS {
                metadata.set(&slot_name(index), &placeholder).map_err(av)?;
            }
            // The context takes the dictionary over.
            (*this.fmt).metadata = std::mem::replace(&mut metadata.0, ptr::null_mut());

            let header = sys::avformat_write_header(this.fmt, ptr::null_mut());
            sys::avio_flush(this.avio);
            this.take_io_error()?;
            check(header, "avformat_write_header(matroska)").map_err(av)?;
            this.header_written = true;
            this.stream_time_base = (*stream).time_base;

            let head = &(*io).head;
            let slots: Option<Vec<Slot>> =
                (0..LATE_TAG_SLOTS).map(|index| locate_slot(head, index)).collect();
            match slots {
                Some(slots) => this.slots = slots,
                None => tracing::warn!(
                    "the Matroska header layout is not the expected one; tags added at \
                     finalize (MCT_TRUNCATED, ...) will be skipped"
                ),
            }
        }
        Ok(this)
    }

    /// `true` if tags can be added at finalize (the slots were located).
    pub fn late_tags_supported(&self) -> bool {
        self.slots.len() == LATE_TAG_SLOTS
    }

    /// Packets written so far.
    pub fn packets(&self) -> u64 {
        self.packets
    }

    fn take_io_error(&mut self) -> Result<(), MuxError> {
        // SAFETY: no libavformat call is running, so nothing else uses the state.
        match unsafe { (*self.io).error.take() } {
            Some(error) => {
                // Keep the state failed so that later writes do not reach the output.
                let kind = error.kind();
                // SAFETY: as above.
                unsafe { (*self.io).error = Some(io::Error::new(kind, "earlier I/O error")) };
                Err(MuxError::Io(error))
            }
            None => Ok(()),
        }
    }

    /// Write the encoder's current packet as the next frame of this file.
    /// The packet's timestamps are replaced (see the module documentation).
    pub fn write_packet(&mut self, encoder: &mut Encoder) -> Result<(), MuxError> {
        let packet = encoder.packet();
        let index = i64::try_from(self.packets).unwrap_or(i64::MAX);
        // SAFETY: the packet belongs to the encoder and holds the data of its
        // last successful receive; av_write_frame does not keep it.
        let ret = unsafe {
            (*packet).stream_index = 0;
            (*packet).pts = index;
            (*packet).dts = index;
            (*packet).duration = 1;
            (*packet).pos = -1;
            sys::av_packet_rescale_ts(packet, self.encoder_time_base, self.stream_time_base);
            sys::av_write_frame(self.fmt, packet)
        };
        self.take_io_error()?;
        check(ret, "av_write_frame(matroska)").map_err(MuxError::Av)?;
        self.packets += 1;
        Ok(())
    }

    /// Finalize the file: write the trailer (`Cues`, `Duration`), then the
    /// late tags. Each late tag is `(name, value)` with at most
    /// [`LATE_TAG_NAME_LEN`] / [`LATE_TAG_VALUE_LEN`] bytes; at most
    /// [`LATE_TAG_SLOTS`] of them.
    ///
    /// The muxer is finished afterwards even if this returns an error, and
    /// dropping it closes the output.
    pub fn finish(&mut self, late_tags: &[(&str, &str)]) -> Result<(), MuxError> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        // SAFETY: the header was written, so the trailer may be.
        let trailer = unsafe {
            let ret = sys::av_write_trailer(self.fmt);
            sys::avio_flush(self.avio);
            ret
        };
        self.take_io_error()?;
        check(trailer, "av_write_trailer(matroska)").map_err(MuxError::Av)?;
        self.write_late_tags(late_tags)
    }

    /// Give the file up without writing a trailer: the muxer is finished, and
    /// dropping it only closes the output.
    pub fn abandon(&mut self) {
        self.finished = true;
    }

    fn write_late_tags(&mut self, late_tags: &[(&str, &str)]) -> Result<(), MuxError> {
        if !self.late_tags_supported() {
            return if late_tags.is_empty() {
                Ok(())
            } else {
                Err(MuxError::LateTag("the slots were not found in the header".to_owned()))
            };
        }
        if late_tags.len() > LATE_TAG_SLOTS {
            return Err(MuxError::LateTag(format!(
                "{} tags for {LATE_TAG_SLOTS} slots",
                late_tags.len()
            )));
        }
        let mut patches: Vec<(usize, Vec<u8>)> = Vec::new();
        for (index, slot) in self.slots.iter().enumerate() {
            if let Some((name, value)) = late_tags.get(index) {
                let valid_name = !name.is_empty()
                    && name.len() <= LATE_TAG_NAME_LEN
                    && name.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
                let valid_value = value.len() <= LATE_TAG_VALUE_LEN && !value.contains('\0');
                if !valid_name || !valid_value {
                    return Err(MuxError::LateTag(format!("{name}={value:?} does not fit a slot")));
                }
                let mut padded = name.as_bytes().to_vec();
                padded.resize(LATE_TAG_NAME_LEN, 0);
                patches.push((slot.name, padded));
                let mut padded = value.as_bytes().to_vec();
                padded.resize(LATE_TAG_VALUE_LEN, 0);
                patches.push((slot.value, padded));
            } else if let Some(size) = write_vint(slot.size + 1, slot.size_len) {
                // SimpleTag (2-byte ID, size, payload) becomes Void (1-byte
                // ID, size, payload one byte longer): the same total length.
                let mut header = vec![ID_VOID];
                header.extend_from_slice(&size);
                patches.push((slot.element, header));
            }
        }
        // SAFETY: no libavformat call is running; the trailer has been
        // flushed, so the output can be written directly.
        let state = unsafe { &mut *self.io };
        // The Tags element carries a CRC-32 of its content; keep it valid.
        match tags_crc_patch(&state.head, &patches) {
            Some(crc) => patches.push(crc),
            None => tracing::warn!("the CRC-32 of the Matroska Tags element was not updated"),
        }
        let result: io::Result<()> = patches.iter().try_for_each(|(offset, bytes)| {
            state.out.seek(SeekFrom::Start(*offset as u64))?;
            state.out.write_all(bytes)
        });
        result.and_then(|()| state.out.flush()).map_err(MuxError::Io)
    }
}

impl Drop for MkvMuxer {
    fn drop(&mut self) {
        // SAFETY: frees what `create` allocated, in dependency order. A file
        // that was started but not finished gets its trailer on a best-effort
        // basis, so an abandoned segment is still a readable file.
        unsafe {
            if !self.fmt.is_null() {
                if self.header_written && !self.finished && (*self.io).error.is_none() {
                    sys::av_write_trailer(self.fmt);
                    sys::avio_flush(self.avio);
                }
                (*self.fmt).pb = ptr::null_mut();
                sys::avformat_free_context(self.fmt);
            }
            if !self.avio.is_null() {
                // libavformat may have replaced the buffer; free the current one.
                sys::av_free((*self.avio).buffer.cast::<c_void>());
                sys::avio_context_free(&mut self.avio);
            }
            drop(Box::from_raw(self.io));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_is_the_zlib_one() {
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn tags_crc_follows_the_patches() {
        // SeekHead-like noise that mentions the Tags ID, then the element.
        let mut head = vec![0x53, 0xAB, 0x84, 0x12, 0x54, 0xC3, 0x67, 0x53, 0xAC, 0x81, 0x40];
        let content = b"abcdefgh".to_vec();
        let tags_at = head.len();
        head.extend_from_slice(&ID_TAGS);
        head.push(0x80 | (6 + content.len()) as u8);
        head.extend_from_slice(&ID_CRC32_WITH_SIZE);
        head.extend_from_slice(&crc32(&content).to_le_bytes());
        let content_at = head.len();
        head.extend_from_slice(&content);

        let patch = vec![(content_at + 2, b"XY".to_vec())];
        let (offset, bytes) = tags_crc_patch(&head, &patch).unwrap();
        assert_eq!(offset, tags_at + 4 + 1 + 2);
        assert_eq!(bytes, crc32(b"abXYefgh").to_le_bytes());
        // No patches: the CRC is rewritten unchanged.
        assert_eq!(tags_crc_patch(&head, &[]).unwrap().1, crc32(&content).to_le_bytes());
        // A patch outside the element, or a stale copy, gives nothing.
        assert_eq!(tags_crc_patch(&head, &[(0, vec![1])]), None);
        head[content_at] ^= 1;
        assert_eq!(tags_crc_patch(&head, &[]), None);
    }

    #[test]
    fn vint_round_trip() {
        assert_eq!(read_vint(&[0x81]), Some((1, 1)));
        assert_eq!(read_vint(&[0x40, 0x7F]), Some((127, 2)));
        assert_eq!(read_vint(&[0x01, 0, 0, 0, 0, 0, 0, 0x2A]), Some((42, 8)));
        assert_eq!(read_vint(&[0x00, 1]), None);
        assert_eq!(read_vint(&[0x40]), None);
        for len in 1..=8 {
            let encoded = write_vint(57, len).unwrap();
            assert_eq!(encoded.len(), len);
            assert_eq!(read_vint(&encoded), Some((57, len)));
        }
        assert_eq!(write_vint(126, 1), Some(vec![0xFE]));
        assert_eq!(write_vint(127, 1), None, "the all-ones size is reserved");
        assert_eq!(write_vint(1, 9), None);
    }

    /// A hand-built `SimpleTag` in libavformat's layout (8-byte size field,
    /// name, value).
    fn simple_tag(index: usize) -> Vec<u8> {
        let mut payload = vec![ID_TAG_NAME[0], ID_TAG_NAME[1], 0x80 | LATE_TAG_NAME_LEN as u8];
        payload.extend_from_slice(slot_name(index).as_bytes());
        payload.extend_from_slice(&[ID_TAG_STRING[0], ID_TAG_STRING[1], 0x80 | LATE_TAG_VALUE_LEN as u8]);
        payload.extend_from_slice(&[b'.'; LATE_TAG_VALUE_LEN]);
        let mut element = ID_SIMPLE_TAG.to_vec();
        element.extend_from_slice(&write_vint(payload.len(), 8).unwrap());
        element.extend_from_slice(&payload);
        element
    }

    #[test]
    fn slots_are_located_in_a_header() {
        let mut head = vec![0x1A, 0x45, 0xDF, 0xA3, 0x00, 0x11];
        let first = head.len();
        head.extend_from_slice(&simple_tag(0));
        head.extend_from_slice(&simple_tag(1));
        let slot = locate_slot(&head, 0).unwrap();
        assert_eq!((slot.element, slot.size_len), (first, 8));
        assert_eq!(slot.name, first + 2 + 8 + 3);
        assert_eq!(slot.value, slot.name + LATE_TAG_NAME_LEN + 3);
        assert_eq!(slot.size, 3 + LATE_TAG_NAME_LEN + 3 + LATE_TAG_VALUE_LEN);
        let second = locate_slot(&head, 1).unwrap();
        assert_eq!(second.element, first + 2 + 8 + slot.size);
        assert_eq!(locate_slot(&head, 2), None);
        // A truncated head does not match.
        assert_eq!(locate_slot(&head[..head.len() - 1], 1), None);
    }
}
