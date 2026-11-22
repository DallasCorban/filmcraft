//! Media Foundation / Direct3D 11 (Windows) hardware H.264 / HEVC decoding.
//!
//! The decoder is a Direct3D-aware decoder MFT (Microsoft's H.264 decoder, the HEVC Video
//! Extensions' decoder, or a vendor's synchronous hardware MFT) driven at the level of single
//! access units: the container demuxer FilmCraft already has supplies the samples, so there is no
//! Source Reader and no second media pipeline. The MFT is given the process's Direct3D 11 video
//! device through an `IMFDXGIDeviceManager`, which makes it decode with DXVA on the GPU's video
//! engine and return NV12 (8-bit) / P010 (10-bit) surfaces as Direct3D 11 textures.
//!
//! ```text
//! avcC / hvcC sample ──► Annex B ──► decoder MFT ──DXVA──► NV12 / P010 texture
//!                                                              │ copy to a staging texture (GPU → CPU)
//!                                                              ▼
//!                                          planar Yuv8 / Yuv16 VideoFrame ──► HybridDecoder
//! ```
//!
//! "Hardware" is verified, not assumed: a decoder MFT that is not Direct3D-aware, or that hands
//! back system-memory samples (Microsoft's decoders do that when DXVA is unavailable), is
//! declined or fails the stream, so [`crate::HybridDecoder`] continues with FilmCraft's own
//! decoder and Windows' software decoding is never used in its place. Streams the GPU's DXVA
//! decoder does not list (profile, bit depth, chroma format, size) are declined up front.
//!
//! The readback (`gpu::Readback`, [`crate::biplanar`]) is the one GPU to CPU copy; a later
//! zero-copy path would hand the texture to the renderer instead and keep everything else.
//!
//! The modules that call into Windows (`gpu`, `mft`) are the FFI modules of this backend
//! (docs/adr/0001-platform-ffi.md); this one is safe code.

#[allow(unsafe_code)]
mod gpu;
#[allow(unsafe_code)]
mod mft;
mod stream;
#[allow(unsafe_code)]
pub mod surface;

use std::sync::Arc;
use std::time::{Duration, Instant};

use filmcraft_codecs::hw::{NalCodec, StreamInfo};
use filmcraft_codecs::{CodecError, DecodedFrame, Result, VideoDecoder};

use self::gpu::{Gpu, Readback, SurfaceFormat};
use self::mft::{MfApi, Mft, Poll};
use self::stream::Stream;
use crate::biplanar::{self, Geometry};

/// Pictures the decoder may hold back (a DPB is at most 16 frames; more means it lost track).
const MAX_IN_FLIGHT: usize = 64;
/// Upper bound on the outputs taken per call: a misbehaving MFT cannot make a decode call loop.
const MAX_OUTPUTS_PER_CALL: usize = 4096;

/// The stream description of a sample entry this backend could take (`avcC` / `hvcC` / `vpcC` /
/// `av1C`), or `None` for other codecs and unreadable configuration records.
pub fn stream_info(entry: &filmcraft_isobmff::SampleEntry) -> Option<StreamInfo> {
    use filmcraft_codecs::hw::{FrameStreamInfo, NalStreamInfo};
    match NalStreamInfo::from_entry(entry) {
        Some(r) => r.ok().map(StreamInfo::Nal),
        None => FrameStreamInfo::from_entry(entry)?.ok().map(StreamInfo::Frame),
    }
}

/// Whether Media Foundation and a Direct3D 11 video device exist on this system.
pub fn available() -> bool {
    mft::api().and_then(Gpu::shared).is_ok()
}

/// What each codec's decoders and the GPU's DXVA profiles offer on this machine (diagnostics:
/// `examples/mfcaps.rs`).
pub fn capabilities() -> String {
    use windows::Win32::Graphics::Direct3D11 as d3d;
    use windows::Win32::Media::MediaFoundation as mf;
    let (api, gpu) = match mft::api().and_then(|a| Gpu::shared(a).map(|g| (a, g))) {
        Ok(x) => x,
        Err(e) => return format!("no Media Foundation / Direct3D 11 video device: {e}"),
    };
    let mut out = format!("adapter: {}\n", gpu.name());
    for (name, subtype) in
        [("H.264", mf::MFVideoFormat_H264), ("HEVC", mf::MFVideoFormat_HEVC), ("VP9", mf::MFVideoFormat_VP90), ("AV1", mf::MFVideoFormat_AV1)]
    {
        let list = mft::describe(api, subtype);
        out += &format!("{name} decoder MFTs: {}\n", if list.is_empty() { "none".into() } else { list.join("; ") });
    }
    let profiles = gpu.profiles();
    for (name, guid) in [
        ("H.264 VLD", d3d::D3D11_DECODER_PROFILE_H264_VLD_NOFGT),
        ("HEVC Main", d3d::D3D11_DECODER_PROFILE_HEVC_VLD_MAIN),
        ("HEVC Main 10", d3d::D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10),
        ("VP9 profile 0", d3d::D3D11_DECODER_PROFILE_VP9_VLD_PROFILE0),
        ("VP9 profile 2 (10-bit)", d3d::D3D11_DECODER_PROFILE_VP9_VLD_10BIT_PROFILE2),
        ("AV1 profile 0", d3d::D3D11_DECODER_PROFILE_AV1_VLD_PROFILE0),
        ("AV1 profile 1", d3d::D3D11_DECODER_PROFILE_AV1_VLD_PROFILE1),
        ("AV1 profile 2", d3d::D3D11_DECODER_PROFILE_AV1_VLD_PROFILE2),
    ] {
        out += &format!("DXVA {name}: {}\n", profiles.contains(&guid));
    }
    out
}

/// Where a decoder's time went (wall clock), for diagnostics (`examples/mfprobe.rs --time`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    /// Pictures returned.
    pub frames: u64,
    /// Feeding the MFT and waiting for its pictures (the DXVA decode itself).
    pub decode: Duration,
    /// GPU to CPU: copy of the picture to the staging texture and its mapping.
    pub readback: Duration,
    /// CPU: staging memory to planar `Yuv8` / `Yuv16`.
    pub convert: Duration,
}

/// Whether decoded pictures of `format` are to stay on the card ([`surface`]): while the host plays
/// a preview, or exports. Everything else a host decodes for (frames cached while paused, a dragged
/// playhead) mostly wants the bytes, one picture at a time and not in order; there a decoder that
/// holds pictures back keeps the card busy between requests, where this one would be waited for.
/// (An export that still wanted the bytes took 9 % longer; one that draws them on the card, as the
/// Pro Editor's does since D-2026-12-28-exports-on-card, gains: D-2026-12-28-exports-stay-on-card.)
fn wants_card(format: SurfaceFormat) -> bool {
    surface::on() && format == SurfaceFormat::Nv12 && (filmcraft_codecs::host_playing() || filmcraft_codecs::host_exporting())
}

/// `FILMCRAFT_ROUTE_SWAP=keyframe`: a running decoder changes route only at its next keyframe,
/// with a new MFT (as first built, for comparisons). Otherwise each picture takes the route the
/// host wants as it comes out, and the MFT's hold-back changes only where a run restarts anyway.
fn swap_at_keyframe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FILMCRAFT_ROUTE_SWAP").is_ok_and(|v| v.trim() == "keyframe"))
}

/// `FILMCRAFT_AHEAD_TRACE=1`: also print when a decoder changes route or makes a new MFT, and
/// what new shared pictures cost (`route-trace` lines, on [`clock`]).
fn route_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FILMCRAFT_AHEAD_TRACE").is_ok_and(|v| v.trim() == "1"))
}

/// Seconds within the hour, the clock the host's own trace lines use.
fn clock() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64() % 3600.0)
}

/// The Media Foundation decoder for one `avcC` / `hvcC` stream.
pub struct MfDecoder {
    stream: Stream,
    /// The stream as the hybrid decoder's tests (random access, disposable) see it.
    info: StreamInfo,
    format: SurfaceFormat,
    geometry: Geometry,
    api: &'static MfApi,
    gpu: Arc<Gpu>,
    /// `None` only after a failed reset: made again on the next sample.
    mft: Option<Mft>,
    readback: Readback,
    /// The MFT was made for pictures kept on the card (see [`surface`]), so asked to hold none
    /// back: reading each one back the moment it is decoded would leave the card waiting
    /// between pictures (50 to 67 a second instead of 105 to 119 at 4K), keeping them does not.
    /// It is made again only where a run restarts ([`VideoDecoder::reset`]); which route each
    /// picture takes follows the host as it comes out ([`MfDecoder::collect`]).
    on_card: bool,
    /// Presentation times of submitted access units whose picture has not come out yet.
    in_flight: Vec<i64>,
    /// The next sample must carry the parameter sets (first of a run, after a reset or flush).
    need_headers: bool,
    /// The run started at a CRA / BLA picture: its RASL pictures are not decodable and are left
    /// out (as the software decoder does).
    skip_rasl: bool,
    first: bool,
    /// The size the MFT declares for its pictures was checked against the stream's (VP9 / AV1: the
    /// picture size is in the bitstream, and a decoder that disagrees would show padding or crop).
    size_checked: bool,
    /// [`VideoDecoder::flush`] drained the MFT, which then behaves as at the end of a stream: it
    /// only restarts at an IDR picture, the references of the run are gone.
    drained: bool,
    /// Test hook: fail every decode once this many samples were fed.
    fail_after: Option<u64>,
    fed: u64,
    name: &'static str,
    timings: Timings,
}

impl MfDecoder {
    /// A decoder for the stream, or why Media Foundation does not take it (unsupported format, no
    /// DXVA decoder for it on the GPU, no Direct3D-aware decoder MFT).
    pub fn new(stream: impl Into<Stream>) -> std::result::Result<Self, String> {
        let stream = stream.into();
        let plan = stream.plan()?;
        let api = mft::api()?;
        let gpu = Gpu::shared(api)?;
        gpu.supports(plan.profile, plan.format, plan.size)?;
        let format = plan.format;
        let on_card = wants_card(format);
        let mft = Mft::new(api, &gpu, &stream.spec(format), on_card)?;
        log::info!("hardware decoding: {} on {}", mft.name(), gpu.name());
        let geometry = stream.first_geometry(format);
        Ok(Self {
            name: stream.name(),
            info: stream.info(),
            geometry,
            stream,
            format,
            api,
            gpu,
            mft: Some(mft),
            readback: Readback::default(),
            on_card,
            in_flight: Vec::new(),
            need_headers: true,
            skip_rasl: false,
            first: true,
            size_checked: false,
            drained: false,
            fail_after: None,
            fed: 0,
            timings: Timings::default(),
        })
    }

    /// Test hook: from the `n`-th sample on, every decode fails as a lost device would.
    pub fn fail_after(&mut self, n: u64) {
        self.fail_after = Some(n);
    }

    /// Where the time went so far.
    pub fn timings(&self) -> Timings {
        self.timings
    }

    /// Name of the decoder MFT in use (diagnostics and tests).
    pub fn mft_name(&self) -> &str {
        self.mft.as_ref().map_or("", Mft::name)
    }

    /// The submitted presentation time an output stamped `t` belongs to.
    fn take_pts(&mut self, t: i64) -> i64 {
        if let Some(i) = self.in_flight.iter().position(|&p| p == t) {
            return self.in_flight.swap_remove(i);
        }
        // the MFT restamped it: pictures come out in presentation order, so the earliest
        match self.in_flight.iter().enumerate().min_by_key(|(_, p)| **p).map(|(i, _)| i) {
            Some(i) => self.in_flight.swap_remove(i),
            None => t,
        }
    }

    /// A VP9 / AV1 decoder must output the picture size the bitstream declares (H.264 / HEVC
    /// decoders report coded or cropped sizes, which the cropping handles).
    fn check_size(&mut self) -> std::result::Result<(), String> {
        self.size_checked = true;
        let (_, _, w, h) = self.geometry.crop;
        match (&self.stream, self.mft.as_ref().and_then(Mft::output_size)) {
            (Stream::Frame(_), Some(got)) if got != (w, h) => Err(format!("the decoder outputs {}x{} pictures, the stream says {w}x{h}", got.0, got.1)),
            _ => Ok(()),
        }
    }

    /// Take every picture the decoder has ready (presentation order).
    fn collect(&mut self, out: &mut Vec<DecodedFrame>) -> std::result::Result<(), String> {
        for _ in 0..MAX_OUTPUTS_PER_CALL {
            let Some(mft) = self.mft.as_ref() else { return Ok(()) };
            match mft.poll()? {
                Poll::NeedInput => return Ok(()),
                Poll::FormatChanged => self.size_checked = false,
                Poll::Frame(sample, t) => {
                    if !self.size_checked {
                        self.check_size()?;
                    }
                    let geometry = self.geometry;
                    // Pro Editor layer: a picture the host's own device can read stays on the card
                    // (each picture as the host wants it now: playing started or stopped does not
                    // wait for another decoder, D-2026-12-28-route-per-picture)
                    if if swap_at_keyframe() { self.on_card } else { wants_card(self.format) } {
                        let t0 = Instant::now();
                        let kept = surface::keep(&self.gpu, &sample, self.format, &geometry)?;
                        self.timings.readback += t0.elapsed();
                        if let Some(frame) = kept {
                            self.timings.frames += 1;
                            let pts = self.take_pts(t);
                            out.push(DecodedFrame { pts, frame, draft: false });
                            continue;
                        }
                    }
                    let (t0, mut convert) = (Instant::now(), Duration::ZERO);
                    let frame = self.readback.read(&self.gpu, &sample, self.format, |b| {
                        let c0 = Instant::now();
                        let f = biplanar::to_frame(b, &geometry);
                        convert = c0.elapsed();
                        f
                    })?;
                    self.timings.frames += 1;
                    self.timings.convert += convert;
                    self.timings.readback += t0.elapsed().saturating_sub(convert);
                    let pts = self.take_pts(t);
                    out.push(DecodedFrame { pts, frame, draft: false });
                }
            }
        }
        Err("the decoder keeps producing output".into())
    }

    /// Go over to keeping pictures on the card or to reading them back, as the host now wants
    /// ([`wants_card`]): with another MFT, told accordingly whether to hold pictures back. Only
    /// where a run starts, nothing in flight.
    fn follow_host(&mut self) {
        let on_card = wants_card(self.format);
        if on_card != self.on_card {
            self.on_card = on_card;
            self.mft = None;
        }
    }

    fn feed(&mut self, annex_b: &[u8], pts: i64) -> std::result::Result<Vec<DecodedFrame>, String> {
        let mut out = Vec::new();
        for attempt in 0..2 {
            let Some(mft) = self.mft.as_ref() else { return Err("no decoder".into()) };
            if mft.input(self.api, annex_b, pts)? {
                self.in_flight.push(pts);
                self.need_headers = false;
                self.collect(&mut out)?;
                // a decoder holds back a DPB's worth of pictures at most
                if self.in_flight.len() > MAX_IN_FLIGHT {
                    return Err(format!("the decoder holds {} pictures back", self.in_flight.len()));
                }
                return Ok(out);
            }
            // full: take what it has ready, then offer the sample again
            self.collect(&mut out)?;
            if attempt == 1 {
                break;
            }
        }
        Err("the decoder does not accept input".into())
    }
}

impl VideoDecoder for MfDecoder {
    fn decode(&mut self, sample: &[u8], pts: i64) -> Result<Vec<DecodedFrame>> {
        self.fed += 1;
        if self.fail_after.is_some_and(|n| self.fed > n) {
            return Err(CodecError::Decode("Media Foundation decoder failed (test hook)".into()));
        }
        gpu::ensure_com().map_err(CodecError::Decode)?;
        if self.drained {
            // A drained MFT cannot go on from the middle of a GOP (software decoders can). The
            // GOP cache seeks (`reset`) after every flush, so this is an error only for callers
            // that continue after one: the hybrid decoder then replays the run in software.
            if !self.stream.is_restart(sample) {
                return Err(CodecError::Decode("the hardware decoder was drained and restarts only at an IDR picture".into()));
            }
            self.drained = false;
            self.first = true;
        }
        if let Stream::Nal(info) = &self.stream
            && info.codec == NalCodec::Hevc
        {
            let types = info.nal_types(sample);
            if types.iter().any(|t| (16..=23).contains(t)) {
                // CRA / BLA starting a run: its RASL pictures reference pictures we never decoded.
                self.skip_rasl = self.first && types.iter().any(|t| (16..=21).contains(t) && !(19..=20).contains(t));
            } else if self.skip_rasl && types.iter().any(|t| matches!(t, 8 | 9)) {
                self.first = false;
                return Ok(Vec::new());
            }
        }
        self.first = false;
        // (`FILMCRAFT_ROUTE_SWAP=keyframe` only: playing started or stopped since this run did, so
        // change over to another MFT at a picture that needs none before it)
        let mut due = Vec::new();
        if swap_at_keyframe() && self.on_card != wants_card(self.format) && self.mft.is_some() && self.stream.is_restart(sample) {
            let t0 = Instant::now();
            due = self.flush();
            self.drained = false;
            self.follow_host();
            if route_trace() {
                eprintln!(
                    "route-trace {:9.3} {:p} changeover to card={} drained {} in {:.1} ms",
                    clock(),
                    self,
                    self.on_card,
                    due.len(),
                    t0.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
        // a VP9 key frame says the picture's size and colour (they are not in the container)
        if let Some(g) = self.stream.declared_picture(sample) {
            self.geometry = g;
        }
        let annex_b = self.stream.input(sample, self.need_headers).map_err(CodecError::Decode)?;
        if self.mft.is_none() {
            let t0 = Instant::now();
            let mft = Mft::new(self.api, &self.gpu, &self.stream.spec(self.format), self.on_card).map_err(CodecError::Decode)?;
            if route_trace() {
                eprintln!("route-trace {:9.3} {:p} new mft card={} in {:.1} ms", clock(), self, self.on_card, t0.elapsed().as_secs_f64() * 1000.0);
            }
            self.mft = Some(mft);
            self.size_checked = false;
            self.need_headers = true;
        }
        let (t0, spent) = (Instant::now(), self.timings.readback + self.timings.convert);
        let r = self.feed(&annex_b, pts).map_err(|e| {
            self.gpu.note_failure();
            CodecError::Decode(e)
        });
        let copying = (self.timings.readback + self.timings.convert).saturating_sub(spent);
        self.timings.decode += t0.elapsed().saturating_sub(copying);
        r.map(|out| {
            due.extend(out);
            due
        })
    }

    fn flush(&mut self) -> Vec<DecodedFrame> {
        let mut out = Vec::new();
        if gpu::ensure_com().is_err() {
            return out;
        }
        let drained = self.mft.as_ref().map(Mft::drain).transpose().and_then(|_| self.collect(&mut out));
        if let Err(e) = drained {
            log::warn!("{}: {e} while flushing", self.name);
        }
        self.in_flight.clear();
        // what follows a drain starts like a new run: the decoder is given the headers again
        self.need_headers = true;
        self.drained = true;
        out
    }

    fn reset(&mut self) {
        if route_trace() && self.on_card != wants_card(self.format) {
            eprintln!("route-trace {:9.3} {:p} reset changes route to card={}", clock(), self, !self.on_card);
        }
        self.follow_host();
        // after a seek no reference picture survives
        if gpu::ensure_com().is_ok() && self.mft.as_ref().map(Mft::flush).transpose().is_err() {
            self.mft = None;
        }
        self.in_flight.clear();
        self.need_headers = true;
        self.skip_rasl = false;
        self.first = true;
        self.size_checked = false;
        self.drained = false;
    }

    fn name(&self) -> &str {
        self.name
    }

    fn is_random_access(&self, sample: &[u8]) -> Option<bool> {
        self.info.is_random_access(sample)
    }

    fn is_disposable(&self, sample: &[u8]) -> bool {
        self.info.is_disposable(sample)
    }
}

impl Drop for MfDecoder {
    fn drop(&mut self) {
        // the decoder MFT is released on whichever thread drops the decoder: it needs COM
        let _ = gpu::ensure_com();
    }
}
