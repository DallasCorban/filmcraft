//! GOP-aware random access shared by the container sources (MP4/MOV, Matroska/WebM).
//!
//! Seeking: find the sample whose presentation interval covers the requested time, decode forward
//! from the preceding sync sample, and cache every decoded frame (keyed by pts). Playback requests
//! for the next frames therefore hit the cache or continue the running decoder without re-seeking.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, TryLockError, Weak};
use std::time::Duration;

use web_time::Instant;

use filmcraft_color::ColorInfo;
use filmcraft_frame::{Region, VideoFrame};

use crate::CodecError;
use crate::video::VideoDecoder;

/// Process-wide decode counters of every [`GopCache`] (benchmarks and diagnostics).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GopStats {
    /// Requests answered from the decoded-frame cache.
    pub hits: u64,
    /// Requests that had to decode.
    pub misses: u64,
    /// Decoder restarts at a sync sample (seeks).
    pub seeks: u64,
    /// Samples fed to decoders.
    pub decoded: u64,
    /// Decoded frames evicted from the cache.
    pub evicted: u64,
    /// Wall time spent inside decoders (`decode` / `flush`), nanoseconds.
    pub decode_ns: u64,
    /// Non-reference samples left out while catching up (frames already late).
    pub skipped: u64,
    /// Frames decoded in draft mode (reduced-resolution playback, [`VideoDecoder::set_draft`]).
    pub draft: u64,
    /// Pictures decoders output (hardware and software; [`crate::hw::hw_stats`] counts the
    /// hardware ones).
    pub frames: u64,
}

impl GopStats {
    /// Share of requests answered from the decoded-frame cache (0 when there were none).
    pub fn hit_rate(&self) -> f64 {
        let n = self.hits + self.misses;
        if n == 0 { 0.0 } else { self.hits as f64 / n as f64 }
    }

    /// Mean decoder wall time per sample fed (ms).
    pub fn decode_ms_per_sample(&self) -> f64 {
        if self.decoded == 0 { 0.0 } else { self.decode_ns as f64 / 1e6 / self.decoded as f64 }
    }
}

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static SEEKS: AtomicU64 = AtomicU64::new(0);
static DECODED: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static DECODE_NS: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static DRAFT: AtomicU64 = AtomicU64::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Count pictures a decoder call output.
fn count_frames<T>(out: &[T]) {
    FRAMES.fetch_add(out.len() as u64, Ordering::Relaxed);
}

/// Run a decoder call, adding its wall time to the process-wide counter.
fn timed<R>(f: impl FnOnce() -> R) -> R {
    let t0 = Instant::now();
    let r = f();
    DECODE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

/// The counters so far (they only grow; subtract two snapshots to measure an interval).
pub fn gop_stats() -> GopStats {
    GopStats {
        hits: HITS.load(Ordering::Relaxed),
        misses: MISSES.load(Ordering::Relaxed),
        seeks: SEEKS.load(Ordering::Relaxed),
        decoded: DECODED.load(Ordering::Relaxed),
        evicted: EVICTED.load(Ordering::Relaxed),
        decode_ns: DECODE_NS.load(Ordering::Relaxed),
        skipped: SKIPPED.load(Ordering::Relaxed),
        draft: DRAFT.load(Ordering::Relaxed),
        frames: FRAMES.load(Ordering::Relaxed),
    }
}

impl std::ops::Sub for GopStats {
    type Output = GopStats;
    fn sub(self, o: GopStats) -> GopStats {
        GopStats {
            hits: self.hits - o.hits,
            misses: self.misses - o.misses,
            seeks: self.seeks - o.seeks,
            decoded: self.decoded - o.decoded,
            evicted: self.evicted - o.evicted,
            decode_ns: self.decode_ns - o.decode_ns,
            skipped: self.skipped - o.skipped,
            draft: self.draft - o.draft,
            frames: self.frames - o.frames,
        }
    }
}

/// A container's video sample table, in decode (file) order. `Sync`: a cache decodes on its own
/// threads ([`isolated`]).
pub trait VideoSamples: Sync {
    fn count(&self) -> usize;
    /// Presentation timestamp of sample `i` (track units).
    fn pts(&self, i: usize) -> i64;
    /// Nearest sync sample at or before `i`.
    fn sync_before(&self, i: usize) -> usize;
    /// The sample presented at `t` (track units), if any.
    fn sample_at(&self, t: i64) -> Option<usize>;
    fn read(&self, i: usize) -> crate::Result<Vec<u8>>;
    /// Bytes sample `i` holds, from the index and without reading it. Implementations that know
    /// it should say so: the random-access search checks a candidate against its byte budget
    /// before [`read`](VideoSamples::read) allocates it. `None`: not known (read, then count).
    fn sample_size(&self, _i: usize) -> Option<u64> {
        None
    }
    fn make_decoder(&self) -> crate::Result<Box<dyn VideoDecoder>>;
}

/// The track time (units of `num / den` s) to look up the frame shown at `t` by, for a track whose
/// nominal rate is `rate`. `snap`: move the request back to the start of its frame first, see
/// [`snap_coarse_units`].
///
/// Rounded to the nearest unit (#73): muxers round frame times to the timescale (Matroska usually
/// to 1 ms), so a stamp can sit up to half a unit after the true time, and flooring missed every
/// frame stamped late.
pub(crate) fn lookup_time(t: filmcraft_time::Tick, num: i64, den: i64, rate: filmcraft_time::FrameRate, snap: bool) -> i64 {
    (if snap { rate.snap(t) } else { t }).to_rational_round(num, den)
}

/// Whether to look frames up by first moving the request back to the start of its frame (nominal
/// rate `rate`), for a track whose samples are stamped `stamps` (units of `num / den` s).
///
/// #73's tolerance of half a unit is only harmless while a unit is short against a frame. With a
/// unit of half a frame or more (an MP4 whose timescale is its frame rate, one unit per frame),
/// half a unit is a quarter of a frame or more, and from its middle on every frame was looked up
/// as the next one. Such a track can't place frames between its units anyway, so the request
/// first moves back to the start of its frame, which then rounds onto that frame's own stamp.
///
/// Only when every stamp is where that lookup lands for its nearest nominal frame: a coarse unit
/// is no constant rate. A variable-rate track with samples 2, 1, 2 units long at two units a frame
/// has a stamp between two nominal frames, and snapping would move a request at it onto the
/// frame before. Such a track keeps #73's lookup by the nearest unit.
pub(crate) fn snap_coarse_units(stamps: impl IntoIterator<Item = i64>, num: i64, den: i64, rate: filmcraft_time::FrameRate) -> bool {
    let unit = filmcraft_time::Tick::from_rational(1, num, den);
    if unit.0.saturating_mul(2) < rate.frame_duration().0 {
        return false;
    }
    stamps.into_iter().all(|p| lookup_time(rate.snap_nearest(filmcraft_time::Tick::from_rational(p, num, den)), num, den, rate, true) == p)
}

/// A container's sync sample for `i` when leading pictures need the GOP before: `sync` is the
/// index's own sync sample, `leads(i, key)` says `i` is shown before `key`. One step per GOP, so a
/// loop: a crafted index can chain tens of thousands of GOPs (#2803). A `sync` past `i` stops the
/// walk instead of looping on it.
pub(crate) fn open_gop_sync(mut i: usize, sync: impl Fn(usize) -> usize, leads: impl Fn(usize, usize) -> bool) -> usize {
    loop {
        let key = sync(i);
        if key == 0 || key > i || !leads(i, key) {
            return key;
        }
        i = key - 1;
    }
}

/// The sync sample to start decoding at for sample `i`: its sync sample, or an earlier one when
/// `i` is a leading picture of an open GOP (stored after its random-access picture, shown before
/// it, like the RASL pictures after every HEVC CRA of iPhone video). Those are predicted from the
/// GOP before, so a decoder starting at their random-access picture leaves them out.
fn decode_start(s: &dyn VideoSamples, i: usize) -> usize {
    let mut key = s.sync_before(i);
    while key > 0 && s.pts(i) < s.pts(key) {
        key = s.sync_before(key - 1).min(key - 1);
    }
    key
}

struct State {
    decoder: Option<Box<dyn VideoDecoder>>,
    /// The decoder only produces intra pictures: frames decode independently and in parallel.
    intra: bool,
    /// Idle decoders for parallel intra decoding.
    spare: Vec<Box<dyn VideoDecoder>>,
    /// Next sample (decode order) to feed, and the sync sample the current run started from.
    next: usize,
    start: usize,
    /// Highest pts the running decoder has output since it started (pictures leave in pts order).
    out_max: i64,
    /// Decoded frames by presentation pts (bounded).
    frames: BTreeMap<i64, Arc<VideoFrame>>,
    /// The cached frames that were decoded in draft mode: served to draft requests only.
    drafts: std::collections::BTreeSet<i64>,
    /// The cached frames still waiting for [`GopCache::finish`]'s crop and rotation: the request
    /// that takes one does it off the lock (#3467).
    raw: std::collections::BTreeSet<i64>,
    bytes: usize,
    /// When a frame was last asked of this cache.
    last_used: Instant,
    /// Presentation pts of the frame the last request wanted: eviction keeps a window around it
    /// (not around the newest decoded picture). Walking a long GOP dumps pictures in decode
    /// order; a window around those would throw away the playhead frame and force another walk.
    pin: i64,
    /// Only background requests (thumbnails, [`filmcraft_media::cancel::with_background`]) have
    /// used the decoder since it was made: it is given up as soon as another background request
    /// is done, whatever the caches' recency.
    background: bool,
    /// The sample the last request wanted (`usize::MAX` before any): with the two before it,
    /// tells a scrub dragged backwards (see `decode_until`).
    last_i: usize,
    /// The samples the two requests before that wanted: with `last_i`, whether a scrub is
    /// stepping back (twice in a row: frame workers deliver a forward drag's requests slightly
    /// out of order).
    prev_i: usize,
    prev_prev_i: usize,
    /// The read-behind of a scrub dragged backwards (see [`GopCache::read_behind`]).
    behind: Behind,
    /// The decode-ahead while the host plays (see [`GopCache::play_ahead`]).
    ahead: Ahead,
}

/// A cache's decode-ahead while the host plays (see [`GopCache::play_ahead`]).
#[derive(Default)]
struct Ahead {
    /// The worker is alive and has the requests' decoder (`State::decoder` is `None` meanwhile;
    /// `State::next` is the sample it feeds next).
    running: bool,
    /// The worker is asked to give the decoder back (a request must seek, or wants the other
    /// draft mode).
    stop: bool,
    /// Samples read for the worker, in decode order from `State::next` on: (pts, data).
    queue: std::collections::VecDeque<(i64, Vec<u8>)>,
    /// The sample after the last one queued.
    queued_to: usize,
    /// Every sample of the track is queued: the worker flushes the decoder after the last.
    end: bool,
    /// The run's draft mode ([`VideoDecoder::set_draft`]).
    draft: bool,
    /// The furthest sample a playing request of this run wanted: the worker leaves out the
    /// non-reference samples more than [`AHEAD_SKIP_BEHIND`] before it (see there).
    furthest: usize,
    /// Where the decode-ahead was when a playing request it could not reach last stopped it, and
    /// when a request went back there (the same file shown in two places at once): see
    /// [`AHEAD_THRASH`].
    left: Option<usize>,
    jumped: Option<Instant>,
    /// When a playing request last came: the worker stops [`AHEAD_IDLE`] after it.
    last_req: Option<Instant>,
    /// The thinning's carry (see [`thin_share`]): non-reference samples owed to be left out,
    /// fractional, so the ones left out are spread evenly.
    thin_owed: f64,
    /// When this run started: it thins out only [`AHEAD_THIN_AFTER`] later.
    since: Option<Instant>,
}

/// A cache's read-behind (see [`GopCache::read_behind`]).
#[derive(Default)]
struct Behind {
    /// Worker threads alive: each decodes stretches off the queue on a decoder of its own (so
    /// the requests' decoder keeps its place), and ends once the scrub back is over.
    workers: usize,
    /// Of them, those waiting for a stretch.
    idle: usize,
    /// Requests waiting for a picture the worker is to decode.
    waiting: usize,
    /// Stretches read and waiting to be decoded, the one nearest the playhead first.
    queue: std::collections::VecDeque<Stretch>,
    /// The samples `[start, end)` being decoded now, and whether that is to be given up (the
    /// scrub has left the stretch).
    runs: Vec<(usize, usize, bool)>,
    /// The earliest picture (pts) requests have asked for lately, and when it was asked: the
    /// playhead of a scrub dragged backwards (see [`State::going_back`]).
    low: i64,
    low_at: Option<Instant>,
    /// The sample the requests of that time started at, the sample of `low`, and how many times
    /// they have gone further back.
    top_i: usize,
    low_i: usize,
    lows: u32,
    /// How fast the scrub goes back and how fast the worker decodes (samples a second; 0: not
    /// measured yet), and whether the scrub is too fast for it (see [`BEHIND_SWEEP`]).
    speed: f64,
    rate: f64,
    sweep: bool,
    /// Where and when the speed is measured from: an earlier request of the scrub, a quarter
    /// second to three quarters ago (two requests a few milliseconds apart say little).
    mark_i: usize,
    mark_at: Option<Instant>,
    /// When a request last stepped back: for [`BEHIND_LINGER`] after it the cache keeps the
    /// stretches behind the playhead whole (see [`GopCache::behind_budget`]).
    at: Option<Instant>,
    /// Samples in the stretches last looked at, which size that budget.
    span: usize,
    /// The stretch decoded last, when all its samples went in: not read again right after
    /// (what it left uncached does not fit the budget).
    done: Option<(usize, usize)>,
    /// The second decoder cannot do this (intra only, or it gave pictures stamped otherwise
    /// than its samples, so stretches would never be found complete): no more read-behind.
    broken: bool,
}

impl Behind {
    /// Whether the picture of sample `i`, whose stretch starts at `key`, is being decoded or
    /// about to be.
    fn covers(&self, key: usize, i: usize) -> bool {
        self.runs.iter().any(|&(a, b, stop)| a == key && i < b && !stop) || self.queue.iter().any(|q| q.start == key && i < q.end)
    }
}

/// Samples `[start, end)` of a track, read for the read-behind worker: `start` is a sync sample.
struct Stretch {
    start: usize,
    end: usize,
    /// (pts, data) of each sample.
    samples: Vec<(i64, Vec<u8>)>,
}

impl State {
    /// A scrub is being dragged backwards: a request has asked for an earlier picture than any
    /// lately (within [`BEHIND_GAP`] of the one before), [`BEHIND_MIN_DROP`] samples or more
    /// back in all; and the host is not playing ([`set_host_playing`]). The requests in between
    /// do not matter: a host renders other frames around the playhead meanwhile (it caches the
    /// ones after it while idle), so a scrub back arrives as 639, 643, 644, 636, 637, 633, and
    /// frames cached ahead of a playhead at rest as 769, 770, 768. One step back counts (a click
    /// further back, a frame stepped back): the pictures behind it are decoded once, as the next
    /// steps back are those.
    fn going_back(&self) -> bool {
        let b = &self.behind;
        b.lows >= 1 && b.top_i.saturating_sub(b.low_i) >= BEHIND_MIN_DROP && b.low_at.is_some_and(|t| t.elapsed() < BEHIND_GAP) && !host_playing()
    }

    /// The last three requests went back (see `prev_i`).
    fn stepping_back(&self) -> bool {
        self.prev_prev_i != usize::MAX && self.last_i < self.prev_i && self.prev_i < self.prev_prev_i
    }
}

impl State {
    /// Give up the decoder (and the spare intra decoders): the next request that has to decode
    /// makes a new one and restarts at a sync sample. Returned so they are dropped off the lock.
    fn release_decoder(&mut self, pool: &Pool) -> Vec<Box<dyn VideoDecoder>> {
        if self.ahead.running {
            // the decode-ahead has the decoder out and is feeding it from `next`: in use
            return Vec::new();
        }
        let mut out = std::mem::take(&mut self.spare);
        if let Some(d) = self.decoder.take() {
            pool.decoders.fetch_sub(1, Ordering::Relaxed);
            out.push(d);
        }
        self.next = usize::MAX;
        out
    }

    /// Evict frames, earliest first, while `more` says so.
    fn release_frames(&mut self, pool: &Pool, more: impl Fn() -> bool) {
        while more() {
            let Some((pts, f)) = self.frames.pop_first() else { break };
            self.drafts.remove(&pts);
            self.raw.remove(&pts);
            self.bytes = self.bytes.saturating_sub(f.byte_size());
            pool.bytes.fetch_sub(f.byte_size(), Ordering::Relaxed);
            EVICTED.fetch_add(1, Ordering::Relaxed);
            filmcraft_frame::pool::recycle(f);
        }
    }

    /// The cached frame at `pts`, unless it is a draft frame and the request wants the exact one.
    fn cached(&self, pts: i64, draft_ok: bool) -> Option<&Arc<VideoFrame>> {
        self.frames.get(&pts).filter(|_| draft_ok || !self.drafts.contains(&pts))
    }

    /// The nearest usable frame at or before `pts` (robust to decoder pts quirks).
    fn at_or_before(&self, pts: i64, draft_ok: bool) -> Option<Taken> {
        let (pts, frame) = match self.cached(pts, draft_ok) {
            Some(f) => (pts, f),
            None => self.frames.range(..=pts).rev().find(|(p, _)| draft_ok || !self.drafts.contains(p)).map(|(p, f)| (*p, f))?,
        };
        Some(Taken { pts, frame: frame.clone(), raw: self.raw.contains(&pts) })
    }
}

/// A cached frame handed to a request, `raw` while it still waits for [`GopCache::finish`].
struct Taken {
    pts: i64,
    frame: Arc<VideoFrame>,
    raw: bool,
}

thread_local! {
    /// Caches whose lock this thread holds while decoding (see [`GopCache::frame`]).
    static DECODING: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Marks a cache as decoding on this thread until dropped (also on early return / `?`).
struct DecodingGuard(usize);

impl DecodingGuard {
    fn enter(cache: usize) -> Self {
        DECODING.with(|d| d.borrow_mut().push(cache));
        Self(cache)
    }
    fn active(cache: usize) -> bool {
        DECODING.with(|d| d.borrow().contains(&cache))
    }
}

impl Drop for DecodingGuard {
    fn drop(&mut self) {
        DECODING.with(|d| {
            let mut d = d.borrow_mut();
            if let Some(k) = d.iter().rposition(|&c| c == self.0) {
                d.remove(k);
            }
        });
    }
}

/// A decoder keeps its reference and in-flight pictures (hundreds of MB for a frame-threaded
/// 4K decoder), so only this many caches keep theirs once idle: a timeline's other clips make a
/// new one when the playhead reaches them, which costs what a seek costs.
const MAX_LIVE_DECODERS: usize = 4;

/// A cache asked for a frame this recently may be needed again soon (the next clip being
/// prefetched, a clip the user scrubs back to): it keeps its decoder up to [`HARD_DECODERS`], and
/// beyond [`MAX_LIVE_DECODERS`] only until it has been idle this long. Its frames are only kept
/// within [`FRAME_BUDGET`] once it has been idle for [`RECENT`]: going back to a clip left (or
/// paused) more than that long ago may cost a re-decode from its keyframe when other clips have
/// filled the budget meanwhile. Frames go least recently used cache first, earliest frames first.
const IDLE: Duration = Duration::from_secs(3);

/// A cache asked for a frame this recently is in use (a layer of the frame being composited): it
/// keeps its decoder and frames whatever the count. Caches idle for less than [`IDLE`] but longer
/// than this are a burst of navigation (thumbnails of every clip, the playhead jumping from clip
/// to clip) that the playhead has already left: they give up decoders beyond [`HARD_DECODERS`]
/// and frames beyond [`FRAME_BUDGET`]. Without this, everything touched within [`IDLE`] counted
/// as in use, so a burst held every clip's decoder (42 live hardware sessions, 6.5 GB of VRAM)
/// and hundreds of MB of frames per clip.
const RECENT: Duration = Duration::from_millis(500);

/// Most decoders caches idle for [`RECENT`] to [`IDLE`] keep together (a composite of a few
/// layers plus the clips just left behind).
const HARD_DECODERS: usize = 8;

/// Decoded frames all caches may hold together before idle ones give theirs up. Each cache also
/// has its own budget, which alone let every clip on a timeline keep hundreds of MB of frames
/// nobody was looking at.
pub const FRAME_BUDGET: usize = 1 << 30;

/// What the caches of a process share: the cap on live decoders and the frame budget.
struct Pool {
    caches: Mutex<Vec<Weak<Shared>>>,
    /// Caches that hold a decoder.
    decoders: AtomicUsize,
    max_decoders: usize,
    idle: Duration,
    /// Caches idle at least this long are no longer in use (see [`RECENT`]).
    recent: Duration,
    /// Decoders the caches idle for [`Self::recent`] but not [`Self::idle`] may keep.
    hard_decoders: usize,
    /// Bytes of the frames the caches hold.
    bytes: AtomicUsize,
    budget: usize,
}

/// The part of a [`GopCache`] its pool reaches.
struct Shared {
    state: Mutex<State>,
    pool: Arc<Pool>,
    /// Told when the read-behind worker has stored pictures, ended a stretch or has stretches
    /// queued (waited on with `state`).
    behind: Condvar,
    /// Told when the decode-ahead stored pictures, got samples, was asked to stop, or stopped.
    ahead: Condvar,
}

impl Drop for Shared {
    fn drop(&mut self) {
        let st = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        drop(st.release_decoder(&self.pool));
        self.pool.bytes.fetch_sub(st.bytes, Ordering::Relaxed);
    }
}

/// A cache's state unless another thread is using it (it is then decoding: not idle).
fn try_state(c: &Shared) -> Option<MutexGuard<'_, State>> {
    match c.state.try_lock() {
        Ok(g) => Some(g),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

impl Pool {
    fn new(max_decoders: usize, idle: Duration, budget: usize) -> Self {
        Self {
            caches: Mutex::new(Vec::new()),
            decoders: AtomicUsize::new(0),
            max_decoders,
            idle,
            recent: idle,
            hard_decoders: max_decoders,
            bytes: AtomicUsize::new(0),
            budget,
        }
    }

    /// Caches idle for `recent` (< the idle time) are still trimmed, down to `hard_decoders`.
    fn tiered(mut self, recent: Duration, hard_decoders: usize) -> Self {
        self.recent = recent.min(self.idle);
        self.hard_decoders = hard_decoders.max(self.max_decoders);
        self
    }

    /// The pool of every cache in the process.
    fn global() -> Arc<Pool> {
        static POOL: std::sync::OnceLock<Arc<Pool>> = std::sync::OnceLock::new();
        POOL.get_or_init(|| Arc::new(Pool::new(MAX_LIVE_DECODERS, IDLE, FRAME_BUDGET).tiered(RECENT, HARD_DECODERS))).clone()
    }

    fn register(&self, c: &Arc<Shared>) {
        let mut g = self.caches.lock().unwrap_or_else(PoisonError::into_inner);
        g.retain(|w| w.strong_count() > 0);
        g.push(Arc::downgrade(c));
    }

    /// The caches other than `me` idle for at least `idle` that `keep` selects, least recently used first. Other
    /// caches are only ever try-locked, so two caches trimming each other cannot deadlock.
    fn idle_others(&self, me: &Shared, idle: Duration, keep: impl Fn(&State) -> bool) -> Vec<Arc<Shared>> {
        let all: Vec<Arc<Shared>> = self.caches.lock().unwrap_or_else(PoisonError::into_inner).iter().filter_map(Weak::upgrade).collect();
        let mut idle: Vec<(Instant, Arc<Shared>)> = all
            .into_iter()
            .filter(|c| !std::ptr::eq(Arc::as_ptr(c), me))
            .filter_map(|c| {
                let used = try_state(&c).filter(|st| keep(st) && st.last_used.elapsed() >= idle).map(|st| st.last_used)?;
                Some((used, c))
            })
            .collect();
        idle.sort_by_key(|(used, _)| *used);
        idle.into_iter().map(|(_, c)| c).collect()
    }

    /// Take the decoders of idle caches, least recently used first, down to the cap. The caller
    /// drops them with no cache lock held: dropping a decoder can block (a hardware session waits
    /// for its frames in flight).
    #[must_use = "drop the released decoders with no cache lock held"]
    fn trim_decoders(&self, me: &Shared) -> Vec<Box<dyn VideoDecoder>> {
        let mut released = Vec::new();
        // first the caches idle for long, down to the cap; then those a burst has left behind
        for (idle, cap) in [(self.idle, self.max_decoders), (self.recent, self.hard_decoders)] {
            if self.decoders.load(Ordering::Relaxed) <= cap {
                continue;
            }
            for c in self.idle_others(me, idle, |st| st.decoder.is_some()) {
                if self.decoders.load(Ordering::Relaxed) <= cap {
                    break;
                }
                if let Some(mut st) = try_state(&c) {
                    released.extend(st.release_decoder(self));
                }
            }
        }
        released
    }

    /// Take the decoders of the caches other than `me` that only background requests have used
    /// (see [`State::background`]) and that are not decoding now. A burst of thumbnails (an import
    /// of many clips) touches every clip within moments, so the recency rules treat them all as
    /// in use; each software 4K decoder holds ~0.5 GB. The cache `me` just served keeps its
    /// decoder (hovering a clip asks for more of its frames). Drop the result with no cache lock
    /// held.
    #[must_use = "drop the released decoders with no cache lock held"]
    fn release_background(&self, me: &Shared) -> Vec<Box<dyn VideoDecoder>> {
        let all: Vec<Arc<Shared>> = self.caches.lock().unwrap_or_else(PoisonError::into_inner).iter().filter_map(Weak::upgrade).collect();
        let mut released = Vec::new();
        for c in all.iter().filter(|c| !std::ptr::eq(Arc::as_ptr(c), me)) {
            if let Some(mut st) = try_state(c)
                && st.background
                && st.decoder.is_some()
            {
                released.extend(st.release_decoder(self));
            }
        }
        released
    }

    /// Empty every cache whose lock is free (see [`release_idle`]). Decoders are dropped with no
    /// cache lock held, as for [`Self::trim_decoders`].
    fn release_idle(&self) {
        let all: Vec<Arc<Shared>> = self.caches.lock().unwrap_or_else(PoisonError::into_inner).iter().filter_map(Weak::upgrade).collect();
        let mut released = Vec::new();
        for c in &all {
            // try-locked: a cache another thread holds is decoding, so it is in use
            if let Some(mut st) = try_state(c) {
                st.release_frames(self, || true);
                released.extend(st.release_decoder(self));
            }
        }
        drop(released);
    }

    /// Evict the frames of caches idle for [`RECENT`], least recently used first, down to the
    /// budget. Caches in use keep theirs (each within its own budget): a frame evicted before it is shown costs a
    /// re-decode from the keyframe.
    fn trim_frames(&self, me: &Shared) {
        let over = || self.bytes.load(Ordering::Relaxed) > self.budget;
        if !over() {
            return;
        }
        for c in self.idle_others(me, self.recent, |st| !st.frames.is_empty()) {
            if !over() {
                break;
            }
            if let Some(mut st) = try_state(&c) {
                st.release_frames(self, over);
            }
        }
    }
}

/// Free the decoded frames and the decoders of every cache that nobody is using right now,
/// process-wide. The frame budget only trims caches that were idle for [`RECENT`] while another
/// cache is asking for frames, so after a long job (an export) every source keeps up to
/// [`FRAME_CACHE_CEILING`] of frames and its decoders until the session ends. Whoever finishes
/// such a job calls this. A cache a thread is decoding on (its lock is held) is skipped, so
/// concurrent users lose nothing; a cache emptied here only re-decodes from a sync sample when
/// asked again.
pub fn release_idle() {
    Pool::global().release_idle();
}

/// Caches that hold a decoder right now, process-wide (`perf.stats`).
pub fn live_decoders() -> usize {
    Pool::global().decoders.load(Ordering::Relaxed)
}

/// Bytes of decoded frames the caches hold right now, process-wide (`perf.stats`).
pub fn cached_bytes() -> usize {
    Pool::global().bytes.load(Ordering::Relaxed)
}

/// Decoder + decoded-frame cache for one video track.
pub struct GopCache {
    shared: Arc<Shared>,
    /// Colour signalled by the container, which wins over the bitstream's.
    explicit_color: Option<ColorInfo>,
    /// Clockwise quarter turns from the container's display matrix, applied to every frame.
    rotation: u8,
    /// The container's clean aperture, cut from every frame before the rotation.
    crop: Option<Region>,
    budget: usize,
    /// Whether a scrub dragged backwards is decoded behind (see [`Self::read_behind`]).
    read_behind: bool,
    /// Decode-ahead (Pro Editor layer): while the host plays ([`set_host_playing`]), a worker
    /// thread takes the requests' decoder and feeds it the clip's samples in order, up to
    /// [`AHEAD_SAMPLES`] past the furthest frame asked for, with the lock released while each
    /// sample decodes, and the cache keeps [`PLAY_FRAMES`] pictures, evicting those behind the
    /// requests first. Requests take their pictures from the cache, or wait for the worker when
    /// it will reach theirs, and never move the decoder; a request it will not reach (a jump, a
    /// loop, a frame asked for with time to spare) has the decoder handed back first.
    ///
    /// Frame workers used to drive the decoder: each frame's request decoded its way to that
    /// frame with the lock held, the frames between were evicted (the ordinary budget holds 11
    /// pictures of 4K 10-bit 4:2:2) before their requests came, and a host compositing two clips
    /// fetched them one after the other, so two stacked 10-bit clips showed 3 to 6 frames a
    /// second while their decoders decoded every picture of both. The shape is FilmCraft's open
    /// #4691 (decode ahead in the cache while playing, lock released per sample, a larger
    /// playing cache), cut down to what the Pro Editor's host needs (it drops late frames
    /// itself). `FILMCRAFT_PLAY_AHEAD=off` turns it off, for comparisons.
    play_ahead: bool,
    /// Unit tests play without the host: whether this cache's host plays.
    #[cfg(test)]
    test_playing: Option<Arc<std::sync::atomic::AtomicBool>>,
}

/// The cache reserves room for this many small frames: a frame-threaded decoder runs up to ~2x
/// its thread count ahead of the frame it returns, and playback prefetches ahead of the playhead.
const MIN_FRAMES: usize = 64;
/// A source cache never retains more decoded pixels than this, regardless of frame dimensions.
/// In particular, untrusted VP9 `show_existing_frame` samples must not turn the small-frame
/// reserve above into an unbounded number of full-resolution copies.
const FRAME_CACHE_CEILING: usize = 384 << 20;

/// A running decoder up to this many samples before the wanted sample's sync sample keeps going
/// rather than restarting at the sync sample.
const CONTINUE_THROUGH: usize = 48;

/// Scrub seeks drained after the wanted sample (see `decode_until`).
static DRAINS: AtomicU64 = AtomicU64::new(0);

/// How many scrub seeks drained the decoder after the wanted sample so far.
pub fn scrub_drains() -> u64 {
    DRAINS.load(Ordering::Relaxed)
}

/// Whether a request stepping back keeps the frames behind it before those ahead (on unless
/// `FILMCRAFT_SCRUB_KEEP_BEHIND=off`, for comparisons).
fn keep_behind() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("FILMCRAFT_SCRUB_KEEP_BEHIND").is_ok_and(|v| matches!(v.trim(), "off" | "0" | "false" | "no")))
}

/// Whether a scrub's seek drains the decoder after the wanted sample (on unless
/// `FILMCRAFT_SCRUB_DRAIN=off`, for comparisons).
fn scrub_drain() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("FILMCRAFT_SCRUB_DRAIN").is_ok_and(|v| matches!(v.trim(), "off" | "0" | "false" | "no")))
}

/// Read-behind workers started (see [`GopCache::read_behind`]).
static BEHIND_RUNS: AtomicU64 = AtomicU64::new(0);

/// How many read-behind workers scrubs dragged backwards have started so far.
pub fn scrub_behind_runs() -> u64 {
    BEHIND_RUNS.load(Ordering::Relaxed)
}

/// Whether a scrub dragged backwards is decoded behind (on unless `FILMCRAFT_SCRUB_BEHIND=off`,
/// for comparisons).
fn read_behind_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("FILMCRAFT_SCRUB_BEHIND").is_ok_and(|v| matches!(v.trim(), "off" | "0" | "false" | "no")))
}

/// A scrub stepping back wants this many pictures behind the playhead cached before it gets to
/// them (about half a second of camera footage).
const BEHIND_LOOK: usize = 24;
/// Samples after the wanted one (decode order) that may be shown before it (reordered B pictures).
const BEHIND_REORDER: usize = 8;
/// The longest stretch the worker decodes, in samples and in bytes read. A longer group of
/// pictures is left to the requests, as before.
const BEHIND_MAX_SAMPLES: usize = 128;
const BEHIND_MAX_BYTES: usize = 256 << 20;
/// Stretches behind the playhead read ahead at most (when the budget holds them).
const BEHIND_DEPTH: usize = 3;
/// Read-behind workers per cache, each with a decoder. One: a second did not add pictures a
/// second on 4K camera footage (two FFmpeg decoders took twice as long each; two hardware
/// sessions gave a fifth more together), and a request waiting for its own stretch waited longer.
const BEHIND_WORKERS: usize = 1;
/// Pictures kept beyond the stretches while a scrub steps back (those just ahead of the playhead).
const BEHIND_MARGIN: usize = 8;
/// A cache never holds more than this while a scrub steps back, whatever the picture size,
/// unless the host allows more ([`set_scrub_behind_budget`]): a 48-picture group of 4K 10-bit
/// 4:2:2 (33 MB a picture) is 1.6 GB, so this default keeps only part of one; larger hosts keep two.
const BEHIND_CACHE_CEILING: usize = 1536 << 20;
static BEHIND_CEILING: AtomicUsize = AtomicUsize::new(BEHIND_CACHE_CEILING);
/// The larger budget and the worker stay this long after the last step back (a scrub going back
/// and forth over a spot keeps what it decoded).
const BEHIND_LINGER: Duration = Duration::from_millis(if cfg!(test) { 150 } else { 2000 });
/// A scrub dragged backwards goes back by at least this many samples in all, each request
/// further back within [`BEHIND_GAP`] of the one before (see [`State::going_back`]).
const BEHIND_MIN_DROP: usize = 4;
const BEHIND_GAP: Duration = Duration::from_millis(if cfg!(test) { 150 } else { 1500 });
/// The scrub is still going back while a request further back came within this long (a scrub
/// back asks for one every few hundredths of a second): only then does the worker start on
/// another stretch, and does the cache keep what is behind the playhead before what is after.
const BEHIND_FRESH: Duration = Duration::from_millis(if cfg!(test) { 150 } else { 300 });
/// A request waits for the worker to decode its own stretch when it is at least this many
/// samples into it (see `frame_late_locked`).
const BEHIND_COVER_MIN: usize = 12;
/// A scrub back is too fast for the read-behind when it passes more samples a second than this
/// share of what the worker decodes (4K 10-bit 4:2:2 at twice real time on a 16-core
/// processor): whole stretches would arrive after the playhead has left them, so each request
/// decodes its own picture instead, without the pictures nothing references. The second
/// number starts it, the first ends it.
const BEHIND_SWEEP: (f64, f64) = (0.8, 1.0);

/// `FILMCRAFT_AHEAD_TRACE=1`: one line per decode-ahead start, stop and wait (diagnostics).
fn ahead_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FILMCRAFT_AHEAD_TRACE").is_some())
}

/// Decode-ahead runs started (see [`GopCache::play_ahead`]).
static AHEAD_RUNS: AtomicU64 = AtomicU64::new(0);

/// How many decode-ahead runs playing previews have started so far.
pub fn play_ahead_runs() -> u64 {
    AHEAD_RUNS.load(Ordering::Relaxed)
}

/// Whether a decode-ahead behind the requests thins out (on unless `FILMCRAFT_THIN=off`, for
/// comparisons; see [`thin_share`]).
fn thin_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("FILMCRAFT_THIN").is_ok_and(|v| matches!(v.trim(), "off" | "0" | "false" | "no")))
}

/// Whether a clip decodes ahead on its own while the host plays (on unless
/// `FILMCRAFT_PLAY_AHEAD=off`, for comparisons).
fn play_ahead_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("FILMCRAFT_PLAY_AHEAD").is_ok_and(|v| matches!(v.trim(), "off" | "0" | "false" | "no")))
}

/// While playing, the decode-ahead feeds the decoder this many samples past the furthest frame
/// asked for: a frame-threaded decoder hands a picture out only after a dozen more samples, and
/// the frames after the request are the next ones wanted.
const AHEAD_SAMPLES: usize = 40;
/// The decode-ahead stops this long after the last playing request (playback left this clip; it
/// stops at once when playing stops). Not shorter: a frame of a heavy stack can take most of a
/// second, and its clips are asked for once per frame, so a short wait ended the decode-ahead
/// between frames and each frame decoded its way there again.
const AHEAD_IDLE: Duration = Duration::from_millis(2000);
/// While the decode-ahead is more than this many samples behind the furthest frame a playing
/// request wanted, it leaves out the samples nothing references. The host asks for frames at most
/// 20 ahead of its clock and never for one 6 behind the furthest it sent, so these frames are
/// behind its clock: it has passed them. A request for one anyway is decoded apart
/// ([`GopCache::private_frame`]), never by moving the decoder back.
const AHEAD_SKIP_BEHIND: usize = 24;
/// Thinning (Pro Editor, D-2026-12-13-falling-behind): a frame-threaded decoder hands a picture out
/// about 16 samples after it was fed, so a decode-ahead fed less than this far past the furthest
/// playing request (it is fed at most [`AHEAD_SAMPLES`] past it) has fewer than 16 pictures made
/// ahead of it: the host's frames then wait for
/// the decoder, holding its render lanes (measured: three stacked 10-bit clips, thinned to stay
/// near the sound, rendered 20 frames a second on 4 lanes each waiting 150 to 200 ms; bands of
/// 24+16, 32+8 and 36+4 samples gave 26, 28 and 30 a second, 40+1, thinning all or nothing,
/// froze).
const AHEAD_THIN_FROM: usize = 32;
/// ...and over this many samples more of shortfall the share of non-reference samples it leaves
/// out goes from none to all (see [`thin_share`]).
const AHEAD_THIN_SPAN: usize = 8;
/// A playing request for a picture the decode-ahead left out is answered with the nearest picture
/// before it, no further back than this many frames (see [`GopCache::stand_in`]).
const AHEAD_STAND_IN_FRAMES: i64 = 4;
/// A run thins out only this long after it started: a run starts at the sync sample before the
/// first request, so it starts behind, and the host waits for the first frames anyway (thinning
/// then would only show the first frames of every play and every cut with stand-ins).
const AHEAD_THIN_AFTER: Duration = Duration::from_millis(500);
/// Pictures left out by the thinning that a playing request then got a stand-in for.
static AHEAD_STAND_INS: AtomicU64 = AtomicU64::new(0);

/// How many playing requests were answered with a stand-in picture (see [`GopCache::stand_in`]).
pub fn play_ahead_stand_ins() -> u64 {
    AHEAD_STAND_INS.load(Ordering::Relaxed)
}

/// The share (0 to 1) of non-reference samples a decode-ahead fed up to sample `next` leaves out
/// while the furthest playing request is at sample `furthest`: none while it is fed
/// [`AHEAD_THIN_FROM`] + [`AHEAD_THIN_SPAN`] past it, all once it is fed no further than
/// [`AHEAD_THIN_FROM`] past it, in proportion between. A decoder slower than the play thins out
/// just enough to keep up, and a heavy stretch plays every second or third picture of a clip
/// evenly instead of every picture late (mpv's decoder frame-dropping and FFmpeg's `skip_frame`
/// nonref do the same, all or nothing).
fn thin_share(next: usize, furthest: usize) -> f64 {
    // (`FILMCRAFT_THIN_BAND=<from>,<span>` replaces the two, for tuning)
    static BAND: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    let (from, span) = *BAND.get_or_init(|| {
        std::env::var("FILMCRAFT_THIN_BAND")
            .ok()
            .and_then(|v| v.split_once(',').and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse::<usize>().ok()?.max(1)))))
            .unwrap_or((AHEAD_THIN_FROM, AHEAD_THIN_SPAN))
    });
    let shortfall = (furthest + from + span) as f64 - next as f64;
    (shortfall / span as f64).clamp(0.0, 1.0)
}
/// A playing request at most this many samples behind the decode-ahead, for a picture it passed,
/// is decoded apart; one further behind is a jump (another use of the file, a loop).
const AHEAD_PASSED_BACK: usize = 64;
/// Samples the decode-ahead left out, and pictures it had passed that a request then asked for.
static AHEAD_SKIPPED: AtomicU64 = AtomicU64::new(0);
static AHEAD_PASSED: AtomicU64 = AtomicU64::new(0);

/// How many samples decode-ahead runs left out to catch up, and how many pictures they had
/// passed were asked for afterwards (each decoded apart).
pub fn play_ahead_skips() -> (u64, u64) {
    (AHEAD_SKIPPED.load(Ordering::Relaxed), AHEAD_PASSED.load(Ordering::Relaxed))
}

/// A playing request the decode-ahead cannot reach, back near where the last such request had
/// stopped it, is one file shown in two places at once (B-roll cut from the clip under it): one
/// decoder serves both, and stopping and restarting the decode-ahead between them cost more than
/// the requests decoding their own frames (holds of 2.2 to 2.5 s against 0.6 s in a 182-clip
/// edit). The decode-ahead then rests this long. A loop's jump back to its start does not count.
const AHEAD_THRASH: Duration = Duration::from_millis(3000);

/// While playing, a cache holds this many pictures whatever their size (within the host's
/// ceiling, [`behind_ceiling`]): the frames the host asks for ahead of the playhead (up to 20),
/// the decode-ahead past them, and those a frame-threaded decoder has in flight. The ordinary
/// budget holds 11 pictures of 4K 10-bit 4:2:2, so a frame decoded on the way to one 20 ahead
/// was evicted before the playhead reached it.
const PLAY_FRAMES: usize = 80;

/// [`BEHIND_CEILING`], or `FILMCRAFT_SCRUB_BEHIND_MB` when set (for comparisons).
fn behind_ceiling() -> usize {
    static FIXED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let fixed =
        FIXED.get_or_init(|| std::env::var("FILMCRAFT_SCRUB_BEHIND_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).map(|mb| mb.saturating_mul(1 << 20)));
    fixed.unwrap_or_else(|| BEHIND_CEILING.load(Ordering::Relaxed))
}

/// The most decoded pictures (bytes) one cache may hold while a scrub steps back through its
/// clip, and for [`BEHIND_LINGER`] after: the host sets it from the memory the machine has. Never
/// below the ordinary ceiling of a cache.
pub fn set_scrub_behind_budget(bytes: usize) {
    BEHIND_CEILING.store(bytes.max(FRAME_CACHE_CEILING), Ordering::Relaxed);
}

/// Asks the host whether a preview is playing ([`set_host_playing`]); unset: never.
static HOST_PLAYING: std::sync::OnceLock<fn() -> bool> = std::sync::OnceLock::new();

/// Tell the caches how to ask whether the host is playing a preview: no read-behind then (a
/// loop's jump back, or frames delivered out of order, is not a scrub dragged backwards).
pub fn set_host_playing(playing: fn() -> bool) {
    let _ = HOST_PLAYING.set(playing);
}

/// Whether the host says it is playing a preview ([`set_host_playing`]; false when it never said).
pub fn host_playing() -> bool {
    HOST_PLAYING.get().is_some_and(|f| f())
}

/// Asks the host whether it is exporting ([`set_host_exporting`]); unset: never.
static HOST_EXPORTING: std::sync::OnceLock<fn() -> bool> = std::sync::OnceLock::new();

/// Pro Editor layer: tell the card's decoders how to ask whether the host is exporting. Its
/// pictures then stay on the card as they do while it plays (`media_foundation::surface`), for a
/// host that draws them there; nothing else changes (the caches still go by [`host_playing`]).
pub fn set_host_exporting(exporting: fn() -> bool) {
    let _ = HOST_EXPORTING.set(exporting);
}

/// Whether the host says it is exporting ([`set_host_exporting`]; false when it never said).
pub fn host_exporting() -> bool {
    HOST_EXPORTING.get().is_some_and(|f| f())
}

/// Threads that run the caches' decoding (see [`isolated`]); `None` where none can be made.
#[cfg(not(target_arch = "wasm32"))]
fn decode_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().map(std::num::NonZeroUsize::get).unwrap_or(1);
        rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("decode-{i}")).build().ok()
    })
    .as_ref()
}

/// Run a cache's decoding, its lock held by the caller, on [`decode_pool`], the caller waiting
/// without doing other rayon work meanwhile (#480).
///
/// That decoding starts rayon work (a decoder's slices, cropping and rotating the frames). On the
/// pool of the render jobs that ask the cache for frames, a worker that took part of it could,
/// waiting inside it, pick up another of those jobs and block on the lock: the lock holder then
/// waits for its work on the blocked worker's stack, and that worker for the lock, for good (an
/// export of rotated iPhone clips stopped making frames). On the decode pool that work only ever
/// runs beside other caches' decoding, which never waits for a cache's lock. A caller that is a
/// rayon worker would also run other jobs of its pool while it waits for the decode pool, some
/// of them asking for a cache's lock while it holds this one: it waits on a plain thread instead.
fn isolated<T: Send>(f: impl FnOnce() -> crate::Result<T> + Send) -> crate::Result<T> {
    let ctx = filmcraft_media::cancel::Context::current();
    let job = move || ctx.run(f);
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(pool) = decode_pool() {
        if rayon::current_thread_index().is_none() {
            return pool.install(job);
        }
        let slot = Mutex::new(Some(job));
        let waited = std::thread::scope(|scope| {
            let spawned = std::thread::Builder::new().name("decode-wait".into()).spawn_scoped(scope, || {
                let job = slot.lock().unwrap_or_else(PoisonError::into_inner).take();
                job.map(|job| pool.install(job))
            });
            spawned.map(std::thread::ScopedJoinHandle::join)
        });
        return match waited {
            Ok(Ok(Some(r))) => r,
            Ok(Err(_)) => Err(CodecError::Decode("internal error while decoding".into())),
            // no thread to wait on: decode here, as before
            Ok(Ok(None)) | Err(_) => match slot.into_inner().unwrap_or_else(PoisonError::into_inner) {
                Some(job) => job(),
                None => Err(CodecError::Decode("internal error while decoding".into())),
            },
        };
    }
    job()
}

/// Most sync candidates, and bytes read from them, one search for a random-access sample may try.
// 65 536 probes is 18 minutes of an unkeyed 60 fps stream: far past any real GOP, yet each hostile probe stays bounded by the byte budget
const MAX_RANDOM_ACCESS_PROBES: usize = 65_536;
const MAX_RANDOM_ACCESS_PROBE_BYTES: usize = 512 << 20;

/// The container's sync flags may be wrong for the codec (an MP4 without `stss` marks every
/// sample): step back from sync sample `key` to one the decoder can start from (`is_ra` says, with
/// None meaning "cannot tell", which is taken as yes). A file whose index aliases many claimed
/// keyframes onto one large non-random-access sample would otherwise read it once per claim, so
/// the search is bounded in probes and bytes, and stops when the request is cancelled.
fn random_access_at_or_before(s: &dyn VideoSamples, mut key: usize, mut is_ra: impl FnMut(&[u8]) -> Option<bool>) -> crate::Result<usize> {
    let (mut probes, mut bytes) = (0usize, 0usize);
    // polled before the sample-zero exit too: a cancelled request must not go on to decode from there
    if filmcraft_media::cancel::cancelled() {
        return Err(CodecError::Cancelled);
    }
    while key > 0 {
        if filmcraft_media::cancel::cancelled() {
            return Err(CodecError::Cancelled);
        }
        // refused before the read: a claimed keyframe that is one huge sample must not be loaded
        if s.sample_size(key).is_some_and(|n| n > (MAX_RANDOM_ACCESS_PROBE_BYTES - bytes) as u64) {
            return Err(CodecError::Decode("no random-access picture found before the requested frame".into()));
        }
        let data = s.read(key)?;
        // a container that cannot say a sample's size (see `sample_size`) is checked after the read:
        // the initial read of an unknown size is allowed, but one sample past the budget ends the search
        if data.len() > MAX_RANDOM_ACCESS_PROBE_BYTES - bytes {
            return Err(CodecError::Decode("no random-access picture found before the requested frame".into()));
        }
        if is_ra(&data) != Some(false) {
            break;
        }
        probes += 1;
        bytes = bytes.saturating_add(data.len());
        if probes >= MAX_RANDOM_ACCESS_PROBES || bytes > MAX_RANDOM_ACCESS_PROBE_BYTES {
            return Err(CodecError::Decode("no random-access picture found before the requested frame".into()));
        }
        key = s.sync_before(key - 1);
    }
    Ok(key)
}

impl GopCache {
    pub fn new(explicit_color: Option<ColorInfo>) -> Self {
        // unit tests count decoder restarts: each of their caches gets a pool of its own
        let pool = if cfg!(test) { Arc::new(Pool::new(MAX_LIVE_DECODERS, IDLE, FRAME_BUDGET).tiered(RECENT, HARD_DECODERS)) } else { Pool::global() };
        Self::in_pool(explicit_color, pool)
    }

    /// An empty cache whose decoders and frame memory count against `pool`.
    fn in_pool(explicit_color: Option<ColorInfo>, pool: Arc<Pool>) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                decoder: None,
                intra: false,
                spare: Vec::new(),
                next: usize::MAX,
                start: 0,
                out_max: i64::MIN,
                frames: BTreeMap::new(),
                drafts: Default::default(),
                raw: Default::default(),
                bytes: 0,
                last_used: Instant::now(),
                pin: i64::MIN,
                background: false,
                last_i: usize::MAX,
                prev_i: usize::MAX,
                prev_prev_i: usize::MAX,
                behind: Behind::default(),
                ahead: Ahead::default(),
            }),
            pool: pool.clone(),
            behind: Condvar::new(),
            ahead: Condvar::new(),
        });
        pool.register(&shared);
        // (unit tests count decoder restarts and samples fed: theirs ask for it)
        Self {
            shared,
            explicit_color,
            rotation: 0,
            crop: None,
            budget: FRAME_CACHE_CEILING,
            read_behind: !cfg!(test) && read_behind_on(),
            play_ahead: !cfg!(test) && play_ahead_on(),
            #[cfg(test)]
            test_playing: None,
        }
    }

    /// Turn every decoded frame clockwise by `quarter_turns` × 90° (the container's display
    /// rotation, e.g. portrait phone video stored landscape).
    pub fn with_rotation(mut self, quarter_turns: u8) -> Self {
        self.rotation = quarter_turns % 4;
        self
    }

    /// Cut every decoded frame to `region` (the container's clean aperture, in stored picture
    /// coordinates) before the rotation, as cropping and the display matrix compose.
    pub fn with_crop(mut self, region: Option<Region>) -> Self {
        self.crop = region;
        self
    }

    /// Colour signalled by the container wins over the bitstream's (YUV frames only); the
    /// container's clean aperture and then its display rotation are applied.
    fn finish(&self, f: VideoFrame) -> VideoFrame {
        let mut f = self.colored(f);
        if let Some(r) = self.crop {
            f = f.cropped(r);
        }
        if self.rotation != 0 { f.rotated(self.rotation) } else { f }
    }

    /// `f` with the container's colour, which costs nothing (raw frames carry it too).
    fn colored(&self, mut f: VideoFrame) -> VideoFrame {
        if let Some(c) = self.explicit_color
            && !matches!(f.data, filmcraft_frame::PixelData::Rgba8(_) | filmcraft_frame::PixelData::RgbaF32(_))
        {
            f.color = c;
        }
        f
    }

    /// Cache decoder output. Cropping and rotating a 4K frame takes longer than decoding it: with
    /// the lock held, every frame worker and the decoder itself would wait for it, and a rotated
    /// phone clip played at 2 fps (#3467). The frame is cached raw instead and [`Self::finished`]
    /// does that work off the lock, for the frames requests actually take.
    /// Returns the stored picture as a request would take it, which the caller keeps even when
    /// the cache evicts it again to meet the budget.
    fn store(&self, st: &mut State, pts: i64, f: VideoFrame, draft: bool) -> Taken {
        if self.crop.is_none() && self.rotation == 0 {
            let frame = self.store_finished(st, pts, self.finish(f), draft);
            return Taken { pts, frame, raw: false };
        }
        let frame = self.store_finished(st, pts, self.colored(f), draft);
        // an evicted frame leaves no entry to mark
        if st.frames.contains_key(&pts) {
            st.raw.insert(pts);
        }
        Taken { pts, frame, raw: true }
    }

    /// `t`'s frame with [`Self::finish`] applied, which must run without the cache's lock. The
    /// finished frame replaces the raw one in the cache unless that was evicted or replaced meanwhile.
    fn finished(&self, t: Taken) -> Arc<VideoFrame> {
        if !t.raw {
            return t.frame;
        }
        let done = Arc::new(self.finish(VideoFrame::clone(&t.frame)));
        let mut st = self.shared.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.frames.get(&t.pts).is_some_and(|f| Arc::ptr_eq(f, &t.frame)) {
            let draft = st.drafts.contains(&t.pts);
            self.store_finished(&mut st, t.pts, done.clone(), draft);
        }
        drop(st);
        // the raw planes serve the next decoded pictures once nothing else holds them
        filmcraft_frame::pool::recycle(t.frame);
        done
    }

    /// The small-frame reserve may use the configured cache budget, but may never enlarge it.
    fn cache_budget(&self, frame_bytes: usize) -> usize {
        let reserve = MIN_FRAMES.saturating_mul(frame_bytes).min(FRAME_CACHE_CEILING);
        self.budget.min(FRAME_CACHE_CEILING).max(reserve)
    }

    /// While a scrub steps back, and for [`BEHIND_LINGER`] after: room for the stretch behind the
    /// playhead and the one it is in, so each is decoded once and stepped back through from
    /// memory (0 otherwise). The ordinary budget holds 11 pictures of 4K 10-bit 4:2:2 and keeps a
    /// window around the request, which drops the pictures a step back asks for next.
    fn behind_budget(&self, st: &State, frame_bytes: usize) -> usize {
        if !self.read_behind || !st.behind.at.is_some_and(|t| t.elapsed() < BEHIND_LINGER) {
            return 0;
        }
        // the stretch the playhead is in, and one for each worker to be decoding behind it
        let frames = (BEHIND_WORKERS + 1) * st.behind.span.clamp(1, BEHIND_MAX_SAMPLES) + BEHIND_MARGIN;
        frames.saturating_mul(frame_bytes).min(behind_ceiling())
    }

    /// Back within the ordinary budget once a scrub back is over: the frames farthest from the
    /// last request go.
    fn trim(&self, st: &mut State) {
        let Some(frame_bytes) = st.frames.values().next().map(|f| f.byte_size()) else { return };
        self.trim_to(st, self.cache_budget(frame_bytes));
    }

    fn trim_to(&self, st: &mut State, budget: usize) {
        let before = st.bytes;
        while st.bytes > budget && st.frames.len() > 1 {
            let (Some(&first), Some(&last)) = (st.frames.keys().next(), st.frames.keys().next_back()) else { break };
            let victim = if st.pin.saturating_sub(first) > last.saturating_sub(st.pin) { first } else { last };
            if let Some(v) = st.frames.remove(&victim) {
                st.drafts.remove(&victim);
                st.raw.remove(&victim);
                st.bytes = st.bytes.saturating_sub(v.byte_size());
                EVICTED.fetch_add(1, Ordering::Relaxed);
                filmcraft_frame::pool::recycle(v);
            }
        }
        self.shared.pool.bytes.fetch_sub(before - st.bytes, Ordering::Relaxed);
    }

    /// Cache a frame [`Self::finish`] has been applied to ([`Self::store`] marks a raw one after).
    /// Returns the stored picture, which the caller keeps even when the cache evicts it again.
    fn store_finished(&self, st: &mut State, pts: i64, f: impl Into<Arc<VideoFrame>>, draft: bool) -> Arc<VideoFrame> {
        let f = f.into();
        st.last_used = Instant::now();
        if draft {
            st.drafts.insert(pts);
            DRAFT.fetch_add(1, Ordering::Relaxed);
        } else {
            st.drafts.remove(&pts);
        }
        let playing = self.playing_lately(st);
        let budget = self.cache_budget(f.byte_size()).max(self.behind_budget(st, f.byte_size())).max(if playing {
            PLAY_FRAMES.saturating_mul(f.byte_size()).min(behind_ceiling())
        } else {
            0
        });
        let before = st.bytes;
        st.bytes += f.byte_size();
        st.raw.remove(&pts);
        if let Some(old) = st.frames.insert(pts, f.clone()) {
            st.bytes -= old.byte_size();
            filmcraft_frame::pool::recycle(old);
        }
        // Evict frames far from the request (pin), not the newest decode. A frame-threaded
        // decoder can emit a burst past the playhead; pivoting on those pts used to drop the
        // wanted picture and walk the GOP again.
        let pivot = if st.pin != i64::MIN { st.pin } else { pts };
        // Stepping back (a scrub dragged backwards), the frames behind the request are the next
        // ones asked for: those ahead of it go first, the window is not kept around it.
        let back = st.stepping_back() && keep_behind();
        // With the read-behind, the playhead of a scrub back is its earliest request, not the
        // last one (the host renders frames after the playhead meanwhile, and each of those
        // stored pushed out a picture just decoded behind it): what is after the playhead goes
        // first, the farthest first, the picture being stored last. Only while the scrub still
        // goes back: once it turns forward or rests, the frames after the playhead are the ones
        // asked for (a scrub going back and forth showed a quarter fewer pictures otherwise).
        let scrub = self.read_behind && st.going_back() && (st.behind.waiting > 0 || st.behind.low_at.is_some_and(|t| t.elapsed() < BEHIND_FRESH));
        let pivot = if scrub { st.behind.low } else { pivot };
        while st.bytes > budget && st.frames.len() > 1 {
            let (Some(&first), Some(&last)) = (st.frames.keys().next(), st.frames.keys().next_back()) else { break };
            let ahead = if scrub {
                st.frames.range((std::ops::Bound::Excluded(pivot), std::ops::Bound::Unbounded)).rev().map(|(&k, _)| k).find(|&k| k != pts)
            } else {
                None
            };
            // Playing: the pictures behind the requests were shown or passed, and those ahead are
            // the decode-ahead's, about to be asked for, so a picture ahead goes only when it is
            // four times further from the request than the earliest one behind (a loop's
            // jump back leaves the end of the range far ahead).
            let mut victim = match ahead {
                Some(k) => k,
                None if playing && !back => {
                    if pivot.saturating_sub(first) >= last.saturating_sub(pivot) / 4 {
                        first
                    } else {
                        last
                    }
                }
                None if (back && last > pivot) || (!back && pivot - first <= last - pivot) => last,
                None => first,
            };
            if victim == pivot || victim == pts {
                victim = if victim == first { last } else { first };
                if victim == pivot || victim == pts {
                    // both ends are the request and the new decode: an interior frame goes,
                    // or a reordered batch would stay cached far above the budget
                    // (the ends are `pivot` and `pts`, so the interior frame farthest from `pivot` is the one next to the other end)
                    let mut interior = st.frames.range((std::ops::Bound::Excluded(first), std::ops::Bound::Excluded(last)));
                    let k = if pivot == first { interior.next_back() } else { interior.next() };
                    if let Some((&k, _)) = k {
                        victim = k;
                    } else if pts != pivot {
                        // only the request and the new decode remain: the new decode goes, the request stays
                        victim = pts;
                    } else {
                        break;
                    }
                }
            }
            if let Some(v) = st.frames.remove(&victim) {
                st.drafts.remove(&victim);
                st.raw.remove(&victim);
                st.bytes -= v.byte_size();
                EVICTED.fetch_add(1, Ordering::Relaxed);
                // its planes serve the next decoded pictures instead of going back to the allocator
                filmcraft_frame::pool::recycle(v);
            }
        }
        let pool = &self.shared.pool;
        if st.bytes >= before {
            pool.bytes.fetch_add(st.bytes - before, Ordering::Relaxed);
        } else {
            pool.bytes.fetch_sub(before - st.bytes, Ordering::Relaxed);
        }
        pool.trim_frames(&self.shared);
        f
    }

    /// Store decoder output (in presentation order) and advance `out_max`. Returns the stored
    /// frame nearest at or before `want_pts`, which the caller keeps even when the cache evicts it.
    fn store_output(&self, st: &mut State, out: Vec<crate::video::DecodedFrame>, want_pts: i64) -> Option<Taken> {
        count_frames(&out);
        let mut nearest: Option<Taken> = None;
        for d in out {
            st.out_max = st.out_max.max(d.pts);
            let pts = d.pts;
            let t = self.store(st, pts, d.frame, d.draft);
            if pts <= want_pts && nearest.as_ref().is_none_or(|n| pts > n.pts) {
                nearest = Some(t);
            }
        }
        nearest
    }

    /// The frame presented at `target` (track units, clamped to the stream).
    ///
    /// Decoders may run slices on rayon, and a rayon thread waiting inside a decode can pick up
    /// another render job that asks this same source for a frame — on the thread that holds this
    /// cache's lock. Such a nested request must not lock again (deadlock): it decodes the frame
    /// with a private decoder instead ([`Self::private_frame`]).
    pub fn frame(&self, s: &dyn VideoSamples, target: i64) -> crate::Result<Arc<VideoFrame>> {
        self.frame_late(s, target, None)
    }

    /// [`Self::frame`] while catching up: frames shown before `late_before` (track units) are
    /// late. Non-reference samples of late frames are left out on the way to the wanted frame
    /// (no other picture depends on them, so the wanted frame decodes exactly as it would
    /// otherwise; a later request for a skipped frame re-seeks).
    ///
    /// Inside [`filmcraft_media::cancel::with_draft`]`(true, …)` the decoder runs in draft mode
    /// ([`VideoDecoder::set_draft`]); its draft frames are cached for draft requests only, and an
    /// exact request for one re-decodes it.
    pub fn frame_late(&self, s: &dyn VideoSamples, target: i64, late_before: Option<i64>) -> crate::Result<Arc<VideoFrame>> {
        let r = self.frame_late_locked(s, target, late_before).map(|t| self.finished(t));
        if r.is_ok() {
            self.read_behind(s, target);
        }
        self.after_request();
        r
    }

    /// Run once a request is answered, outside the cache's lock (see `release_background`). A
    /// thumbnail leaves the decoders of earlier thumbnails no reason to stay: each costs hundreds
    /// of MB at 4K.
    fn after_request(&self) {
        if filmcraft_media::cancel::background() {
            drop(self.shared.pool.release_background(&self.shared));
        }
    }

    /// [`Self::frame_late`] leaving the display rotation to the caller: the frame comes with the
    /// clockwise quarter turns still to apply (0 when it is already upright). The GPU compositor
    /// folds them into the layer's placement for free, where turning a 4K frame on the CPU at
    /// every frame of playback is too slow (#3467).
    pub fn frame_late_unturned(&self, s: &dyn VideoSamples, target: i64, late_before: Option<i64>) -> crate::Result<(Arc<VideoFrame>, u8)> {
        let r = self.frame_late_locked(s, target, late_before).map(|t| {
            // shortcut: a clean aperture is still cut and turned on the CPU; rare outside camera files
            if !t.raw || self.crop.is_some() { (self.finished(t), 0) } else { (t.frame, self.rotation) }
        });
        if r.is_ok() {
            self.read_behind(s, target);
        }
        self.after_request();
        r
    }

    /// The cached or decoded frame for [`Self::frame_late`] and [`Self::frame_late_unturned`], raw
    /// when it still waits for [`Self::finish`]. The cache's lock is released when this returns.
    fn frame_late_locked(&self, s: &dyn VideoSamples, target: i64, late_before: Option<i64>) -> crate::Result<Taken> {
        let n = s.count();
        let i = s.sample_at(target.max(0)).or_else(|| (n > 0).then(|| n - 1)).ok_or_else(|| CodecError::Decode("empty track".into()))?;
        let want_pts = s.pts(i);
        let me = self as *const Self as usize;
        if DecodingGuard::active(me) {
            return Ok(Taken { pts: want_pts, frame: self.private_frame(s, i, want_pts, n)?, raw: false });
        }
        let draft = filmcraft_media::cancel::draft();
        // Idle caches' decoders released below. Declared before the lock guard, so it is dropped
        // after the guard on every return path: dropping a decoder can block (a hardware session
        // waits for its frames in flight) and must not hold this cache's lock.
        let mut released: Vec<Box<dyn VideoDecoder>> = Vec::new();
        let mut st = self.shared.state.lock().unwrap_or_else(PoisonError::into_inner);
        let _decoding = DecodingGuard::enter(me);
        st.last_used = Instant::now();
        st.pin = want_pts;
        let last = std::mem::replace(&mut st.last_i, i);
        st.prev_prev_i = std::mem::replace(&mut st.prev_i, last);
        let background = filmcraft_media::cancel::background();
        if !background {
            let b = &mut st.behind;
            match b.low_at.map(|t| t.elapsed()).filter(|e| *e < BEHIND_GAP) {
                None => {
                    (b.top_i, b.low_i, b.low, b.lows, b.low_at) = (i, i, want_pts, 0, Some(Instant::now()));
                    (b.speed, b.sweep, b.mark_i, b.mark_at) = (0.0, false, i, Some(Instant::now()));
                }
                Some(_) if want_pts < b.low => {
                    (b.low_i, b.low, b.lows, b.low_at) = (i, want_pts, b.lows + 1, Some(Instant::now()));
                    if b.lows == 1 {
                        // (measured from the first step back: the request before it may be one
                        // of the host's, away from the playhead)
                        (b.mark_i, b.mark_at) = (i, Some(Instant::now()));
                    }
                    let since = b.mark_at.map_or(Duration::ZERO, |t| t.elapsed());
                    if since >= Duration::from_millis(250) {
                        b.speed = b.mark_i.saturating_sub(i) as f64 / since.as_secs_f64();
                        b.sweep = self.read_behind && b.rate > 0.0 && b.speed > b.rate * if b.sweep { BEHIND_SWEEP.0 } else { BEHIND_SWEEP.1 };
                        if since >= Duration::from_millis(750) {
                            (b.mark_i, b.mark_at) = (i, Some(Instant::now()));
                        }
                    }
                }
                Some(_) => {}
            }
            if self.read_behind && st.behind.low == want_pts && st.going_back() {
                st.behind.at = Some(Instant::now());
                if st.behind.sweep {
                    // too fast for the worker: what it would decode would not be shown
                    st.behind.queue.clear();
                    for r in &mut st.behind.runs {
                        r.2 = true;
                    }
                }
            }
        }
        let playing = self.play_ahead && !background && !st.intra && self.host_playing();
        // A playing preview takes a draft picture too (a decoder that makes pictures lighter
        // while the host plays marks them so: the Pro Editor's FFmpeg decoder, 8-bit 4:2:0); a
        // paused frame gets the full one, decoded again.
        let take = draft || playing;
        // decoded ahead: a decoder that asks for it (see `VideoDecoder::decodes_ahead`)
        let ahead = playing && (st.ahead.running || st.decoder.as_ref().is_some_and(|d| d.decodes_ahead()));
        if ahead {
            st.ahead.last_req = Some(Instant::now());
        }
        if let Some(frame) = st.cached(want_pts, take).cloned() {
            HITS.fetch_add(1, Ordering::Relaxed);
            // a monitor asking for a frame of a thumbnail's clip makes its decoder one in use
            st.background &= background;
            if ahead {
                self.keep_ahead(&mut st, s, i, draft);
            }
            return Ok(Taken { pts: want_pts, frame, raw: st.raw.contains(&want_pts) });
        }
        MISSES.fetch_add(1, Ordering::Relaxed);
        // The decode-ahead has the decoder. A playing request for a picture it will reach waits
        // for it below; any other request needs the decoder back (a seek, the other draft mode,
        // a frame asked for with time to spare).
        // (further back is another use of the file, or a loop: a seek, below)
        if ahead && st.ahead.running && st.start <= i && i < st.next && st.next - i <= AHEAD_PASSED_BACK && want_pts <= st.out_max {
            if let Some(t) = Self::stand_in(&st, s, want_pts, take) {
                return Ok(t);
            }
            // passed by the decode-ahead (left out to catch up, or evicted): decoded apart, and
            // the decode-ahead goes on with the frames to come
            AHEAD_PASSED.fetch_add(1, Ordering::Relaxed);
            if ahead_trace() {
                eprintln!("ahead-trace {:p} passed {i} (at {})", Arc::as_ptr(&self.shared), st.next);
            }
            drop(st);
            return Ok(Taken { pts: want_pts, frame: self.private_frame(s, i, want_pts, s.count())?, raw: false });
        }
        if st.ahead.running && !(ahead && st.ahead.draft == draft && Self::reaches(&st, s, i, want_pts)) {
            if ahead {
                // A jump the decode-ahead cannot follow: a loop, or a second use of this file.
                // Back to where it was stopped for the last such jump is the second.
                if st.ahead.left.is_some_and(|p| p.abs_diff(i) <= AHEAD_PASSED_BACK + AHEAD_SAMPLES) {
                    st.ahead.jumped = Some(Instant::now());
                }
                st.ahead.left = Some(st.next);
            }
            st = self.stop_ahead(st);
        }
        // A scrub stepping back is served by the read-behind worker: it decodes the picture's
        // stretch whole on its own decoder (and goes on to the one before), where the requests'
        // decoder would hold this lock for the stretch and keep only the end of it.
        // ...unless the scrub is faster than the worker decodes (`BEHIND_SWEEP`): the request then
        // decodes its own picture, leaving out the pictures before it that nothing references.
        let sweeping = self.read_behind && !background && st.behind.sweep && st.behind.low == want_pts && st.going_back();
        let late_before = if sweeping { Some(want_pts) } else { late_before };
        if self.read_behind && !background && !sweeping && !st.intra && !st.behind.broken && st.behind.low == want_pts && st.going_back() {
            let key = decode_start(s, i);
            // (a picture near its sync sample is sooner decoded here: the worker's decoder
            // gives its first picture only after a dozen samples; its stretch is filled in after)
            if want_pts >= s.pts(key) && (i - key >= BEHIND_COVER_MIN || st.behind.covers(key, i)) {
                if !st.behind.covers(key, i) {
                    drop(st);
                    self.top_up(s, i, true);
                    st = self.shared.state.lock().unwrap_or_else(PoisonError::into_inner);
                }
                st.behind.waiting += 1;
                let got = loop {
                    if let Some(frame) = st.cached(want_pts, draft).cloned() {
                        break Some(Ok(Taken { pts: want_pts, frame, raw: st.raw.contains(&want_pts) }));
                    }
                    if !st.behind.covers(key, i) {
                        break None;
                    }
                    if filmcraft_media::cancel::cancelled() {
                        break Some(Err(CodecError::Cancelled));
                    }
                    st = self.shared.behind.wait_timeout(st, Duration::from_millis(5)).unwrap_or_else(PoisonError::into_inner).0;
                };
                st.behind.waiting = st.behind.waiting.saturating_sub(1);
                if let Some(got) = got {
                    st.background &= background || got.is_err();
                    return got;
                }
            }
        }
        if !background {
            st.background = false;
        } else if st.decoder.is_none() {
            st.background = true;
        }
        if !background && st.decoder.as_ref().is_some_and(|d| d.thread_limited()) {
            // made for a thumbnail (few threads): a monitor gets a full one
            released.extend(st.release_decoder(&self.shared.pool));
        }
        if st.decoder.is_none() && !st.ahead.running {
            let d = s.make_decoder()?;
            st.intra = d.intra_only();
            st.decoder = Some(d);
            st.next = usize::MAX;
            self.shared.pool.decoders.fetch_add(1, Ordering::Relaxed);
        }
        released.extend(self.shared.pool.trim_decoders(&self.shared));
        // Nothing cached: the work ahead (possibly a seek and a GOP of decoding) is only worth it
        // while someone still wants the frame.
        if filmcraft_media::cancel::cancelled() {
            return Err(CodecError::Cancelled);
        }
        if st.intra {
            return self.intra_frame(st, s, i, want_pts);
        }
        if playing && (st.ahead.running || st.decoder.as_ref().is_some_and(|d| d.decodes_ahead())) {
            st.ahead.last_req = Some(Instant::now());
            st = match self.take_from_ahead(st, s, i, want_pts, (draft, take)) {
                Ok(t) => return t,
                Err(st) => st,
            };
        }
        // with the lock held: see `isolated`
        let st = &mut *st;
        isolated(|| self.decode_until(st, s, i, want_pts, late_before, (draft, take)))
    }

    /// A playing request served from the cache: the decode-ahead keeps going past its frame, or
    /// starts when the decoder is already on its way there.
    fn keep_ahead(&self, st: &mut State, s: &dyn VideoSamples, i: usize, draft: bool) {
        if !st.ahead.running && st.decoder.is_some() && Self::near(st, s, i) && !Self::thrashing(st) {
            // Stop trims around the last request. If the end of the output was
            // evicted, resuming at next would strand those pictures behind the
            // worker, paying a private GOP walk for each. Refill once while the
            // cached prefix still serves playback. Compare output PTS, not the
            // input cursor: pictures still in flight need no restart.
            if st.pin < st.out_max && !st.frames.contains_key(&st.out_max) {
                if ahead_trace() {
                    eprintln!("ahead-trace {:p} refill at {i} (was {})", Arc::as_ptr(&self.shared), st.next);
                }
                if Self::seek(st, s, i).is_err() {
                    return; // speculative, the cached hit is still good
                }
            }
            self.start_ahead(st, draft);
        }
        if st.ahead.running {
            self.queue_ahead(st, s, i);
        }
    }

    /// A playing request that missed the cache: the decode-ahead (started here, from where the
    /// frame's run starts or the decoder already is) makes its picture. `Err` hands the lock
    /// back, with the decoder, when it did not: the request decodes the frame itself. `draft`:
    /// the decoder's mode, and whether a draft picture serves.
    fn take_from_ahead<'a>(
        &self,
        st: MutexGuard<'a, State>,
        s: &dyn VideoSamples,
        i: usize,
        want_pts: i64,
        (draft, take): (bool, bool),
    ) -> Result<crate::Result<Taken>, MutexGuard<'a, State>> {
        let mut st = st;
        if !st.ahead.running && Self::thrashing(&st) {
            return Err(st);
        }
        if !st.ahead.running {
            if !Self::continues(&st, s, i, want_pts)
                && let Err(e) = Self::seek(&mut st, s, i)
            {
                return Ok(Err(e));
            }
            if st.decoder.is_some() {
                self.start_ahead(&mut st, draft);
            }
        }
        if !st.ahead.running {
            return Err(st);
        }
        self.queue_ahead(&mut st, s, i);
        // (`Err`: the decode-ahead stopped first, or passed the picture: decoded here, as before)
        let mut st = match self.await_ahead(st, (want_pts, Self::stand_in_from(s, want_pts)), take) {
            Ok(t) => return Ok(t),
            Err(st) => st,
        };
        if st.ahead.running {
            st = self.stop_ahead(st);
        }
        if st.decoder.is_none() {
            match s.make_decoder() {
                Ok(d) => {
                    st.intra = d.intra_only();
                    st.decoder = Some(d);
                    st.next = usize::MAX;
                    self.shared.pool.decoders.fetch_add(1, Ordering::Relaxed);
                }
                Err(e) => return Ok(Err(e)),
            }
        }
        Err(st)
    }

    /// Whether the host plays a preview ([`set_host_playing`]).
    fn host_playing(&self) -> bool {
        #[cfg(test)]
        if let Some(p) = &self.test_playing {
            return p.load(Ordering::Relaxed);
        }
        host_playing()
    }

    /// Whether the host has been playing this clip lately: the cache keeps [`PLAY_FRAMES`] then,
    /// and evicts what is behind the requests first.
    fn playing_lately(&self, st: &State) -> bool {
        self.play_ahead && st.ahead.last_req.is_some_and(|t| t.elapsed() < AHEAD_IDLE * 4)
    }

    /// Whether the running decoder, continuing from where it is, produces the picture of sample
    /// `i` (`want_pts`): it is positioned in the same run before the sample (or within
    /// [`CONTINUE_THROUGH`] of its run), or has been fed it and not yet output it.
    fn continues(st: &State, s: &dyn VideoSamples, i: usize, want_pts: i64) -> bool {
        let n = s.count();
        let key = decode_start(s, i);
        let running = st.next != usize::MAX && st.next <= n && st.start <= key;
        let near = st.next <= key && key - st.next <= CONTINUE_THROUGH;
        running && (st.next > key || near) && (i >= st.next || (st.start <= i && want_pts > st.out_max))
    }

    /// Whether the decode-ahead, running or about to run from the decoder's position, produces
    /// the picture of sample `i` without a seek ([`Self::continues`], and not after its flush).
    fn reaches(st: &State, s: &dyn VideoSamples, i: usize, want_pts: i64) -> bool {
        !(st.ahead.running && st.ahead.end && st.ahead.queue.is_empty() && st.next >= s.count()) && Self::continues(st, s, i, want_pts)
    }

    /// Playing requests keep sending the decode-ahead elsewhere (see [`AHEAD_THRASH`]): the
    /// requests decode their own frames for now, as without it.
    fn thrashing(st: &State) -> bool {
        st.ahead.jumped.is_some_and(|t| t.elapsed() < AHEAD_THRASH)
    }

    /// Whether the decoder is positioned near sample `i`, a cached frame, in the same run or one
    /// it would continue into, and not so far ahead that its pictures would not be kept: worth
    /// decoding ahead from where it is.
    fn near(st: &State, s: &dyn VideoSamples, i: usize) -> bool {
        let key = decode_start(s, i);
        st.next != usize::MAX && st.next <= s.count() && st.start <= key && key <= st.next.saturating_add(CONTINUE_THROUGH) && st.next <= i + PLAY_FRAMES / 2
    }

    /// The earliest presentation time a stand-in for `want_pts` may have: [`AHEAD_STAND_IN_FRAMES`]
    /// frames of the clip's average duration before it.
    fn stand_in_from(s: &dyn VideoSamples, want_pts: i64) -> i64 {
        let n = s.count();
        let dur = if n > 1 { (s.pts(n - 1) - s.pts(0)).abs() / (n as i64 - 1) } else { 0 };
        want_pts - AHEAD_STAND_IN_FRAMES * dur.max(1)
    }

    /// Pro Editor (D-2026-12-13-falling-behind): a playing request for a picture the decode-ahead
    /// passed (left out by the thinning) gets the nearest cached picture before it, within
    /// [`AHEAD_STAND_IN_FRAMES`]: the clip shows a picture a frame or two old for that frame, as
    /// a player dropping frames does, instead of decoding it apart from its sync sample.
    fn stand_in(st: &State, s: &dyn VideoSamples, want_pts: i64, draft: bool) -> Option<Taken> {
        let t = st.at_or_before(want_pts, draft).filter(|t| t.pts >= Self::stand_in_from(s, want_pts) && t.pts < want_pts)?;
        AHEAD_STAND_INS.fetch_add(1, Ordering::Relaxed);
        Some(t)
    }

    /// Restart the decoder at the sync sample sample `i` decodes from.
    fn seek(st: &mut State, s: &dyn VideoSamples, i: usize) -> crate::Result<()> {
        SEEKS.fetch_add(1, Ordering::Relaxed);
        let key = random_access_at_or_before(s, decode_start(s, i), |data| st.decoder.as_ref().and_then(|d| d.is_random_access(data)))?;
        if let Some(d) = st.decoder.as_mut() {
            d.reset();
        }
        st.next = key;
        st.start = key;
        st.out_max = i64::MIN;
        Ok(())
    }

    /// Hand the decoder (positioned at `State::next`) to a decode-ahead worker thread.
    #[cfg(not(target_arch = "wasm32"))]
    fn start_ahead(&self, st: &mut State, draft: bool) {
        if st.ahead.running || st.next == usize::MAX {
            return;
        }
        let Some(mut d) = st.decoder.take() else { return };
        d.set_draft(draft);
        st.ahead = Ahead {
            running: true,
            stop: false,
            queue: Default::default(),
            queued_to: st.next,
            end: false,
            draft,
            furthest: 0,
            left: st.ahead.left,
            jumped: st.ahead.jumped,
            last_req: st.ahead.last_req,
            thin_owed: 0.0,
            since: Some(Instant::now()),
        };
        AHEAD_RUNS.fetch_add(1, Ordering::Relaxed);
        if ahead_trace() {
            eprintln!("ahead-trace {:p} start at {} draft {draft}", Arc::as_ptr(&self.shared), st.next);
        }
        let worker = AheadWorker { cache: self.handle(), decoder: Some(d), exited: false };
        // A thread of its own, as the read-behind's (see `top_up`). Not started: the closure is
        // dropped with the worker, which gives the decoder back.
        let _ = std::thread::Builder::new().name("decode-ahead".into()).spawn(move || worker.work());
    }

    #[cfg(target_arch = "wasm32")]
    fn start_ahead(&self, _st: &mut State, _draft: bool) {}

    /// Read the samples the decode-ahead is to feed, up to [`AHEAD_SAMPLES`] past sample `i`.
    fn queue_ahead(&self, st: &mut State, s: &dyn VideoSamples, i: usize) {
        st.ahead.furthest = st.ahead.furthest.max(i);
        let n = s.count();
        let to = i.saturating_add(AHEAD_SAMPLES + 1).min(n);
        let before = st.ahead.queued_to;
        while st.ahead.queued_to < to {
            let k = st.ahead.queued_to;
            let Ok(data) = s.read(k) else { break };
            st.ahead.queue.push_back((s.pts(k), data));
            st.ahead.queued_to += 1;
        }
        st.ahead.end = st.ahead.queued_to >= n;
        if st.ahead.queued_to != before {
            self.shared.ahead.notify_all();
        }
    }

    /// Wait for the decode-ahead to produce `want_pts`. `Err` hands the lock back when it stopped
    /// first (or never will produce it): the request decodes itself.
    fn await_ahead<'a>(&self, st: MutexGuard<'a, State>, (want_pts, min_pts): (i64, i64), draft: bool) -> Result<crate::Result<Taken>, MutexGuard<'a, State>> {
        let mut st = st;
        loop {
            if let Some(frame) = st.cached(want_pts, draft).cloned() {
                return Ok(Ok(Taken { pts: want_pts, frame, raw: st.raw.contains(&want_pts) }));
            }
            if !st.ahead.running {
                return Err(st);
            }
            // passed without being kept (pictures leave the decoder in presentation order, so it
            // was evicted, or left out): it will not come
            if want_pts <= st.out_max {
                // (left out by the thinning: the picture before it stands in)
                if let Some(t) = st.at_or_before(want_pts, draft).filter(|t| t.pts >= min_pts) {
                    AHEAD_STAND_INS.fetch_add(1, Ordering::Relaxed);
                    return Ok(Ok(t));
                }
                return Err(st);
            }
            if filmcraft_media::cancel::cancelled() {
                return Ok(Err(CodecError::Cancelled));
            }
            st = self.shared.ahead.wait_timeout(st, Duration::from_millis(10)).unwrap_or_else(PoisonError::into_inner).0;
        }
    }

    /// Ask the decode-ahead to give the decoder back, and wait until it has.
    fn stop_ahead<'a>(&self, st: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        let mut st = st;
        if ahead_trace() {
            eprintln!("ahead-trace {:p} stop asked at {} (playing {})", Arc::as_ptr(&self.shared), st.next, self.host_playing());
        }
        st.ahead.stop = true;
        self.shared.ahead.notify_all();
        while st.ahead.running {
            st = self.shared.ahead.wait_timeout(st, Duration::from_millis(10)).unwrap_or_else(PoisonError::into_inner).0;
        }
        st
    }

    /// Decode (the lock held) until the frame with `want_pts` (sample `i`) is cached; return it.
    /// `draft`: the decoder's mode, and whether a draft picture serves the request.
    fn decode_until(
        &self,
        st: &mut State,
        s: &dyn VideoSamples,
        i: usize,
        want_pts: i64,
        late_before: Option<i64>,
        (draft, take): (bool, bool),
    ) -> crate::Result<Taken> {
        let n = s.count();
        let mut key = decode_start(s, i);
        // Continue the running decoder when it has passed the wanted sample's sync sample and
        // either has not reached the sample yet or has been fed it without outputting it yet
        // (a frame-threaded decoder holds many pictures in flight). Otherwise the frame was
        // evicted or lies in another GOP: restart at the sync sample. A run that started after
        // `key` (at the random-access picture of a wanted leading picture) left the picture out.
        let running = st.next != usize::MAX && st.next <= n && st.start <= key;
        // Decoding on through a short stretch into the next GOP is cheaper than a restart, and
        // playback wants those frames anyway.
        let near = st.next <= key && key - st.next <= CONTINUE_THROUGH;
        let continuing = running && (st.next > key || near) && (i >= st.next || (st.start <= i && want_pts > st.out_max));
        if !continuing {
            if ahead_trace() {
                let at = |p: i64| (0..n).filter(|&k| s.pts(k) < p).count();
                eprintln!(
                    "seek-trace {self:p} want {i} (key {key}): decoder at {} from {}, shown to {}, {} kept {}..{}",
                    st.next as i64,
                    st.start as i64,
                    at(st.out_max),
                    st.frames.len(),
                    st.frames.keys().next().map_or(0, |&p| at(p)),
                    st.frames.keys().next_back().map_or(0, |&p| at(p)),
                );
            }
            SEEKS.fetch_add(1, Ordering::Relaxed);
            key = random_access_at_or_before(s, key, |data| st.decoder.as_ref().and_then(|d| d.is_random_access(data)))?;
            if let Some(d) = st.decoder.as_mut() {
                d.reset();
            }
            st.next = key;
            st.start = key;
            st.out_max = i64::MIN;
        }
        let limit = (i.max(st.next) + 64).min(n);
        let late = late_before.unwrap_or(i64::MIN).min(want_pts);
        // A scrub dragged backwards restarts at a sync sample for every group of pictures it
        // enters, and wants nothing after the wanted sample: the decoder is drained right after
        // it instead of being fed the pictures a hardware decoder holds back before it hands one
        // out (16 on Media Foundation, about 80 ms of every seek at 4K). Not for a jump or a
        // forward scrub: a drained run cannot go on, and Play or the next forward frame would
        // restart it from its sync sample (Play right after a click waited 0.6 s instead of 0.33).
        let drain_at = (!continuing && (st.stepping_back() || (st.behind.sweep && st.behind.low == want_pts)) && scrub_drain()).then_some(i);
        let Some(decoder) = st.decoder.as_mut() else {
            return Err(CodecError::Decode("no video decoder".into()));
        };
        decoder.set_draft(draft);
        // what this decode produced, kept apart from the cache: eviction may drop the only eligible fallback
        let mut mine: Option<Taken> = None;
        let keep = |mine: &mut Option<Taken>, t: Option<Taken>| {
            if let Some(t) = t
                && mine.as_ref().is_none_or(|m| t.pts > m.pts)
            {
                *mine = Some(t);
            }
        };
        while st.next < limit {
            if filmcraft_media::cancel::cancelled() {
                // The decoder state stays consistent (`next`, `out_max`): a later request continues.
                return Err(CodecError::Cancelled);
            }
            let k = st.next;
            let data = s.read(k)?;
            if k != i && s.pts(k) < late && st.decoder.as_ref().is_some_and(|d| d.is_disposable(&data)) {
                st.next += 1;
                SKIPPED.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let Some(decoder) = st.decoder.as_mut() else {
                return Err(CodecError::Decode("no video decoder".into()));
            };
            let out = timed(|| decoder.decode(&data, s.pts(k)))?;
            st.next += 1;
            DECODED.fetch_add(1, Ordering::Relaxed);
            keep(&mut mine, self.store_output(st, out, want_pts));
            if st.cached(want_pts, take).is_some() {
                break;
            }
            if drain_at == Some(k) {
                DRAINS.fetch_add(1, Ordering::Relaxed);
                break;
            }
        }
        if st.cached(want_pts, take).is_none() {
            let out = st.decoder.as_mut().map(|d| timed(|| d.flush())).unwrap_or_default();
            keep(&mut mine, self.store_output(st, out, want_pts));
            st.next = usize::MAX;
        }
        // nearest decoded frame at or before the wanted pts (robust to decoder pts quirks); a closer
        // frame of this decode beats an older cached one, and covers the cache having evicted it
        match (st.at_or_before(want_pts, take), mine) {
            (Some(c), Some(m)) if m.pts > c.pts => Ok(m),
            (Some(c), _) => Ok(c),
            (None, Some(m)) => Ok(m),
            (None, None) => Err(CodecError::Decode("frame not produced".into())),
        }
    }

    /// Another handle on this cache, for the read-behind worker's thread.
    fn handle(&self) -> GopCache {
        GopCache {
            shared: self.shared.clone(),
            explicit_color: self.explicit_color,
            rotation: self.rotation,
            crop: self.crop,
            budget: self.budget,
            read_behind: self.read_behind,
            play_ahead: self.play_ahead,
            #[cfg(test)]
            test_playing: self.test_playing.clone(),
        }
    }

    /// Read-behind (Pro Editor layer): while requests step back (a scrub dragged backwards), a
    /// worker thread with a second decoder decodes the stretches behind the playhead, so the
    /// steps back find their pictures cached.
    ///
    /// A picture can only be decoded forward from its sync sample, so stepping back through a
    /// stretch re-decoded it from its start for step after step, and entering the stretch before
    /// restarted the decoder there, with the scrub waiting each time (2 to 6 pictures a second on
    /// 4K camera footage, against 20 to 50 dragging forward). This is what players do to play in
    /// reverse: decode a whole stretch forward, show it backwards from memory, and decode the one
    /// before in the meantime. What is wanted, nearest the playhead first ([`Self::behind_plan`]):
    ///
    /// - the request's own stretch, from its sync sample up to the request, when pictures shown
    ///   within [`BEHIND_LOOK`] before the request are not cached;
    /// - the stretches before it, whole, as far back as the budget holds them
    ///   ([`Self::behind_budget`]), and the nearest of them anyway once the request is within
    ///   [`BEHIND_LOOK`] of its sync sample.
    ///
    /// The samples are read here (the sample table is the caller's, borrowed) and queued; the
    /// worker owns all it needs. It never holds the cache's lock while decoding, only to store
    /// pictures, so requests are served from the cache meanwhile, and a request that misses
    /// waits for the worker rather than restart the requests' decoder (`frame_late_locked`). A
    /// stretch longer than [`BEHIND_MAX_SAMPLES`] is left to the requests, as before.
    #[cfg(not(target_arch = "wasm32"))]
    fn read_behind(&self, s: &dyn VideoSamples, target: i64) {
        // (a nested request runs on the thread that holds the lock: see `frame`)
        if !self.read_behind || filmcraft_media::cancel::background() || DecodingGuard::active(self as *const Self as usize) {
            return;
        }
        let n = s.count();
        if let Some(i) = s.sample_at(target.max(0)).or_else(|| (n > 0).then(|| n - 1)) {
            self.top_up(s, i, false);
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn read_behind(&self, _s: &dyn VideoSamples, _target: i64) {}

    #[cfg(target_arch = "wasm32")]
    fn top_up(&self, _s: &dyn VideoSamples, _i: usize, _cover: bool) {}

    /// Queue the stretches a request stepping back at sample `i` wants decoded behind it, drop
    /// those the scrub has left, and start the worker (see [`Self::read_behind`]). `cover`: the
    /// request is waiting for its own picture, which the worker is to decode first. Called
    /// without the cache's lock.
    #[cfg(not(target_arch = "wasm32"))]
    fn top_up(&self, s: &dyn VideoSamples, i: usize, cover: bool) {
        let mut st = self.shared.state.lock().unwrap_or_else(PoisonError::into_inner);
        // (only the playhead's own requests: see `going_back`)
        if st.intra || st.behind.broken || st.behind.sweep || st.behind.low != s.pts(i) || !st.going_back() {
            return;
        }
        let wanted = self.behind_plan(&mut st, s, i, cover);
        // (a stretch that starts at the same sample and reaches as far serves as well)
        let serves = |a: usize, b: usize| wanted.iter().any(|&(wa, wb)| wa == a && wb <= b);
        st.behind.queue.retain(|q| serves(q.start, q.end));
        for r in &mut st.behind.runs {
            r.2 |= !serves(r.0, r.1);
        }
        let have = |st: &State, a: usize, b: usize| {
            st.behind.runs.iter().any(|&(ra, rb, stop)| ra == a && rb >= b && !stop)
                || st.behind.queue.iter().any(|q| q.start == a && q.end >= b)
                || st.behind.done == Some((a, b))
        };
        let missing: Vec<(usize, usize)> = wanted.iter().copied().filter(|&(a, b)| !have(&st, a, b)).collect();
        if missing.is_empty() {
            return;
        }
        drop(st);
        // off the lock: read the samples
        let mut read = Vec::new();
        let mut bytes = 0usize;
        'stretches: for &(start, end) in &missing {
            let mut samples = Vec::with_capacity(end - start);
            for k in start..end {
                if s.sample_size(k).is_some_and(|z| z > (BEHIND_MAX_BYTES - bytes.min(BEHIND_MAX_BYTES)) as u64) {
                    break 'stretches;
                }
                let Ok(data) = s.read(k) else { break 'stretches };
                bytes = bytes.saturating_add(data.len());
                if bytes > BEHIND_MAX_BYTES {
                    break 'stretches;
                }
                samples.push((s.pts(k), data));
            }
            read.push(Stretch { start, end, samples });
        }
        let mut st = self.shared.state.lock().unwrap_or_else(PoisonError::into_inner);
        for q in read {
            if !have(&st, q.start, q.end) {
                st.behind.queue.retain(|o| o.start != q.start);
                st.behind.queue.push_back(q);
            }
        }
        st.behind.queue.make_contiguous().sort_by_key(|q| std::cmp::Reverse(q.start));
        // (workers waiting for more)
        self.shared.behind.notify_all();
        // A worker for each stretch no waiting worker will take, each with a decoder made here
        // (the sample table makes them), off the lock.
        while st.behind.queue.len() > st.behind.idle && st.behind.workers < BEHIND_WORKERS {
            st.behind.workers += 1;
            st.behind.idle += 1;
            drop(st);
            // (dropped without having worked, it gives its place back and, the last one, empties the queue)
            let worker = BehindWorker { cache: self.handle(), decoder: s.make_decoder().ok(), run: None, exited: false };
            if worker.decoder.is_none() {
                return;
            }
            BEHIND_RUNS.fetch_add(1, Ordering::Relaxed);
            // A thread of its own, never the decode pool's: a pool thread waiting inside another
            // request's decoding could pick the work up and block on this cache's lock, which
            // that request's thread holds while it waits for that very decoding (see `isolated`).
            // (Not started: the closure is dropped, and the worker with it.)
            if std::thread::Builder::new().name("decode-behind".into()).spawn(move || worker.work()).is_err() {
                return;
            }
            st = self.shared.state.lock().unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// The stretches `[start, end)` a request stepping back at sample `i` wants decoded behind
    /// it, nearest first (see [`Self::read_behind`]). Notes their size for the budget.
    #[cfg(not(target_arch = "wasm32"))]
    fn behind_plan(&self, st: &mut State, s: &dyn VideoSamples, i: usize, cover: bool) -> Vec<(usize, usize)> {
        let n = s.count();
        let want_pts = s.pts(i);
        let key = decode_start(s, i);
        let before = (key > 0).then(|| decode_start(s, key - 1));
        st.behind.span = (i - key + 1).max(before.map_or(0, |b| key - b)).min(BEHIND_MAX_SAMPLES);
        let frame_bytes = st.frames.values().next().map_or(0, |f| f.byte_size()).max(1);
        let room = self.cache_budget(frame_bytes).max(self.behind_budget(st, frame_bytes)) / frame_bytes;
        // no further behind than half of what the cache will hold: the rest would be evicted
        // again and looked for again
        let look = BEHIND_LOOK.min(room / 2).max(1);
        let cached = |k: usize| st.cached(s.pts(k), false).is_some();
        let mut wanted = Vec::new();
        // the request's own stretch: its pictures shown before the request (and the request's)
        let (mut end, mut hole) = (cover.then_some(i + 1), cover);
        for k in key.max(i.saturating_sub(look))..(i + 1 + BEHIND_REORDER).min(n) {
            if s.pts(k) < want_pts && s.pts(k) >= s.pts(key) && (k <= i || decode_start(s, k) == key) {
                end = Some(end.map_or(k + 1, |e: usize| e.max(k + 1)));
                hole |= !cached(k);
            }
        }
        if let Some(e) = end.filter(|e| hole && e - key <= BEHIND_MAX_SAMPLES) {
            wanted.push((key, e));
        }
        // the stretches before it, while they fit; the nearest also when the request is about
        // to step into it
        let mut b = key;
        for depth in 0..BEHIND_DEPTH {
            if b == 0 {
                break;
            }
            let a = decode_start(s, b - 1);
            if a >= b || !(2..=BEHIND_MAX_SAMPLES).contains(&(b - a)) || !(i + 1 - a <= room || (depth == 0 && i - key < look)) {
                break;
            }
            // With the leading pictures of the group after it (an open group: stored after its
            // sync sample `b`, shown before it and predicted from this stretch), which take the
            // sync sample too.
            let leads = (b + 1..(b + 1 + BEHIND_REORDER).min(n)).take_while(|&k| s.pts(k) < s.pts(b)).count();
            let end = if leads > 0 { b + 1 + leads } else { b };
            if (a.max(end.saturating_sub(look))..end).any(|k| s.pts(k) >= s.pts(a) && !cached(k)) {
                wanted.push((a, end));
            }
            b = a;
        }
        wanted
    }

    /// A nested request (see [`Self::frame`]): decode from the sync sample with a fresh decoder,
    /// without touching the shared state.
    fn private_frame(&self, s: &dyn VideoSamples, i: usize, want_pts: i64, n: usize) -> crate::Result<Arc<VideoFrame>> {
        let mut d = s.make_decoder()?;
        let mut next = usize::MAX;
        let out = Self::decode_to(s, d.as_mut(), &mut next, i, want_pts, n)?;
        let f = out
            .into_iter()
            .filter(|p| p.pts <= want_pts)
            .max_by_key(|p| p.pts)
            .map(|p| p.frame)
            .ok_or_else(|| CodecError::Decode("frame not produced".into()))?;
        Ok(Arc::new(self.finish(f)))
    }

    /// Decode with `d` (positioned at `next`) until the picture with `want_pts` (sample `i`) comes out.
    fn decode_to(
        s: &dyn VideoSamples,
        d: &mut dyn VideoDecoder,
        next: &mut usize,
        i: usize,
        want_pts: i64,
        n: usize,
    ) -> crate::Result<Vec<crate::video::DecodedFrame>> {
        let mut key = decode_start(s, i);
        // Continue the running decoder when the wanted sample is ahead within this GOP run.
        let continuing = *next != usize::MAX && *next > key && *next <= i + 16 && *next <= n;
        if !continuing {
            key = random_access_at_or_before(s, key, |data| d.is_random_access(data))?;
            d.reset();
            *next = key;
        }
        let limit = (i + 64).min(n);
        let mut out = Vec::new();
        let mut found = false;
        while *next < limit {
            let k = *next;
            let data = s.read(k)?;
            let pics = timed(|| d.decode(&data, s.pts(k)))?;
            count_frames(&pics);
            *next += 1;
            found |= pics.iter().any(|p| p.pts == want_pts);
            out.extend(pics);
            if found {
                break;
            }
        }
        if !found {
            let pics = timed(|| d.flush());
            count_frames(&pics);
            out.extend(pics);
            *next = usize::MAX;
        }
        Ok(out)
    }

    /// Intra-only streams: decode the one sample outside the lock, so several frame workers
    /// decode different frames of the same source at once.
    fn intra_frame(&self, st: std::sync::MutexGuard<'_, State>, s: &dyn VideoSamples, i: usize, want_pts: i64) -> crate::Result<Taken> {
        let mut st = st;
        let spare = st.spare.pop();
        drop(st);
        let mut dec = match spare {
            Some(d) => d,
            None => s.make_decoder()?,
        };
        let res = s.read(i).and_then(|data| {
            DECODED.fetch_add(1, Ordering::Relaxed);
            timed(|| dec.decode(&data, want_pts))
        });
        let res = res.inspect(|out| count_frames(out));
        let mut st = self.shared.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.spare.len() < 16 {
            st.spare.push(dec);
        }
        // cached raw: the request that takes a frame crops and turns it off the lock, or leaves
        // the turn to the GPU (`frame_late_unturned`)
        // what this decode produced, kept apart from the cache: a concurrent request can move the pin and
        // have the cache evict this frame before it is read back
        let mut mine: Option<Taken> = None;
        for d in res? {
            let t = self.store(&mut st, d.pts, d.frame, d.draft);
            if d.pts <= want_pts && mine.as_ref().is_none_or(|m| d.pts > m.pts) {
                mine = Some(t);
            }
        }
        match (st.at_or_before(want_pts, true), mine) {
            // a closer frame of this decode beats an older cached one
            (Some(c), Some(m)) if m.pts > c.pts => Ok(m),
            (Some(c), _) => Ok(c),
            (None, Some(m)) => Ok(m),
            (None, None) => Err(CodecError::Decode("frame not produced".into())),
        }
    }
}

/// A read-behind worker (see [`GopCache::read_behind`]): decodes queued stretches on a decoder of
/// its own, one after the other, and ends once the scrub back is over.
#[cfg(not(target_arch = "wasm32"))]
struct BehindWorker {
    cache: GopCache,
    decoder: Option<Box<dyn VideoDecoder>>,
    /// The stretch it is decoding.
    run: Option<(usize, usize)>,
    /// Ended in order: the cache no longer counts it.
    exited: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl BehindWorker {
    fn work(mut self) {
        let Some(mut d) = self.decoder.take() else { return };
        if d.intra_only() {
            // (every picture decodes alone: the requests do that in parallel already)
            self.cache.shared.state.lock().unwrap_or_else(PoisonError::into_inner).behind.broken = true;
            return;
        }
        // whole stretches with nobody waiting on the first picture: throughput over hold-back
        d.set_bulk(true);
        d.set_draft(false);
        let mut warm = false;
        loop {
            let mut st = self.cache.shared.state.lock().unwrap_or_else(PoisonError::into_inner);
            let stretch = loop {
                // The scrub has stopped going back, or turned (no request further back for a
                // while, none waiting): what is queued is not decoded, it would only take the
                // decoder's time from the frames asked for now.
                if st.behind.waiting == 0 && !st.behind.low_at.is_some_and(|t| t.elapsed() < BEHIND_FRESH) {
                    st.behind.queue.clear();
                }
                if let Some(q) = st.behind.queue.pop_front() {
                    st.behind.idle = st.behind.idle.saturating_sub(1);
                    st.behind.runs.push((q.start, q.end, false));
                    self.run = Some((q.start, q.end));
                    break q;
                }
                if !st.behind.at.is_some_and(|t| t.elapsed() < BEHIND_LINGER) {
                    // The scrub back is over: this decoder goes, and with the last worker the
                    // cache goes back within its ordinary budget. Under the lock stretches are
                    // queued under, so none is left without a worker.
                    st.behind.idle = st.behind.idle.saturating_sub(1);
                    st.behind.workers = st.behind.workers.saturating_sub(1);
                    self.exited = true;
                    if st.behind.workers == 0 {
                        st.behind.at = None;
                        self.cache.trim(&mut st);
                    }
                    drop(st);
                    // (off the lock: dropping a decoder can block)
                    drop(d);
                    return;
                }
                // (told when stretches are queued)
                st = self.cache.shared.behind.wait_timeout(st, Duration::from_millis(50)).unwrap_or_else(PoisonError::into_inner).0;
            };
            drop(st);
            let healthy = self.decode(d.as_mut(), &stretch, warm);
            warm = true;
            self.run = None;
            if !healthy {
                // the decoder failed: this worker goes (see `drop`)
                self.run = Some((usize::MAX, usize::MAX));
                return;
            }
            self.cache.shared.state.lock().unwrap_or_else(PoisonError::into_inner).behind.idle += 1;
        }
    }

    /// Decode one stretch into the cache. False when the decoder failed.
    fn decode(&self, d: &mut dyn VideoDecoder, q: &Stretch, warm: bool) -> bool {
        let shared = &self.cache.shared;
        let t_run = Instant::now();
        let first_pts = q.samples.first().map_or(i64::MIN, |(pts, _)| *pts);
        let mut out_pts = std::collections::BTreeSet::new();
        let mut pending = Vec::new();
        let (mut healthy, mut fed) = (true, 0);
        // (a sync flag the codec cannot start from: left to the requests, which search back)
        let startable = q.samples.first().is_some_and(|(_, data)| d.is_random_access(data) != Some(false));
        if startable {
            d.reset();
            for (pts, data) in &q.samples {
                // on the decode pool, like the requests' decoding: a decoder's own rayon work
                // must not run where render jobs wait for this cache
                match isolated(|| timed(|| d.decode(data, *pts))) {
                    Ok(out) => {
                        DECODED.fetch_add(1, Ordering::Relaxed);
                        fed += 1;
                        count_frames(&out);
                        pending.extend(out);
                    }
                    Err(_) => {
                        healthy = false;
                        break;
                    }
                }
                // Stored as they come, unless a request holds the lock (it is decoding, for as
                // long as its stretch takes): then they wait here and the decoder carries on.
                if let Some(mut st) = try_state(shared) {
                    let stop = st.behind.runs.iter().any(|&(a, b, stop)| (a, b) == (q.start, q.end) && stop);
                    self.keep(&mut st, &mut pending, first_pts, &mut out_pts);
                    drop(st);
                    shared.behind.notify_all();
                    if stop {
                        break;
                    }
                }
            }
            if healthy {
                // (also when stopped: the decoder is left empty for the next stretch)
                let out = isolated(|| Ok(timed(|| d.flush()))).unwrap_or_default();
                count_frames(&out);
                pending.extend(out);
            }
        }
        let mut st = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
        self.keep(&mut st, &mut pending, first_pts, &mut out_pts);
        // (whole stretches only, and not a decoder's first, which includes its start)
        if healthy && warm && fed == q.samples.len() && fed >= 2 * BEHIND_COVER_MIN {
            let rate = fed as f64 / t_run.elapsed().as_secs_f64().max(1e-3);
            st.behind.rate = if st.behind.rate > 0.0 { (st.behind.rate + rate) / 2.0 } else { rate };
        }
        if fed == q.samples.len() || !startable {
            st.behind.done = Some((q.start, q.end));
            // (pictures stamped otherwise than their samples: stretches would never look complete)
            st.behind.broken |= startable && q.samples.iter().any(|(pts, _)| *pts >= first_pts && !out_pts.contains(pts));
        }
        st.behind.runs.retain(|&(a, b, _)| (a, b) != (q.start, q.end));
        drop(st);
        shared.behind.notify_all();
        healthy
    }

    /// Cache the pictures decoded so far.
    fn keep(&self, st: &mut State, pending: &mut Vec<crate::video::DecodedFrame>, first_pts: i64, out_pts: &mut std::collections::BTreeSet<i64>) {
        for p in pending.drain(..) {
            out_pts.insert(p.pts);
            // Not the leading pictures of an open group (shown before the first sample's picture
            // and decoded here without the pictures they are predicted from), and not over a
            // picture a request decoded meanwhile (requests may hold it).
            if p.pts < first_pts || st.cached(p.pts, false).is_some() {
                filmcraft_frame::pool::recycle(Arc::new(p.frame));
                continue;
            }
            self.cache.store(st, p.pts, p.frame, p.draft);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for BehindWorker {
    fn drop(&mut self) {
        if self.exited {
            return;
        }
        // never started, a decoder that failed, or a panic: the cache stops counting it, and
        // with no worker left the requests waiting on the queue go on by themselves
        let mut st = self.cache.shared.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.behind.workers = st.behind.workers.saturating_sub(1);
        match self.run {
            Some(run) => st.behind.runs.retain(|&(a, b, _)| (a, b) != run),
            None => st.behind.idle = st.behind.idle.saturating_sub(1),
        }
        let queue = if st.behind.workers == 0 { std::mem::take(&mut st.behind.queue) } else { Default::default() };
        drop(st);
        self.cache.shared.behind.notify_all();
        drop(queue);
    }
}

/// The decode-ahead of a playing clip (see [`GopCache::play_ahead`]): feeds the requests' decoder
/// the samples queued for it, one by one, with the cache's lock released while each decodes, and
/// gives the decoder back when asked, when playing stops or leaves the clip, or when it fails.
#[cfg(not(target_arch = "wasm32"))]
struct AheadWorker {
    cache: GopCache,
    decoder: Option<Box<dyn VideoDecoder>>,
    /// Ended in order (the decoder given back or dropped): the cache no longer counts it, and
    /// another run may have started since.
    exited: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl AheadWorker {
    fn work(mut self) {
        let Some(mut d) = self.decoder.take() else { return };
        let shared = self.cache.shared.clone();
        loop {
            let mut st = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
            let sample = loop {
                let idle = !st.ahead.last_req.is_some_and(|t| t.elapsed() < AHEAD_IDLE);
                if st.ahead.stop || idle || !self.cache.host_playing() {
                    break None;
                }
                if let Some((pts, data)) = st.ahead.queue.pop_front() {
                    // Far behind the frames asked for (the start of a play, a heavy stretch):
                    // the pictures nothing references are left out, so the decoder catches up
                    // instead of delivering every frame late; the host has passed those frames.
                    // Pro Editor (D-2026-12-13-falling-behind): and short of that, a share of them
                    // in proportion to how little it runs ahead of the requests ([`thin_share`]),
                    // spread evenly, so a clip too heavy to decode in full shows fewer pictures,
                    // steadily, instead of every picture late (`FILMCRAFT_THIN=off` for comparisons).
                    let disposable = d.is_disposable(&data);
                    let far = st.next.saturating_add(AHEAD_SKIP_BEHIND) < st.ahead.furthest;
                    let settled = st.ahead.since.is_some_and(|t| t.elapsed() >= AHEAD_THIN_AFTER);
                    let thin = disposable && !far && settled && thin_on() && {
                        st.ahead.thin_owed = (st.ahead.thin_owed + thin_share(st.next, st.ahead.furthest)).min(1.5);
                        st.ahead.thin_owed >= 1.0
                    };
                    if thin {
                        st.ahead.thin_owed -= 1.0;
                    }
                    if (far && disposable) || thin {
                        st.next += 1;
                        SKIPPED.fetch_add(1, Ordering::Relaxed);
                        AHEAD_SKIPPED.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    break Some((pts, data));
                }
                if st.ahead.end && st.next != usize::MAX {
                    // every sample is fed: the last pictures come out of the decoder now
                    break Some((i64::MIN, Vec::new()));
                }
                st = shared.ahead.wait_timeout(st, Duration::from_millis(20)).unwrap_or_else(PoisonError::into_inner).0;
            };
            let Some((pts, data)) = sample else {
                if ahead_trace() {
                    let idle = !st.ahead.last_req.is_some_and(|t| t.elapsed() < AHEAD_IDLE);
                    eprintln!(
                        "ahead-trace {:p} ends at {} stop {} idle {idle} playing {} skipped {:?}",
                        Arc::as_ptr(&shared),
                        st.next,
                        st.ahead.stop,
                        self.cache.host_playing(),
                        play_ahead_skips()
                    );
                }
                // give the decoder back where it is: the next request continues it
                st.decoder = Some(d);
                st.ahead.running = false;
                st.ahead.stop = false;
                st.ahead.queue.clear();
                if !self.cache.host_playing() {
                    // back within the ordinary budget once playing is over
                    self.cache.trim(&mut st);
                }
                self.exited = true;
                drop(st);
                shared.ahead.notify_all();
                return;
            };
            drop(st);
            let flush = data.is_empty() && pts == i64::MIN;
            // on the decode pool, like the requests' decoding (see `isolated`)
            let out = if flush { isolated(|| Ok(timed(|| d.flush()))) } else { isolated(|| timed(|| d.decode(&data, pts))) };
            let mut st = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
            match out {
                Ok(out) => {
                    if flush {
                        st.next = usize::MAX;
                    } else {
                        st.next += 1;
                        DECODED.fetch_add(1, Ordering::Relaxed);
                    }
                    // (into the cache, raw or finished as the requests' own decodes are)
                    let _ = self.cache.store_output(&mut st, out, i64::MIN);
                    if flush {
                        st.ahead.end = false;
                    }
                }
                Err(_) => {
                    // a decoder in an unknown state is not given back: the next request makes one
                    st.next = usize::MAX;
                    st.ahead.running = false;
                    st.ahead.stop = false;
                    st.ahead.queue.clear();
                    shared.pool.decoders.fetch_sub(1, Ordering::Relaxed);
                    self.exited = true;
                    drop(st);
                    shared.ahead.notify_all();
                    // (off the lock: dropping a decoder can block)
                    drop(d);
                    return;
                }
            }
            drop(st);
            shared.ahead.notify_all();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for AheadWorker {
    fn drop(&mut self) {
        // Never started (the decoder is still here), or a panic while decoding (the decoder is
        // lost): the cache stops waiting for this worker either way.
        if self.exited {
            return;
        }
        let mut st = self.cache.shared.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !st.ahead.running {
            return;
        }
        match self.decoder.take() {
            Some(d) => st.decoder = Some(d),
            None if st.decoder.is_none() => {
                st.next = usize::MAX;
                self.cache.shared.pool.decoders.fetch_sub(1, Ordering::Relaxed);
            }
            None => {}
        }
        st.ahead.running = false;
        st.ahead.stop = false;
        st.ahead.queue.clear();
        drop(st);
        self.cache.shared.ahead.notify_all();
    }
}

#[cfg(test)]
mod tests;
