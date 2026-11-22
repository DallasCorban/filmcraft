//! Pictures kept on the card (Pro Editor layer) are the software decoder's to the bit, read back
//! by the processor and as the host's Vulkan device sees them, also in textures used before.
//! A binary of its own: keeping pictures on the card is switched on for the whole process.
#![cfg(target_os = "windows")]

use std::process::{Command, Stdio};

use filmcraft_codecs::DecodedFrame;
use filmcraft_frame::PixelData;
use filmcraft_platform::media_foundation::surface;

static PLAYING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn vulkan() -> Option<(wgpu::Device, wgpu::Queue)> {
    let i = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle() });
    let a = pollster::block_on(i.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
    let required_features = a.features() & wgpu::Features::VULKAN_EXTERNAL_MEMORY_WIN32;
    pollster::block_on(a.request_device(&wgpu::DeviceDescriptor { required_features, ..Default::default() })).ok()
}

/// The rows of `tex` as `device` reads them.
fn seen(device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture, bpp: u32) -> Vec<u8> {
    let (w, h) = (tex.width() * bpp, tex.height());
    let row = w.next_multiple_of(256);
    let usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(row * h), usage, mapped_at_creation: false });
    let mut e = device.create_command_encoder(&Default::default());
    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) };
    e.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buffer, layout }, tex.size());
    queue.submit([e.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let all = buffer.slice(..).get_mapped_range().unwrap().to_vec();
    all.chunks(row as usize).flat_map(|r| r[..w as usize].to_vec()).collect()
}

fn same(f: &DecodedFrame, want: &DecodedFrame, device: &wgpu::Device, queue: &wgpu::Queue) {
    let PixelData::GpuSurface(s) = &f.frame.data else { panic!("not kept on the card") };
    let PixelData::Yuv8 { planes: want, .. } = &want.frame.data else { panic!("8-bit reference") };
    let interleaved: Vec<u8> = want[1].iter().zip(want[2].iter()).flat_map(|(u, v)| [*u, *v]).collect();
    let planes = s.textures(device, queue).expect("textures").downcast::<[wgpu::Texture; 2]>().expect("two textures");
    assert!(seen(device, queue, &planes[0], 1) == *want[0], "luma of picture {} on the host's device", f.pts);
    assert!(seen(device, queue, &planes[1], 2) == interleaved, "chroma of picture {} on the host's device", f.pts);
    let PixelData::Yuv8 { planes: got, .. } = s.to_cpu().expect("read back") else { panic!("8-bit") };
    assert!((0..3).all(|i| got[i] == want[i]), "picture {} read back", f.pts);
}

#[test]
fn pictures_kept_on_the_card_are_exact_and_none_is_held_back() {
    let ff = filmcraft_testkit::require_ffmpeg!();
    let Some((device, queue)) = vulkan() else { return eprintln!("SKIPPED: no Vulkan adapter") };
    filmcraft_platform::register();
    filmcraft_codecs::set_host_playing(|| PLAYING.load(std::sync::atomic::Ordering::Relaxed));
    if let Err(why) = surface::share_with(&device, &queue) {
        return eprintln!("SKIPPED: this machine cannot share pictures: {why}");
    }
    exact(
        &ff,
        "surface_h264.mp4",
        "-c:v libx264 -profile:v high -preset fast -x264-params bframes=3:b-pyramid=normal:keyint=24:min-keyint=24:scenecut=0",
        &device,
        &queue,
    );
    exact(
        &ff,
        "surface_hevc.mp4",
        "-c:v libx265 -preset fast -tag:v hvc1 -x265-params log-level=error:bframes=4:keyint=24:min-keyint=24:scenecut=0",
        &device,
        &queue,
    );
}

fn exact(ff: &std::path::Path, name: &str, codec: &str, device: &wgpu::Device, queue: &wgpu::Queue) {
    // (b-pyramid and three B pictures in a row: decode order is far from display order; 360 rows
    // in a surface of 368)
    let path = filmcraft_testkit::fixtures_dir("platform").join(name);
    let made = filmcraft_testkit::fixtures::generate(&path, |tmp| {
        let args = "-y -v error -f lavfi -i testsrc2=s=640x360:r=24:d=4,noise=alls=12:allf=t -pix_fmt yuv420p";
        Command::new(ff).args(args.split_whitespace()).args(codec.split_whitespace()).arg(tmp).stdin(Stdio::null()).status().is_ok_and(|s| s.success())
    });
    let Some(path) = made else { return eprintln!("SKIPPED: no {name}") };
    let bytes = std::fs::read(&path).unwrap();
    let file = filmcraft_isobmff::open(bytes.clone()).unwrap();
    let t = file.track_of_kind(filmcraft_isobmff::TrackKind::Video).unwrap();
    let entry = &file.tracks[t].entries[0];
    let Some(Ok(mut hw)) = filmcraft_platform::media_foundation_factory(entry) else { return eprintln!("SKIPPED: no hardware decoder for {name}") };
    let mut sw = filmcraft_codecs::software_video_decoder(entry).unwrap();
    let samples: Vec<_> = (0..file.tracks[t].samples.len()).map(|i| (file.read_sample(&bytes, t, i).unwrap(), file.tracks[t].samples[i].pts)).collect();
    let mut want = Vec::new();
    for (s, p) in &samples {
        want.extend(sw.decode(s, *p).unwrap());
    }
    want.extend(sw.flush());

    // Twice (a seek between), each picture given back before the next is looked at.
    for run in 0..2 {
        let (mut n, mut held) = (0, 0);
        for (i, (s, p)) in samples.iter().enumerate() {
            for f in hw.decode(s, *p).unwrap() {
                assert_eq!(f.pts, want[n].pts, "display order, run {run}");
                same(&f, &want[n], device, queue);
                n += 1;
            }
            held = held.max(i + 1 - n);
        }
        for f in hw.flush() {
            same(&f, &want[n], device, queue);
            n += 1;
        }
        assert_eq!(n, want.len(), "every picture, run {run}");
        assert!(held < 8, "{held} pictures held back: more than their order needs");
        hw.reset();
    }

    // The host stops playing part way and starts again: each picture takes the route the host
    // wants as it comes out (D-2026-12-28-route-per-picture), the same decoder going on, no
    // picture lost, doubled, changed or out of order.
    let (mut n, mut on_card) = (0, Vec::new());
    let mut take = |f: DecodedFrame, n: &mut usize| {
        assert_eq!(f.pts, want[*n].pts, "display order while changing over");
        on_card.push(matches!(f.frame.data, PixelData::GpuSurface(_)));
        let cpu = f.frame.materialize_cpu().unwrap_or(f.frame);
        let (PixelData::Yuv8 { planes: a, .. }, PixelData::Yuv8 { planes: b, .. }) = (&cpu.data, &want[*n].frame.data) else { panic!("8-bit") };
        assert!(a == b, "picture {} while changing over", f.pts);
        *n += 1;
    };
    for (i, (s, p)) in samples.iter().enumerate() {
        PLAYING.store(!(30..60).contains(&i), std::sync::atomic::Ordering::Relaxed);
        hw.decode(s, *p).unwrap().into_iter().for_each(|f| take(f, &mut n));
    }
    hw.flush().into_iter().for_each(|f| take(f, &mut n));
    PLAYING.store(true, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(n, want.len(), "every picture while changing over");
    let off: Vec<usize> = (0..on_card.len()).filter(|&k| !on_card[k]).collect();
    let (first, last) = (off[0], off[off.len() - 1]);
    assert!(last - first + 1 == off.len() && (26..=31).contains(&first) && (56..=61).contains(&last), "{on_card:?}");
    hw.reset();
}
