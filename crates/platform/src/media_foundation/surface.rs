//! Decoded pictures that stay on the graphics card (Pro Editor layer, D-2026-12-27-pictures-stay-on-card).
//!
//! A decoder's surface belongs to the decoder, which writes the next picture over it. Each picture
//! is therefore copied, on the card, into a pair of textures of its own (luma, interleaved
//! chroma) that the host's Vulkan device can read too, and handed on as a
//! [`PixelData::GpuSurface`]. The copy is only queued: nothing waits for it here, so the decoder
//! can be fed its next sample at once. Whoever uses the picture waits for that picture alone:
//! [`Surface::textures`] for the host's compositor, [`Surface::to_cpu`] for a processor that wants
//! the pixels (a picture decoded only on the way to another is never read back).
//!
//! The shared textures and the shader that splits the planes follow FilmCraft's open #4802, the
//! readback on demand its open #6643. Ours differs in waiting on a Direct3D 11 fence outside the
//! device's lock and only at use, in importing each pair of textures once instead of per picture,
//! and in checking the whole path with a known picture before it is switched on ([`share_with`]).
//!
//! FFI module (docs/adr/0001-platform-ffi.md): every `unsafe` block has a `// SAFETY:` comment.

use std::any::Any;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use ash::vk;
use filmcraft_frame::{Chroma, GpuSurface, PixelData, VideoFrame, pool};
use wgpu::hal::api::Vulkan;
use windows::Win32::Foundation::{CloseHandle, HANDLE, HMODULE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_UNKNOWN, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D11_SRV_DIMENSION_TEXTURE2D};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_BUFFER_DESC, D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_FLAG,
    D3D11_CULL_NONE, D3D11_FENCE_FLAG_NONE, D3D11_FILL_SOLID, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_RASTERIZER_DESC, D3D11_RESOURCE_MISC_SHARED,
    D3D11_RESOURCE_MISC_SHARED_NTHANDLE, D3D11_SDK_VERSION, D3D11_SHADER_RESOURCE_VIEW_DESC, D3D11_SHADER_RESOURCE_VIEW_DESC_0, D3D11_TEX2D_SRV,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING, D3D11_VIEWPORT, D3D11CreateDevice, ID3D11Buffer, ID3D11Device, ID3D11Device1,
    ID3D11Device5, ID3D11DeviceContext, ID3D11DeviceContext4, ID3D11Fence, ID3D11PixelShader, ID3D11RasterizerState, ID3D11RenderTargetView,
    ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11VertexShader,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_NV12, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{DXGI_SHARED_RESOURCE_READ, DXGI_SHARED_RESOURCE_WRITE, IDXGIDevice, IDXGIResource1};
use windows::Win32::Media::MediaFoundation::IMFSample;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, PCSTR, s};

use super::gpu::{Gpu, SurfaceFormat, sample_texture};
use super::{clock, route_trace as trace};
use crate::biplanar::Geometry;

/// Whether decoders keep their pictures on the card ([`share_with`] switched it on).
static ON: AtomicBool = AtomicBool::new(false);
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
/// Pictures kept on the card, and those of them a processor then asked for.
static KEPT: AtomicU64 = AtomicU64::new(0);
static READ: AtomicU64 = AtomicU64::new(0);

/// Bytes of pairs kept for later pictures while none uses them: about 24 pictures of 4K, two
/// clips' worth of those between being shown and being decoded.
const MAX_FREE: u64 = 300 << 20;

/// The longest a user of a picture waits for its copy: far past any working card's.
const WAIT_MS: u32 = 5000;

/// Whether decoders made from now on keep their pictures on the card.
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// (pictures kept on the card, of them read back for a processor) so far.
pub fn counts() -> (u64, u64) {
    (KEPT.load(Ordering::Relaxed), READ.load(Ordering::Relaxed))
}

/// The two textures of one picture, readable by the decoder's device and by the host's. Reused
/// for later pictures once nothing uses the one it holds.
struct Pair {
    tex: [ID3D11Texture2D; 2],
    rtv: [ID3D11RenderTargetView; 2],
    size: (u32, u32),
    /// The same two textures on the host's device, once it asked for them.
    imported: Option<(wgpu::Device, [wgpu::Texture; 2])>,
    /// And on the device that copies pictures out for a processor ([`Reader`]).
    readable: Option<[ID3D11Texture2D; 2]>,
}

impl Pair {
    fn bytes(&self) -> u64 {
        pair_bytes(self.size)
    }
}

fn pair_bytes((w, h): (u32, u32)) -> u64 {
    u64::from(w) * u64::from(h) * 3 / 2
}

struct Shaders {
    vs: ID3D11VertexShader,
    ps: [ID3D11PixelShader; 2],
    offset: ID3D11Buffer,
    rs: ID3D11RasterizerState,
    /// The decoder's surface can only be decoded into: it is copied here to be read by a shader.
    input: Option<((u32, u32), ID3D11Texture2D, [ID3D11ShaderResourceView; 2])>,
}

/// What a device needs to keep pictures: made with the first one.
struct Keeper {
    context: ID3D11DeviceContext4,
    fence: ID3D11Fence,
    /// The last value queued on `fence`.
    queued: u64,
    shaders: Shaders,
    free: Vec<Pair>,
    /// Bytes of every pair alive, in use or free, and the most there may be.
    held: u64,
    limit: u64,
}

/// Copies pictures out to main memory, on a Direct3D device of its own: on the decoder's, a copy
/// waits behind everything the decoder has queued, pictures nobody asked for yet included (a
/// playhead dragged backwards showed a third fewer pictures).
struct Reader {
    device: ID3D11Device1,
    context: ID3D11DeviceContext,
    staging: Option<((u32, u32), [ID3D11Texture2D; 2])>,
}

impl Reader {
    fn new(gpu: &Gpu) -> Result<Reader, String> {
        let dxgi: IDXGIDevice = gpu.device().cast().map_err(text)?;
        let (mut device, mut context) = (None, None);
        // SAFETY: the decoder's own adapter (an explicit one needs the UNKNOWN driver type), and
        // out-pointers to live locals.
        unsafe {
            let adapter = dxgi.GetAdapter().map_err(text)?;
            let flags = D3D11_CREATE_DEVICE_FLAG::default();
            D3D11CreateDevice(
                &adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                HMODULE::default(),
                flags,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
        }
        .map_err(text)?;
        let device: ID3D11Device1 = device.ok_or("no device to read with")?.cast().map_err(text)?;
        Ok(Reader { device, context: context.ok_or("no context to read with")?, staging: None })
    }

    /// The decoder device's shared texture `tex` on this device.
    fn open(&self, tex: &ID3D11Texture2D) -> Result<ID3D11Texture2D, String> {
        let resource: IDXGIResource1 = tex.cast().map_err(text)?;
        // SAFETY: a private, unnamed handle, closed once the texture is open.
        unsafe {
            let handle = resource.CreateSharedHandle(None, DXGI_SHARED_RESOURCE_READ.0, None).map_err(text)?;
            let opened = self.device.OpenSharedResource1::<ID3D11Texture2D>(handle);
            let _ = CloseHandle(handle);
            opened.map_err(text)
        }
    }

    /// The picture in `tex` (written and done), as planes in main memory.
    fn copy_out(&mut self, tex: &[ID3D11Texture2D; 2], (w, h): (u32, u32)) -> Result<PixelData, String> {
        if self.staging.as_ref().is_none_or(|s| s.0 != (w, h)) {
            let device: ID3D11Device = self.device.cast().map_err(text)?;
            let stage = |w, h, format| {
                texture(&device, &D3D11_TEXTURE2D_DESC { Usage: D3D11_USAGE_STAGING, CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32, ..plain(w, h, format) })
            };
            self.staging = Some(((w, h), [stage(w, h, DXGI_FORMAT_R8_UNORM)?, stage(w / 2, h / 2, DXGI_FORMAT_R8G8_UNORM)?]));
        }
        let Some((_, staging)) = &self.staging else { return Err("no staging textures".into()) };
        let mut mapped = [D3D11_MAPPED_SUBRESOURCE::default(); 2];
        // SAFETY: each staging texture has its source's size and format, on this device, whose
        // context only this reader uses; mapped ones are unmapped below on every path.
        unsafe {
            self.context.CopyResource(&staging[0], &tex[0]);
            self.context.CopyResource(&staging[1], &tex[1]);
            self.context.Map(&staging[0], 0, D3D11_MAP_READ, 0, Some(&mut mapped[0])).map_err(text)?;
            if let Err(e) = self.context.Map(&staging[1], 0, D3D11_MAP_READ, 0, Some(&mut mapped[1])) {
                self.context.Unmap(&staging[0], 0);
                return Err(text(e));
            }
        }
        let plane = |m: &D3D11_MAPPED_SUBRESOURCE, rows: u32| {
            if m.pData.is_null() {
                return Err("the picture is not mapped".to_string());
            }
            // SAFETY: a mapped subresource of `rows` rows, `RowPitch` bytes each, until unmapped.
            Ok(unsafe { std::slice::from_raw_parts(m.pData.cast::<u8>().cast_const(), m.RowPitch as usize * rows as usize) })
        };
        let planes = plane(&mapped[0], h)
            .and_then(|luma| Ok(split_planes((luma, mapped[0].RowPitch as usize), (plane(&mapped[1], h / 2)?, mapped[1].RowPitch as usize), w as usize)));
        for tex in staging {
            // SAFETY: mapped above; no slice of it is used after `planes`.
            unsafe { self.context.Unmap(tex, 0) };
        }
        planes
    }
}

/// Luma and interleaved chroma (with their bytes a row) of a picture `w` wide, as three planes. A
/// thread each: 12 MB at 4K take one thread as long as decoding the picture. (Plain threads: the
/// caller may be a rayon worker holding a lock, which must not pick up other work here.)
fn split_planes((luma, pitch): (&[u8], usize), (chroma, chroma_pitch): (&[u8], usize), w: usize) -> PixelData {
    let every_other = |from: usize| {
        let mut out = pool::take_u8(w / 2 * (chroma.len() / chroma_pitch));
        for row in chroma.chunks_exact(chroma_pitch) {
            out.extend(row[..w].as_chunks::<2>().0.iter().map(|p| p[from]));
        }
        out
    };
    let (y, u, v) = std::thread::scope(|s| {
        let threads = (s.spawn(|| every_other(0)), s.spawn(|| every_other(1)));
        let mut y = pool::take_u8(w * (luma.len() / pitch));
        for row in luma.chunks_exact(pitch) {
            y.extend_from_slice(&row[..w]);
        }
        (y, threads.0.join().unwrap_or_default(), threads.1.join().unwrap_or_default())
    });
    PixelData::Yuv8 { planes: [Arc::new(y), Arc::new(u), Arc::new(v)], chroma: Chroma::C420, alpha: None }
}

/// [`Keeper`] and [`Reader`], each made on first use, or why it cannot be.
#[derive(Default)]
pub(super) struct Store(Mutex<Option<Result<Keeper, String>>>, Mutex<Option<Result<Reader, String>>>);

// SAFETY: a reader's device and context are only used behind its mutex.
unsafe impl Send for Reader {}

/// `f` on the device's reader.
fn reader<R>(gpu: &Gpu, f: impl FnOnce(&mut Reader) -> Result<R, String>) -> Result<R, String> {
    match gpu.store.1.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert_with(|| Reader::new(gpu)) {
        Ok(r) => f(r),
        Err(why) => Err(why.clone()),
    }
}

fn text(e: windows::core::Error) -> String {
    e.to_string()
}

impl Keeper {
    fn new(gpu: &Gpu) -> Result<Keeper, String> {
        let device = gpu.device();
        let d5: ID3D11Device5 = device.cast().map_err(text)?;
        let context: ID3D11DeviceContext4 = gpu.context().cast().map_err(text)?;
        let mut fence: Option<ID3D11Fence> = None;
        // SAFETY: a valid out-pointer on a live device that supports fences (the cast above).
        unsafe { d5.CreateFence(0, D3D11_FENCE_FLAG_NONE, &mut fence) }.map_err(text)?;
        // A fifth of the card's own memory, 256 MB to 2 GB: a 4K picture takes 12 MB, and the
        // decoded-frame caches hold about 1 GB of them at most.
        let dxgi: IDXGIDevice = device.cast().map_err(text)?;
        // SAFETY: plain COM calls on live interfaces.
        let memory = unsafe { dxgi.GetAdapter().and_then(|a| a.GetDesc()) }.map_err(text)?.DedicatedVideoMemory as u64;
        Ok(Keeper {
            context,
            fence: fence.ok_or("no fence")?,
            queued: 0,
            shaders: Shaders::new(device)?,
            free: Vec::new(),
            held: 0,
            limit: (memory / 5).clamp(256 << 20, 2 << 30),
        })
    }

    /// A free pair of `size`, or a new one within the limit (free pairs of other sizes go first).
    fn pair(&mut self, device: &ID3D11Device, size: (u32, u32)) -> Result<Option<Pair>, String> {
        if let Some(i) = self.free.iter().position(|p| p.size == size) {
            return Ok(Some(self.free.swap_remove(i)));
        }
        while self.held + pair_bytes(size) > self.limit {
            let Some(old) = self.free.pop() else { return Ok(None) };
            self.held = self.held.saturating_sub(old.bytes());
        }
        let t0 = std::time::Instant::now();
        let ((y, ry), (uv, ruv)) =
            (shared_plane(device, size.0, size.1, DXGI_FORMAT_R8_UNORM)?, shared_plane(device, size.0 / 2, size.1 / 2, DXGI_FORMAT_R8G8_UNORM)?);
        self.held += pair_bytes(size);
        if trace() {
            eprintln!(
                "route-trace {:9.3} pairs new pair {}x{} in {:.1} ms, {} MB held",
                clock(),
                size.0,
                size.1,
                t0.elapsed().as_secs_f64() * 1000.0,
                self.held >> 20
            );
        }
        Ok(Some(Pair { tex: [y, uv], rtv: [ry, ruv], size, imported: None, readable: None }))
    }

    /// Mark everything queued so far with the fence's next value, and send it to the card.
    fn signal(&mut self) -> Result<u64, String> {
        self.queued += 1;
        // SAFETY: the fence and the context belong to one live device, used behind the gate.
        unsafe {
            self.context.Signal(&self.fence, self.queued).map_err(text)?;
            self.context.Flush();
        }
        Ok(self.queued)
    }
}

/// Wait until the card has reached `value`, holding no lock.
fn wait(fence: &ID3D11Fence, value: u64) -> Result<(), String> {
    // (a removed device's fence reads u64::MAX: that is no finished picture)
    // SAFETY: plain COM calls on a live fence, here and below.
    let reached = || match unsafe { fence.GetCompletedValue() } {
        u64::MAX => Err("the graphics device was lost".to_string()),
        v => Ok(v >= value),
    };
    if reached()? {
        return Ok(());
    }
    // SAFETY: an unnamed event, closed below on every path; the fence signals it once.
    let signalled = unsafe {
        let event = CreateEventW(None, false, false, None).map_err(text)?;
        let set = fence.SetEventOnCompletion(value, event);
        let got = if set.is_ok() { WaitForSingleObject(event, WAIT_MS) == WAIT_OBJECT_0 } else { false };
        let _ = CloseHandle(event);
        set.map_err(text)?;
        got
    };
    if signalled && reached()? { Ok(()) } else { Err("the card did not finish a decoded picture".into()) }
}

fn view(device: &ID3D11Device, tex: &ID3D11Texture2D, format: DXGI_FORMAT) -> Result<ID3D11ShaderResourceView, String> {
    let desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D11_SRV_DIMENSION_TEXTURE2D,
        Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D11_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1 } },
    };
    let mut srv = None;
    // SAFETY: a one-mip texture made with shader binding; `format` names one of its planes.
    unsafe { device.CreateShaderResourceView(tex, Some(&desc), Some(&mut srv)) }.map_err(text)?;
    srv.ok_or_else(|| "no view".into())
}

fn texture(device: &ID3D11Device, desc: &D3D11_TEXTURE2D_DESC) -> Result<ID3D11Texture2D, String> {
    let mut tex = None;
    // SAFETY: a valid descriptor and out-pointer on a live device; no initial data.
    unsafe { device.CreateTexture2D(desc, None, Some(&mut tex)) }.map_err(text)?;
    tex.ok_or_else(|| "no texture".into())
}

fn plain(w: u32, h: u32, format: DXGI_FORMAT) -> D3D11_TEXTURE2D_DESC {
    D3D11_TEXTURE2D_DESC {
        Width: w,
        Height: h,
        MipLevels: 1,
        ArraySize: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Usage: D3D11_USAGE_DEFAULT,
        ..Default::default()
    }
}

fn shared_plane(device: &ID3D11Device, w: u32, h: u32, format: DXGI_FORMAT) -> Result<(ID3D11Texture2D, ID3D11RenderTargetView), String> {
    let tex = texture(
        device,
        &D3D11_TEXTURE2D_DESC {
            BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED.0 | D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0) as u32,
            ..plain(w, h, format)
        },
    )?;
    let mut rtv = None;
    // SAFETY: the texture was made with render-target binding.
    unsafe { device.CreateRenderTargetView(&tex, None, Some(&mut rtv)) }.map_err(text)?;
    Ok((tex, rtv.ok_or("no render target")?))
}

const HLSL: &str = r"
cbuffer Offset : register(b0) { int4 offset; };
Texture2D<float> luma : register(t0);
Texture2D<float2> chroma : register(t0);
float4 vs_main(uint id : SV_VertexID) : SV_Position {
    float2 p = float2((id << 1) & 2, id & 2);
    return float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
float ps_luma(float4 pos : SV_Position) : SV_Target { return luma.Load(int3(int2(pos.xy) + offset.xy, 0)); }
float2 ps_chroma(float4 pos : SV_Position) : SV_Target { return chroma.Load(int3(int2(pos.xy) + offset.zw, 0)); }
";

fn compile(entry: PCSTR, target: PCSTR) -> Result<Vec<u8>, String> {
    let mut code = None;
    // SAFETY: the source outlives the call and includes nothing; the compiled bytes are copied
    // out of the blob that owns them before it is dropped.
    unsafe {
        D3DCompile(HLSL.as_ptr().cast::<c_void>(), HLSL.len(), None, None, None, entry, target, 0, 0, &mut code, None).map_err(text)?;
        let blob = code.ok_or("no shader")?;
        Ok(std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec())
    }
}

impl Shaders {
    fn new(device: &ID3D11Device) -> Result<Shaders, String> {
        let (v, y, uv) = (compile(s!("vs_main"), s!("vs_5_0"))?, compile(s!("ps_luma"), s!("ps_5_0"))?, compile(s!("ps_chroma"), s!("ps_5_0"))?);
        let (mut vs, mut ps_y, mut ps_uv, mut offset, mut rs) = (None, None, None, None, None);
        let buffer = D3D11_BUFFER_DESC { ByteWidth: 16, Usage: D3D11_USAGE_DEFAULT, BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32, ..Default::default() };
        let raster = D3D11_RASTERIZER_DESC { FillMode: D3D11_FILL_SOLID, CullMode: D3D11_CULL_NONE, DepthClipEnable: true.into(), ..Default::default() };
        // SAFETY: bytecode compiled above, valid descriptors and out-pointers on a live device.
        unsafe {
            device.CreateVertexShader(&v, None, Some(&mut vs)).map_err(text)?;
            device.CreatePixelShader(&y, None, Some(&mut ps_y)).map_err(text)?;
            device.CreatePixelShader(&uv, None, Some(&mut ps_uv)).map_err(text)?;
            device.CreateBuffer(&buffer, None, Some(&mut offset)).map_err(text)?;
            device.CreateRasterizerState(&raster, Some(&mut rs)).map_err(text)?;
        }
        let none = || "a shader was not made".to_string();
        Ok(Shaders {
            vs: vs.ok_or_else(none)?,
            ps: [ps_y.ok_or_else(none)?, ps_uv.ok_or_else(none)?],
            offset: offset.ok_or_else(none)?,
            rs: rs.ok_or_else(none)?,
            input: None,
        })
    }

    /// Queue the copy of the picture at `at` in slice `index` of `src` into `pair`.
    fn split(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext4,
        (src, index, size): (&ID3D11Texture2D, u32, (u32, u32)),
        (ox, oy): (u32, u32),
        pair: &Pair,
    ) -> Result<(), String> {
        if self.input.as_ref().is_none_or(|i| i.0 != size) {
            let tex = texture(device, &D3D11_TEXTURE2D_DESC { BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32, ..plain(size.0, size.1, DXGI_FORMAT_NV12) })?;
            let views = [view(device, &tex, DXGI_FORMAT_R8_UNORM)?, view(device, &tex, DXGI_FORMAT_R8G8_UNORM)?];
            self.input = Some((size, tex, views));
        }
        let Some((_, input, views)) = &self.input else { return Err("no input texture".into()) };
        let offset = [ox as i32, oy as i32, (ox / 2) as i32, (oy / 2) as i32];
        // SAFETY: every resource belongs to this device and the context is used behind the gate.
        // `input` has the source's size and format; each pass draws one triangle over a target of
        // its viewport's size, and the bindings are cleared after.
        unsafe {
            context.CopySubresourceRegion(input, 0, 0, 0, 0, src, index, None);
            context.UpdateSubresource(&self.offset, 0, None, offset.as_ptr().cast::<c_void>(), 0, 0);
            context.IASetInputLayout(None);
            context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            context.RSSetState(&self.rs);
            context.OMSetBlendState(None, None, u32::MAX);
            context.OMSetDepthStencilState(None, 0);
            context.VSSetShader(&self.vs, None);
            context.PSSetConstantBuffers(0, Some(&[Some(self.offset.clone())]));
            for i in 0..2 {
                let (w, h) = if i == 0 { pair.size } else { (pair.size.0 / 2, pair.size.1 / 2) };
                context.RSSetViewports(Some(&[D3D11_VIEWPORT { Width: w as f32, Height: h as f32, MaxDepth: 1.0, ..Default::default() }]));
                context.PSSetShaderResources(0, Some(&[None]));
                context.OMSetRenderTargets(Some(&[Some(pair.rtv[i].clone())]), None);
                context.PSSetShader(&self.ps[i], None);
                context.PSSetShaderResources(0, Some(&[Some(views[i].clone())]));
                context.Draw(3, 0);
            }
            context.PSSetShaderResources(0, Some(&[None]));
            context.OMSetRenderTargets(None, None);
        }
        Ok(())
    }
}

/// `f` on the device's keeper, the context's gate held.
fn keeper<R>(gpu: &Gpu, f: impl FnOnce(&mut Keeper) -> Result<R, String>) -> Result<R, String> {
    let mut slot = gpu.store.0.lock().unwrap_or_else(PoisonError::into_inner);
    let _gate = gpu.gate.lock().unwrap_or_else(PoisonError::into_inner);
    match slot.get_or_insert_with(|| Keeper::new(gpu)) {
        Ok(k) => f(k),
        Err(why) => Err(why.clone()),
    }
}

/// The decoded picture in `sample`, kept on the card. `Ok(None)`: not a picture for this (10-bit,
/// an odd size), or the card's share for pictures is used up; the caller reads it back.
pub(super) fn keep(gpu: &Arc<Gpu>, sample: &IMFSample, format: SurfaceFormat, g: &Geometry) -> Result<Option<VideoFrame>, String> {
    let (x, y, w, h) = g.crop;
    if !on() || format != SurfaceFormat::Nv12 || g.bits != 8 || w == 0 || h == 0 || (x | y | w | h) & 1 != 0 {
        return Ok(None);
    }
    let (tex, index, desc) = sample_texture(sample, format)?;
    if x.checked_add(w).is_none_or(|r| r > desc.Width) || y.checked_add(h).is_none_or(|b| b > desc.Height) {
        return Err("the picture does not fit its decoded surface".into());
    }
    let made = keeper(gpu, |k| {
        let Some(pair) = k.pair(gpu.device(), (w, h))? else { return Ok(None) };
        k.shaders.split(gpu.device(), &k.context, (&tex, index, (desc.Width, desc.Height)), (x, y), &pair)?;
        Ok(Some((pair, k.signal()?, k.fence.clone())))
    })?;
    let Some((pair, ready, fence)) = made else { return Ok(None) };
    KEPT.fetch_add(1, Ordering::Relaxed);
    let surface =
        Surface { id: NEXT_ID.fetch_add(1, Ordering::Relaxed), gpu: gpu.clone(), ready, fence, pair: Mutex::new(Some(pair)), acquired: AtomicBool::new(false) };
    Ok(Some(VideoFrame { width: w, height: h, data: PixelData::GpuSurface(Arc::new(surface)), color: g.color, par: g.par, pts: filmcraft_time::Tick::ZERO }))
}

/// One decoded picture on the card.
pub struct Surface {
    id: usize,
    gpu: Arc<Gpu>,
    /// The fence value that says its copy is done.
    ready: u64,
    fence: ID3D11Fence,
    pair: Mutex<Option<Pair>>,
    /// Handed to the host's device: later uses need no second handover.
    acquired: AtomicBool,
}

// SAFETY: the textures belong to a multithread-protected device; every use of its context is
// behind the gate, and the pair behind this mutex.
unsafe impl Send for Surface {}
// SAFETY: see above.
unsafe impl Sync for Surface {}

impl std::fmt::Debug for Surface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Surface").field("id", &self.id).finish_non_exhaustive()
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        // Writing the next picture over this one is queued behind this one's own copy, and the
        // host keeps the surface until its card work that reads it is done.
        let Some(pair) = self.pair.get_mut().unwrap_or_else(PoisonError::into_inner).take() else { return };
        if let Some(Ok(k)) = self.gpu.store.0.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
            k.free.push(pair);
            while k.free.iter().map(Pair::bytes).sum::<u64>() > MAX_FREE {
                let old = k.free.remove(0);
                k.held = k.held.saturating_sub(old.bytes());
            }
        }
    }
}

impl Surface {
    fn size(&self) -> (u32, u32) {
        self.pair.lock().unwrap_or_else(PoisonError::into_inner).as_ref().map_or((0, 0), |p| p.size)
    }

    fn read(&self) -> Result<PixelData, String> {
        wait(&self.fence, self.ready)?;
        // (locked meanwhile: a copy out of one picture at a time, and it cannot be given back)
        let mut slot = self.pair.lock().unwrap_or_else(PoisonError::into_inner);
        let pair = slot.as_mut().ok_or("the picture was given back")?;
        let size = pair.size;
        let planes = reader(&self.gpu, |r| {
            if pair.readable.is_none() {
                pair.readable = Some([r.open(&pair.tex[0])?, r.open(&pair.tex[1])?]);
            }
            let Some(tex) = &pair.readable else { return Err("not opened".into()) };
            r.copy_out(tex, size)
        })?;
        READ.fetch_add(1, Ordering::Relaxed);
        Ok(planes)
    }

    /// The picture's luma and chroma textures on `device`, ready to be read by work sent to
    /// `queue` from now on.
    fn on_device(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<[wgpu::Texture; 2], String> {
        wait(&self.fence, self.ready)?;
        let mut slot = self.pair.lock().unwrap_or_else(PoisonError::into_inner);
        let pair = slot.as_mut().ok_or("the picture was given back")?;
        let planes = match &pair.imported {
            Some((d, t)) if d == device => t.clone(),
            _ => {
                let (w, h) = pair.size;
                let t0 = std::time::Instant::now();
                let t = [
                    import(device, &pair.tex[0], w, h, wgpu::TextureFormat::R8Unorm)?,
                    import(device, &pair.tex[1], w / 2, h / 2, wgpu::TextureFormat::Rg8Unorm)?,
                ];
                pair.imported = Some((device.clone(), t.clone()));
                if trace() {
                    eprintln!("route-trace {:9.3} pairs import in {:.1} ms", clock(), t0.elapsed().as_secs_f64() * 1000.0);
                }
                self.acquired.store(false, Ordering::Relaxed);
                t
            }
        };
        if !self.acquired.swap(true, Ordering::Relaxed) {
            acquire(device, queue, &planes)?;
        }
        Ok(planes)
    }
}

/// Tell the host's device that Direct3D has written these textures anew.
fn acquire(device: &wgpu::Device, queue: &wgpu::Queue, planes: &[wgpu::Texture; 2]) -> Result<(), String> {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("decoded picture") });
    // SAFETY: the raw handles are only used while the guards and the encoder live. The writer is
    // done (its fence was waited for), and the textures were imported in the layout wgpu expects
    // of them after this barrier (`TextureUses::RESOURCE`).
    unsafe {
        let hal = device.as_hal::<Vulkan>().ok_or("not a Vulkan device")?;
        let mut barriers = Vec::with_capacity(2);
        for t in planes {
            let image = t.as_hal::<Vulkan>().ok_or("not a Vulkan texture")?.raw_handle();
            barriers.push(
                vk::ImageMemoryBarrier::default()
                    .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .dst_queue_family_index(hal.queue_family_index())
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)
                    .image(image)
                    .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)),
            );
        }
        encoder.as_hal_mut::<Vulkan, _, _>(|e| {
            let e = e.ok_or("not a Vulkan encoder")?;
            hal.raw_device().cmd_pipeline_barrier(
                e.raw_handle(),
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
            Ok::<_, String>(())
        })?;
    }
    queue.submit([encoder.finish()]);
    Ok(())
}

fn import(device: &wgpu::Device, tex: &ID3D11Texture2D, w: u32, h: u32, format: wgpu::TextureFormat) -> Result<wgpu::Texture, String> {
    let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
    let desc = wgpu::TextureDescriptor {
        label: Some("decoded picture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    };
    let native = wgpu::hal::TextureDescriptor {
        label: desc.label,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: desc.dimension,
        format,
        usage: wgpu::TextureUses::RESOURCE | wgpu::TextureUses::COPY_SRC,
        memory_flags: wgpu::hal::MemoryFlags::empty(),
        view_formats: vec![],
    };
    let resource: IDXGIResource1 = tex.cast().map_err(text)?;
    // SAFETY: a private, unnamed handle to a texture of this size and format, closed once the
    // import is over (the import keeps its own reference to the memory). The texture is declared
    // in the state `acquire` brings it to before its first use.
    unsafe {
        let handle: HANDLE = resource.CreateSharedHandle(None, (DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE).0, None).map_err(text)?;
        let made = match device.as_hal::<Vulkan>() {
            Some(hal) => hal.texture_from_d3d11_shared_handle(handle, &native).map_err(|e| format!("the picture's texture was not imported: {e}")),
            None => Err("not a Vulkan device".into()),
        };
        let _ = CloseHandle(handle);
        Ok(device.create_texture_from_hal::<Vulkan>(made?, &desc, wgpu::TextureUses::RESOURCE))
    }
}

impl GpuSurface for Surface {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn id(&self) -> usize {
        self.id
    }
    fn gpu_bytes(&self) -> u64 {
        pair_bytes(self.size())
    }
    fn bits(&self) -> u32 {
        8
    }
    fn chroma(&self) -> Chroma {
        Chroma::C420
    }
    fn to_cpu(&self) -> Result<PixelData, String> {
        self.read().inspect_err(|_| self.gpu.note_failure())
    }
    fn textures(&self, device: &dyn Any, queue: &dyn Any) -> Option<Box<dyn Any>> {
        let (device, queue) = (device.downcast_ref::<wgpu::Device>()?, queue.downcast_ref::<wgpu::Queue>()?);
        match self.on_device(device, queue) {
            Ok(t) => Some(Box::new(t)),
            Err(why) => {
                if ON.swap(false, Ordering::Relaxed) {
                    log::warn!("decoded pictures go through memory from now on: {why}");
                }
                None
            }
        }
    }
}

/// Keep decoded pictures on the card for `device`, once a known picture has made the whole trip
/// (written by Direct3D, read back by `device`) unchanged. `Err` says why not: another graphics
/// interface than Vulkan, a second graphics card, a driver that cannot share.
pub fn share_with(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), String> {
    if !device.features().contains(wgpu::Features::VULKAN_EXTERNAL_MEMORY_WIN32) {
        return Err("the window's device cannot open Direct3D textures".into());
    }
    let gpu = Gpu::shared(super::mft::api()?)?;
    // Twice through one pair, so that a picture written over an older one is checked too.
    for round in 0..2u32 {
        let (w, h) = (256u32, 64u32);
        let luma: Vec<u8> = (0..w * h).map(|i| (i.wrapping_mul(7 + round * 6) ^ (i >> 5)) as u8).collect();
        let chroma: Vec<u8> = (0..w * h / 2).map(|i| (i.wrapping_mul(13 + round * 4) ^ (i >> 7)) as u8).collect();
        let surface = keeper(&gpu, |k| {
            let pair = k.pair(gpu.device(), (w, h))?.ok_or("no room on the card")?;
            // SAFETY: each buffer holds the whole of its texture, `w` bytes a row.
            unsafe {
                k.context.UpdateSubresource(&pair.tex[0], 0, None, luma.as_ptr().cast::<c_void>(), w, 0);
                k.context.UpdateSubresource(&pair.tex[1], 0, None, chroma.as_ptr().cast::<c_void>(), w, 0);
            }
            let (ready, fence) = (k.signal()?, k.fence.clone());
            Ok(Surface { id: 0, gpu: gpu.clone(), ready, fence, pair: Mutex::new(Some(pair)), acquired: AtomicBool::new(false) })
        })?;
        let planes = surface.on_device(device, queue)?;
        for (tex, want, cols) in [(&planes[0], &luma, w), (&planes[1], &chroma, w / 2)] {
            if download(device, queue, tex, cols, want.len() as u64)? != **want {
                return Err("a picture came through changed".into());
            }
        }
    }
    ON.store(true, Ordering::Relaxed);
    Ok(())
}

/// The bytes of `tex` (256 a row).
fn download(device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture, cols: u32, len: u64) -> Result<Vec<u8>, String> {
    let usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some("decoded picture check"), size: len, usage, mapped_at_creation: false });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let rows = tex.height();
    encoder.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(rows) } },
        wgpu::Extent3d { width: cols, height: rows, depth_or_array_layers: 1 },
    );
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r.is_ok());
    });
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
    if rx.recv() != Ok(true) {
        return Err("the check could not be read".into());
    }
    let view = buffer.slice(..).get_mapped_range().map_err(|e| e.to_string())?;
    Ok(view.to_vec())
}

/// [`share_with`] for a caller that does not name the graphics library: a `wgpu::Device` and its
/// `wgpu::Queue`.
pub fn share_with_any(device: &dyn Any, queue: &dyn Any) -> Result<(), String> {
    let (Some(device), Some(queue)) = (device.downcast_ref::<wgpu::Device>(), queue.downcast_ref::<wgpu::Queue>()) else {
        return Err("the window draws with another version of the graphics library".into());
    };
    share_with(device, queue)
}
