//! Creates images and videos with sd-server from stable-diffusion.cpp.
//!
//! sd-server can also run scripts and write files. So requests are never passed on: this checks every
//! value and builds a new request from them.

use crate::e2ee::write_private_file;
use crate::jobs::Jobs;
use crate::image_models::{self, Defaults, LocalFiles, Lora, Spec, VideoFormat};
use crate::sidecar::{Sidecar, LOAD_TIMEOUT};
use crate::soft_mask;
use anyhow::{anyhow, bail, Context, Result};
use base64::prelude::*;
use rand::{Rng, RngCore};
use reqwest::{Client, RequestBuilder};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::Mutex;
use tracing::{info, warn};

const MAX_PROMPT_CHARS: usize = 2000;
const MIN_SIDE: u32 = 256;
/// Browsers only offer more than 2048 if the user asks for it.
const MAX_SIDE: u32 = 4096;
const MAX_VIDEO_SIDE: u32 = 1536;
const SIDE_STEP: u32 = 64;
const MAX_PIXELS: u32 = 4096 * 4096;
/// For people who use someone else's node. Larger images take several times as long.
pub const MAX_GUEST_PIXELS: u32 = 1536 * 1024;
/// The last step of larger images is done in parts. Otherwise 2048 x 2048 needs 23 GB instead of about 10, and
/// smaller parts have visible edges in a clear sky.
const MAX_UNTILED_PIXELS: u32 = 1536 * 1024;
const TILE_SIDE: u32 = 1536;
pub const MAX_STEPS: u32 = 50;
/// For people who use someone else's node, unless the model needs more
const MAX_GUEST_STEPS: u32 = 30;
pub const MAX_GUIDANCE: f64 = 20.0;
const MAX_LORAS: usize = 4;
const MAX_LORA_STRENGTH: f64 = 2.0;
const MAX_INIT_IMAGE_BYTES: usize = 2_000_000;
/// A video can have two images, which have to fit into one envelope
const MAX_FRAME_BYTES: usize = 1_000_000;
/// Together with a start image, a request still has to fit into an envelope
const MAX_MASK_BYTES: usize = 200_000;
/// Browsers send less, so that all of them fit into an envelope
const MAX_REFERENCE_BYTES: usize = 500_000;
/// For people who use someone else's node, because each one takes additional time
const MAX_GUEST_REFERENCES: u32 = 2;
const MAX_IMAGE_BYTES: usize = 20_000_000;
/// One of the names that sd-server lists as upscalers
const LATENT_UPSCALER: &str = "Latent (bicubic antialiased)";
const QUALITY: u32 = 90;
/// Not a job of sd-server: it becomes one or two others
const SOFT_MASK_JOB: &str = "soft_mask";
const MIN_VIDEO_SIDE: u32 = 256;
const VIDEO_SIDE_STEP: u32 = 32;
/// So that five seconds fit into the 5 MB that can be saved
const VIDEO_QUALITY: u32 = 65;
const POLL_INTERVAL: Duration = Duration::from_millis(300);
const MOCK_IMAGE: &[u8] = include_bytes!("../testdata/mock-image.webp");
const MOCK_VIDEO: &[u8] = include_bytes!("../testdata/mock-video.webm");

/// What a browser may ask for. Everything but the prompt has a default.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct ImageRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub seed: Option<u32>,
    pub steps: Option<u32>,
    pub guidance: Option<f64>,
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    pub loras: Vec<LoraChoice>,
    /// An image to start from, as base64
    pub init_image: Option<String>,
    /// Which part of it to change, as a PNG of the size of the new image: white is changed, black is kept
    pub mask_image: Option<String>,
    /// Grey parts of the mask change less, so that new content fits to what is around it
    pub soft_mask: bool,
    /// How much to change it, from 0 to 1
    pub strength: Option<f64>,
    /// The width and height of a smaller start image, which is then enlarged in the latent space of the model
    pub latent_from: Option<[u32; 2]>,
    /// Without a start image: creates the image in a smaller size first
    pub hires: Option<Hires>,
    /// Images that show what the new one should contain, as base64. Prompts call them "image 1" and so on.
    pub reference_images: Vec<String>,
}

/// The "high-res fix": models arrange a picture best in the size they learned from, so it is enlarged afterwards.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Hires {
    /// The width and height of the first pass
    pub from: [u32; 2],
    pub upscaler: String,
    /// How much the second pass changes, from 0 to 1
    pub strength: f64,
    /// Of the second pass. If missing, as many as fit the strength
    pub steps: Option<u32>,
}

/// The same for a video. Everything else is decided by the model.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct VideoRequest {
    pub prompt: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub seconds: Option<u32>,
    pub seed: Option<u32>,
    /// The first and the last frame, as base64
    pub start_image: Option<String>,
    pub end_image: Option<String>,
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LoraChoice {
    pub id: String,
    pub strength: f64,
}

/// What the Images page can offer for this node
#[derive(Serialize, Clone, Debug, Default, PartialEq)]
pub struct Options {
    pub samplers: Vec<String>,
    pub schedulers: Vec<String>,
    pub loras: Vec<Lora>,
    pub defaults: Defaults,
    pub max_steps: u32,
    pub max_side: u32,
    pub max_pixels: u32,
    /// The model only works with its own number of steps
    pub fixed_steps: bool,
    /// Whether start images can be enlarged in the latent space
    pub latent_scaling: bool,
    /// Whether masks can have soft edges
    pub soft_masks: bool,
    /// For the high-res fix. Empty if it is not possible
    pub upscalers: Vec<String>,
    /// 0 if the model cannot use reference images
    pub max_references: u32,
    /// Only for nodes that create videos
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video: Option<VideoFormat>,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Progress {
    /// "waiting", "loading", "sampling" or "finishing"
    pub stage: &'static str,
    pub step: u32,
    pub total: u32,
    /// Images or videos that this node creates first
    pub ahead: usize,
}

impl Default for Progress {
    fn default() -> Self {
        Self { stage: "waiting", step: 0, total: 0, ahead: 0 }
    }
}

/// An image, or a video
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    /// "webp" or "webm"
    pub format: &'static str,
    pub data: Vec<u8>,
    pub seed: u32,
    /// How long it took, without waiting for others
    pub generation_ms: u64,
}

pub struct SdManager {
    pub sidecar: Sidecar,
    bin_path: PathBuf,
    /// A private folder for sd-server, which writes nothing there unless asked to
    dir: PathBuf,
    files: LocalFiles,
    spec: Spec,
    mock: bool,
    api_key: String,
    options: Mutex<Option<Options>>,
    pub jobs: Jobs,
    /// Only one image at a time, so that the others know how many are ahead
    turn: Mutex<()>,
    waiting: AtomicUsize,
    client: Client,
}

/// Counts a request for as long as it exists, however it ends.
struct Waiting<'a>(&'a AtomicUsize);
impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Unlike llama-server, sd-server continues when nobody waits anymore. So it is told to stop.
struct CancelJob(Option<RequestBuilder>);
impl Drop for CancelJob {
    fn drop(&mut self) {
        if let (Some(request), Ok(runtime)) = (self.0.take(), tokio::runtime::Handle::try_current()) {
            runtime.spawn(async move {
                match request.send().await.and_then(|r| r.error_for_status()) {
                    Ok(_) => info!("Cancelled the image or video."),
                    Err(e) => warn!("Could not cancel the image or video: {e}"),
                }
            });
        }
    }
}

impl SdManager {
    pub fn new(dir: PathBuf, bin_path: PathBuf, files: LocalFiles, mut spec: Spec, mock: bool) -> Self {
        let mut key = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut key);
        if spec.kind.is_none() {
            spec.kind = files.checkpoint.as_ref().or(files.diffusion.as_ref()).and_then(|f| image_models::kind_of_file(f));
        }
        Self {
            sidecar: Sidecar::new("sd-server"),
            bin_path,
            dir,
            files,
            spec,
            mock,
            api_key: hex::encode(key),
            options: Mutex::new(None),
            jobs: Jobs::default(),
            turn: Mutex::new(()),
            waiting: AtomicUsize::new(0),
            client: Client::builder()
                .connect_timeout(Duration::from_secs(10))
                .timeout(Duration::from_secs(60))
                .build()
                .unwrap_or_default(),
        }
    }

    pub async fn start(&self, port: u16) -> Result<()> {
        if self.mock {
            return Ok(());
        }
        // Empty, so that it finds no other models or scripts
        let models_dir = self.dir.join("empty");
        std::fs::create_dir_all(&models_dir)?;
        let key_file = self.dir.join("api.key");
        write_private_file(&key_file, self.api_key.as_bytes())?;

        let mut cmd = tokio::process::Command::new(&self.bin_path);
        cmd.current_dir(&self.dir)
            .args(["--listen-ip", "127.0.0.1", "--listen-port", &port.to_string()])
            .arg("--api-key-file")
            .arg(std::path::absolute(&key_file)?)
            .arg("--model-dir")
            .arg(std::path::absolute(&models_dir)?)
            .args(["--no-media-view", "--log-level", "warn", "--max-pending-jobs", "8"])
            .args(["--completed-ttl-seconds", "30"])
            // The defaults of a program may change; those of the model are part of every request
            .args(["--cfg-scale", &self.spec.defaults.guidance.to_string()]);
        for (option, file) in [
            ("--model", &self.files.checkpoint),
            ("--diffusion-model", &self.files.diffusion),
            ("--llm", &self.files.text_encoder),
            ("--llm_vision", &self.files.vision),
            ("--t5xxl", &self.files.t5xxl),
            ("--embeddings-connectors", &self.files.connectors),
            ("--vae", &self.files.vae),
        ] {
            if let Some(file) = file {
                cmd.arg(option).arg(file);
            }
        }
        if let Some(video) = &self.spec.video {
            cmd.args(["--diffusion-fa", "--offload-to-cpu", "--max-vram", &video.max_vram_gb.to_string()]);
        }
        if let Some(sigmas) = &self.spec.sigmas {
            cmd.args(["--sigmas", sigmas]);
        }
        if let Some(loras) = &self.spec.lora_dir {
            cmd.arg("--lora-model-dir").arg(loras);
        }
        Sidecar::use_own_libraries(&mut cmd, &self.bin_path);
        self.sidecar.start(cmd, port, false, LOAD_TIMEOUT, || self.request(reqwest::Method::GET, port, "capabilities")).await
    }

    fn request(&self, method: reqwest::Method, port: u16, path: &str) -> RequestBuilder {
        self.client.request(method, format!("http://127.0.0.1:{port}/sdcpp/v1/{path}")).bearer_auth(&self.api_key)
    }

    async fn port(&self) -> Result<u16> {
        self.sidecar.active_port().await.ok_or_else(|| anyhow!("sd-server is not active or has exited"))
    }

    /// Graphics memory that it needs, in GB
    pub fn memory_gb(&self) -> f64 {
        if self.mock {
            return 0.0;
        }
        self.spec.memory_gb.unwrap_or_else(|| {
            let bytes: u64 = self.files.all().filter_map(|f| std::fs::metadata(f).ok()).map(|m| m.len()).sum();
            // Measured for SDXL: 7 GB of files need 10 GB
            bytes as f64 / 1e9 + 3.0
        })
    }

    pub fn max_steps(&self, is_guest: bool) -> u32 {
        if is_guest { MAX_GUEST_STEPS.max(self.spec.defaults.steps) } else { MAX_STEPS }
    }

    /// Asks sd-server only once, so it does not have to run after that.
    pub async fn options(&self, is_guest: bool) -> Result<Options> {
        let mut cached = self.options.lock().await;
        if cached.is_none() {
            let names = |list: &Value| -> Vec<String> {
                list.as_array().into_iter().flatten().filter_map(|n| n.as_str().map(Into::into)).collect()
            };
            let known = if self.mock {
                json!({
                    "samplers": ["euler", "euler_a"], "schedulers": ["discrete", "karras"],
                    "upscalers": [{ "name": LATENT_UPSCALER }]
                })
            } else {
                let port = self.port().await?;
                self.request(reqwest::Method::GET, port, "capabilities").send().await?.error_for_status()?.json().await?
            };
            let (dir, kind) = (self.spec.lora_dir.clone(), self.spec.kind.clone());
            let loras = match dir {
                Some(dir) => tokio::task::spawn_blocking(move || image_models::loras(&dir, kind.as_deref())).await?,
                None => Vec::new(),
            };
            // Needs a version of sd-server that runs scripts
            let soft_masks = self.mock || {
                let port = self.port().await?;
                self.request(reqwest::Method::GET, port, "dgl/templates").send().await.is_ok_and(|r| r.status().is_success())
            };
            // The second pass would not use the special steps of a model that has them
            let upscalers: Vec<String> = known["upscalers"].as_array().into_iter().flatten()
                .filter_map(|u| u["name"].as_str())
                .filter(|name| *name != "None" && self.spec.sigmas.is_none())
                .map(Into::into)
                .collect();
            *cached = Some(Options {
                samplers: names(&known["samplers"]),
                schedulers: names(&known["schedulers"]),
                loras,
                defaults: self.spec.defaults.clone(),
                max_steps: MAX_STEPS,
                max_side: MAX_SIDE,
                max_pixels: MAX_PIXELS,
                fixed_steps: self.spec.sigmas.is_some(),
                latent_scaling: upscalers.iter().any(|name| name == LATENT_UPSCALER),
                soft_masks,
                upscalers,
                max_references: self.spec.max_references(),
                video: self.spec.video.clone(),
            });
        }
        let mut options = cached.clone().unwrap_or_default();
        options.max_steps = self.max_steps(is_guest);
        if is_guest {
            options.max_pixels = MAX_GUEST_PIXELS;
            options.max_references = options.max_references.min(MAX_GUEST_REFERENCES);
        }
        if let Some(video) = options.video.as_mut().filter(|_| is_guest) {
            video.max_seconds = video.seconds;
        }
        Ok(options)
    }

    /// Creates one image. `on_progress` is called when something changes.
    pub async fn generate(&self, request: ImageRequest, is_guest: bool, on_progress: impl Fn(Progress)) -> Result<Image> {
        let seed = request.seed.unwrap_or_else(|| rand::thread_rng().gen());
        let options = self.options(is_guest).await?;
        let body = build_request(&request, seed, &options)?;
        self.create(if request.soft_mask { SOFT_MASK_JOB } else { "img_gen" }, body, seed, on_progress).await
    }

    pub async fn generate_video(&self, request: VideoRequest, is_guest: bool, on_progress: impl Fn(Progress)) -> Result<Image> {
        let seed = request.seed.unwrap_or_else(|| rand::thread_rng().gen());
        let body = build_video_request(&request, seed, &self.options(is_guest).await?)?;
        self.create("vid_gen", body, seed, on_progress).await
    }

    async fn create(&self, job: &str, body: Value, seed: u32, on_progress: impl Fn(Progress)) -> Result<Image> {
        let is_video = job == "vid_gen";
        let total = body["sample_params"]["sample_steps"].as_u64().unwrap_or(0) as u32;

        let ahead = self.waiting.fetch_add(1, Ordering::SeqCst);
        let _waiting = Waiting(&self.waiting);
        if ahead > 0 {
            on_progress(Progress { stage: "waiting", step: 0, total, ahead });
        }
        let _turn = self.turn.lock().await;
        let started = Instant::now();
        let data = if self.mock {
            for step in 0..=3 {
                on_progress(Progress { stage: "sampling", step, total: 3, ahead: 0 });
                tokio::time::sleep(Duration::from_millis(35)).await;
            }
            if is_video { MOCK_VIDEO } else { MOCK_IMAGE }.to_vec()
        } else {
            if job == SOFT_MASK_JOB {
                on_progress(Progress { stage: "loading", step: 0, total, ahead: 0 });
            }
            let softened = if job == SOFT_MASK_JOB { self.soften(&body).await } else { None };
            match softened {
                Some(softened) => {
                    let stages = Some(soft_mask::stages(total));
                    self.run_job("dgl/jobs", &softened, total, stages, on_progress).await?.0
                }
                None => self.run_job(if is_video { job } else { "img_gen" }, &body, total, None, on_progress).await?.0,
            }
        };
        let format = if is_video { "webm" } else { "webp" };
        Ok(Image { format, data, seed, generation_ms: started.elapsed().as_millis() as u64 })
    }

    /// The job for a mask with soft edges. `None` if this sd-server cannot do that, which then gets a normal mask.
    async fn soften(&self, body: &Value) -> Option<Value> {
        for is_full_size in [false, true] {
            let script = match self.run_job("img_gen", &soft_mask::probe(body, is_full_size), 1, None, |_| {}).await {
                Ok((_, script)) => script?,
                Err(e) => {
                    warn!("Could not prepare the soft mask: {e}");
                    return None;
                }
            };
            if !is_full_size && soft_mask::has_fixed_size(&script) {
                continue;
            }
            let source = soft_mask::soften(&script, body, QUALITY);
            if source.is_none() {
                warn!("This version of sd-server cannot use masks with soft edges");
            }
            return source.map(|source| json!({ "source": source, "inputs": soft_mask::inputs(body) }));
        }
        None
    }

    /// Returns the file, and the script that sd-server ran for it. `stages`: into how many parts the steps are divided
    async fn run_job(
        &self, job: &str, body: &Value, total: u32, stages: Option<u32>, on_progress: impl Fn(Progress),
    ) -> Result<(Vec<u8>, Option<String>)> {
        let port = self.port().await?;
        let response = self.request(reqwest::Method::POST, port, job).json(body).send().await?;
        let status = response.status();
        let job: Value = response.json().await.unwrap_or_default();
        let Some(id) = job["id"].as_str().filter(|_| status.is_success()) else {
            bail!("sd-server did not accept the request: {}", error_text(&job));
        };
        let path = format!("jobs/{id}");
        let mut cancel = CancelJob(Some(self.request(reqwest::Method::POST, port, &format!("{path}/cancel"))));

        let mut last = None;
        loop {
            let job: Value =
                self.request(reqwest::Method::GET, port, &path).send().await?.error_for_status()?.json().await?;
            match job["status"].as_str().unwrap_or_default() {
                "queued" | "generating" => {
                    let progress = read_progress(&job["progress"], total, stages);
                    if last.as_ref() != Some(&progress) {
                        on_progress(progress.clone());
                        last = Some(progress);
                    }
                    tokio::time::sleep(POLL_INTERVAL).await;
                }
                "completed" => {
                    cancel.0 = None;
                    let result = &job["result"];
                    let text = [&result["images"][0], result, &result["media"][0]].into_iter().find_map(|r| r["b64_json"].as_str());
                    let data = BASE64_STANDARD.decode(text.unwrap_or_default()).context("sd-server sent a damaged file")?;
                    if data.is_empty() || data.len() > MAX_IMAGE_BYTES {
                        bail!("sd-server sent no usable file");
                    }
                    return Ok((data, result["images"][0]["generation_info"].as_str().map(Into::into)));
                }
                _ => {
                    cancel.0 = None;
                    bail!("sd-server could not create it: {}", error_text(&job));
                }
            }
        }
    }
}

fn error_text(job: &Value) -> String {
    let error = &job["error"];
    let text = error["message"].as_str().or(error.as_str()).or(job["message"].as_str()).unwrap_or("unknown error");
    text.chars().take(300).collect()
}

fn read_progress(progress: &Value, total: u32, stages: Option<u32>) -> Progress {
    let number = |key: &str| progress[key].as_u64().map(|n| n as u32);
    if let (Some(stages), Some("sampling" | "preparing"), Some(pass @ 1..)) = (stages, progress["stage"].as_str(), number("pass")) {
        // sd-server counts the steps of each part
        let step = (pass - 1) * total / stages + number("completed").unwrap_or(0);
        return Progress { stage: "sampling", step: step.min(total), total, ahead: 0 };
    }
    match progress["stage"].as_str().unwrap_or_default() {
        "sampling" => Progress {
            stage: "sampling",
            step: number("completed").unwrap_or(0),
            total: number("total").unwrap_or(total),
            ahead: 0,
        },
        "vae_decode" | "encoding" => Progress { stage: "finishing", step: total, total, ahead: 0 },
        _ => Progress { stage: "loading", step: 0, total, ahead: 0 },
    }
}

fn in_range(name: &str, value: f64, min: f64, max: f64) -> Result<f64> {
    // Also rejects NaN
    if (min..=max).contains(&value) { Ok(value) } else { bail!("{name} has to be between {min} and {max}") }
}

pub fn is_image(data: &[u8]) -> bool {
    data.starts_with(b"\x89PNG\r\n\x1a\n")
        || data.starts_with(b"\xff\xd8\xff")
        || (data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP"))
}

/// The width and height in the header of a PNG file
fn png_size(data: &[u8]) -> Option<(u32, u32)> {
    let side = |at: usize| Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?));
    (data.starts_with(b"\x89PNG\r\n\x1a\n") && data.get(12..16) == Some(b"IHDR")).then_some((side(16)?, side(20)?))
}

/// Models only work with certain sizes, so the nearest one is used.
pub fn fit_size(width: u32, height: u32, max_pixels: u32) -> Result<(u32, u32)> {
    if ![width, height].iter().all(|side| (MIN_SIDE..=MAX_SIDE).contains(side)) {
        bail!("Width and height have to be from {MIN_SIDE} to {MAX_SIDE}");
    }
    let round = |side: u32| (side + SIDE_STEP / 2) / SIDE_STEP * SIDE_STEP;
    let (width, height) = (round(width), round(height));
    if width * height > max_pixels {
        bail!("The image is too large. At most {:.1} megapixels are possible here", f64::from(max_pixels) / 1e6);
    }
    Ok((width, height))
}

/// Lets sd-server work in a smaller size first and enlarge the result.
fn enlarge(
    body: &mut Value, from: [u32; 2], upscaler: &str, strength: f64, second_steps: Option<u32>, steps: u32, options: &Options,
) -> Result<()> {
    let (from_width, from_height) = fit_size(from[0], from[1], options.max_pixels)?;
    let (width, height) = (body["width"].take(), body["height"].take());
    if u64::from(from_width) > width.as_u64().unwrap_or(0) || u64::from(from_height) > height.as_u64().unwrap_or(0) {
        bail!("Images can only be enlarged, not made smaller");
    }
    body["width"] = json!(from_width);
    body["height"] = json!(from_height);
    body["hires"] = json!({
        "enabled": true, "upscaler": upscaler, "target_width": width, "target_height": height,
        "denoising_strength": strength,
        // Otherwise sd-server does all steps, no matter how little is changed
        "steps": second_steps.unwrap_or((f64::from(steps) * strength).round().max(1.0) as u32),
    });
    Ok(())
}

/// Checks a request and translates it for sd-server.
pub fn build_request(request: &ImageRequest, seed: u32, options: &Options) -> Result<Value> {
    let defaults = &options.defaults;
    let prompt = request.prompt.trim();
    let negative = request.negative_prompt.as_deref().unwrap_or(&defaults.negative_prompt).trim();
    if prompt.is_empty() {
        bail!("The prompt is missing");
    }
    if prompt.chars().count() > MAX_PROMPT_CHARS || negative.chars().count() > MAX_PROMPT_CHARS {
        bail!("The prompt is longer than {MAX_PROMPT_CHARS} characters");
    }

    let (width, height) = (request.width.unwrap_or(defaults.size), request.height.unwrap_or(defaults.size));
    let (width, height) = fit_size(width, height, options.max_pixels)?;

    let steps = if options.fixed_steps { defaults.steps } else { request.steps.unwrap_or(defaults.steps) };
    in_range("The number of steps", steps.into(), 1.0, options.max_steps.into())?;
    let guidance = in_range("Guidance", request.guidance.unwrap_or(defaults.guidance), 0.0, MAX_GUIDANCE)?;
    let sampler = request.sampler.as_ref().unwrap_or(&defaults.sampler);
    let mut sample_params =
        json!({ "sample_steps": steps, "sample_method": sampler, "guidance": { "txt_cfg": guidance } });
    if !options.samplers.contains(sampler) {
        bail!("This node does not have the sampler '{sampler}'");
    }
    if let Some(scheduler) = request.scheduler.as_ref().or(defaults.scheduler.as_ref()) {
        if !options.schedulers.contains(scheduler) {
            bail!("This node does not have the scheduler '{scheduler}'");
        }
        sample_params["scheduler"] = json!(scheduler);
    }

    if request.loras.len() > MAX_LORAS {
        bail!("At most {MAX_LORAS} LoRAs can be combined");
    }
    let mut loras = Vec::new();
    for choice in &request.loras {
        let lora = options.loras.iter().find(|l| l.id == choice.id);
        let lora = lora.ok_or_else(|| anyhow!("This node does not have one of the LoRAs anymore"))?;
        let strength = in_range("The strength of a LoRA", choice.strength, -MAX_LORA_STRENGTH, MAX_LORA_STRENGTH)?;
        loras.push(json!({ "path": lora.file, "multiplier": strength }));
    }

    let mut body = json!({
        "prompt": prompt, "negative_prompt": negative, "width": width, "height": height, "seed": seed,
        "batch_count": 1, "sample_params": sample_params, "lora": loras,
        "output_format": "webp", "output_compression": QUALITY,
        // Otherwise the prompt would be inside every file that is passed on
        "embed_image_metadata": false,
    });
    if width * height > MAX_UNTILED_PIXELS {
        body["vae_tiling_params"] = json!({
            "enabled": true, "tile_size_w": TILE_SIDE, "tile_size_h": TILE_SIDE, "target_overlap": 0.25
        });
    }
    if let Some(image) = &request.init_image {
        let data = BASE64_STANDARD.decode(image).map_err(|_| anyhow!("The start image is damaged"))?;
        if data.len() > MAX_INIT_IMAGE_BYTES || !is_image(&data) {
            bail!("The start image has to be a PNG, JPEG or WebP file of at most 2 MB");
        }
        body["init_image"] = json!(image);
        let strength = in_range("The strength", request.strength.unwrap_or(0.6), 0.0, 1.0)?;
        body["strength"] = json!(strength);
        if let Some([from_width, from_height]) = request.latent_from {
            if !options.latent_scaling || request.mask_image.is_some() {
                bail!("Latent scaling is not possible here");
            }
            // The first pass leaves the image as it is, and the second one changes it at its new size
            body["strength"] = json!(0.0);
            enlarge(&mut body, [from_width, from_height], LATENT_UPSCALER, strength, None, steps, options)?;
        }
    } else if request.latent_from.is_some() {
        bail!("Latent scaling needs a start image");
    }
    if let Some(hires) = &request.hires {
        if request.init_image.is_some() || !options.upscalers.contains(&hires.upscaler) {
            bail!("The high-res fix is not possible here");
        }
        let strength = in_range("The strength of the high-res fix", hires.strength, 0.0, 1.0)?;
        if let Some(steps) = hires.steps {
            in_range("The steps of the high-res fix", steps.into(), 1.0, options.max_steps.into())?;
        }
        enlarge(&mut body, hires.from, &hires.upscaler, strength, hires.steps, steps, options)?;
    }
    if let Some(mask) = &request.mask_image {
        if request.init_image.is_none() {
            bail!("A mask needs a start image");
        }
        let data = BASE64_STANDARD.decode(mask).map_err(|_| anyhow!("The mask is damaged"))?;
        if data.len() > MAX_MASK_BYTES || png_size(&data) != Some((width, height)) {
            bail!("The mask has to be a PNG file of at most 200 KB with the size of the new image");
        }
        body["mask_image"] = json!(mask);
    }
    if request.soft_mask && (request.mask_image.is_none() || !options.soft_masks) {
        bail!("A mask with soft edges is not possible here");
    }
    if !request.reference_images.is_empty() {
        if request.reference_images.len() > options.max_references as usize {
            bail!("This node can use {} reference images", options.max_references);
        }
        for image in &request.reference_images {
            let data = BASE64_STANDARD.decode(image).map_err(|_| anyhow!("A reference image is damaged"))?;
            if data.len() > MAX_REFERENCE_BYTES || !is_image(&data) {
                bail!("Reference images have to be PNG, JPEG or WebP files of at most 500 KB");
            }
        }
        body["ref_images"] = json!(request.reference_images);
    }
    Ok(body)
}

/// The same for a video.
pub fn build_video_request(request: &VideoRequest, seed: u32, options: &Options) -> Result<Value> {
    let (defaults, format) = (&options.defaults, options.video.as_ref());
    let format = format.ok_or_else(|| anyhow!("This node cannot create videos"))?;
    let prompt = request.prompt.trim();
    if prompt.is_empty() {
        bail!("The prompt is missing");
    }
    if prompt.chars().count() > MAX_PROMPT_CHARS {
        bail!("The prompt is longer than {MAX_PROMPT_CHARS} characters");
    }
    let (width, height) = (request.width.unwrap_or(format.width), request.height.unwrap_or(format.height));
    if ![width, height].iter().all(|s| (MIN_VIDEO_SIDE..=MAX_VIDEO_SIDE).contains(s) && s % VIDEO_SIDE_STEP == 0) {
        bail!("Width and height have to be multiples of {VIDEO_SIDE_STEP} of at least {MIN_VIDEO_SIDE}");
    }
    // Memory and time grow with the number of pixels
    if width * height > format.width * format.height {
        bail!("The video is too large. This model can do {}x{}", format.width, format.height);
    }
    let seconds = request.seconds.unwrap_or(format.seconds);
    if !(1..=format.max_seconds).contains(&seconds) {
        bail!("The video can have 1 to {} seconds", format.max_seconds);
    }
    let mut body = json!({
        "prompt": prompt, "negative_prompt": defaults.negative_prompt, "width": width, "height": height, "seed": seed,
        "video_frames": format.frames(seconds), "fps": format.fps,
        "sample_params": {
            "sample_steps": defaults.steps, "sample_method": defaults.sampler,
            "guidance": { "txt_cfg": defaults.guidance }
        },
        "output_format": "webm", "output_compression": VIDEO_QUALITY,
    });
    if let Some(scheduler) = &defaults.scheduler {
        body["sample_params"]["scheduler"] = json!(scheduler);
    }
    if format.vae_tiles {
        body["vae_tiling_params"] = json!({
            "enabled": true, "tile_size_w": 256, "tile_size_h": 256, "target_overlap": 0.25
        });
    }
    if request.end_image.is_some() && request.start_image.is_none() {
        bail!("An end image needs a start image");
    }
    for (name, image) in [("init_image", &request.start_image), ("end_image", &request.end_image)] {
        if let Some(image) = image {
            let data = BASE64_STANDARD.decode(image).map_err(|_| anyhow!("The start or end image is damaged"))?;
            if data.len() > MAX_FRAME_BYTES || !is_image(&data) {
                bail!("Start and end images have to be PNG, JPEG or WebP files of at most 1 MB");
            }
            body[name] = json!(image);
        }
    }
    Ok(body)
}

/// The folder of a node for sd-server
pub fn node_dir(node_dir: &Path) -> PathBuf {
    node_dir.join("sd")
}
