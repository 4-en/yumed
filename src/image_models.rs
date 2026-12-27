//! Image and video models: the suggested ones, and descriptions of the owner's own files.

use crate::downloader::Downloader;
use crate::hardware::System;
use crate::models::Fit;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use tracing::{info, warn};

/// Ordered by how much they are recommended.
const MODELS: &str = include_str!("../image_models.json");
const VIDEO_MODELS: &str = include_str!("../video_models.json");

pub const CATEGORIES: [&str; 7] = ["general", "photo", "anime", "illustration", "text", "design", "pixel_art"];
pub const PROMPT_STYLES: [&str; 3] = ["natural", "keywords", "booru"];

/// Where the parts of a model come from: `hf:owner/repo/file`, an https address or a local path
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Files {
    /// Everything in one file, like most SDXL models
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diffusion: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_encoder: Option<String>,
    /// Lets the text encoder see pictures. Qwen Image needs it for reference images.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<String>,
    /// The text encoder of Wan
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t5xxl: Option<String>,
    /// Connects the text encoder of LTX with its model
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connectors: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vae: Option<String>,
}

/// Used for everything that a request leaves out.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Defaults {
    pub steps: u32,
    pub guidance: f64,
    pub sampler: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub negative_prompt: String,
    /// Width and height of a square image that suits the model
    #[serde(default = "default_size")]
    pub size: u32,
}

fn default_size() -> u32 {
    1024
}

impl Default for Defaults {
    fn default() -> Self {
        Self { steps: 24, guidance: 5.5, sampler: "euler_a".into(), scheduler: None, negative_prompt: String::new(), size: default_size() }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ImageModel {
    pub id: String,
    pub name: String,
    pub description: String,
    pub source: String,
    pub download_gb: f64,
    pub memory_gb: f64,
    pub license: String,
    pub categories: Vec<String>,
    pub prompt_style: String,
    /// LoRAs only work with the kind of model they were made for
    pub kind: String,
    pub files: Files,
    pub defaults: Defaults,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigmas: Option<String>,
    /// Only for models that create videos
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<VideoFormat>,
}

/// Which videos suit a model
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct VideoFormat {
    /// Of a landscape video. Upright ones have them swapped.
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// Used if a request does not say it, and the most that others can ask for
    pub seconds: u32,
    pub max_seconds: u32,
    /// The number of frames is a multiple of this, plus one
    pub frame_step: u32,
    /// The model stays in the normal memory, and parts of up to this size are moved to the graphics card.
    /// That is a bit slower, but needs less than half of its memory.
    pub max_vram_gb: u32,
    /// Needs less memory at the end. LTX creates black videos with it.
    #[serde(default)]
    pub vae_tiles: bool,
}

impl VideoFormat {
    pub fn frames(&self, seconds: u32) -> u32 {
        (seconds * self.fps).next_multiple_of(self.frame_step) + 1
    }
}

pub fn videos() -> Vec<ImageModel> {
    serde_json::from_str(VIDEO_MODELS).expect("video_models.json is checked by a test")
}

pub fn recommend_video() -> ImageModel {
    videos().swap_remove(0)
}

pub fn all() -> Vec<ImageModel> {
    serde_json::from_str(MODELS).expect("image_models.json is checked by a test")
}

pub fn recommend() -> ImageModel {
    all().swap_remove(0)
}

pub fn fit(model: &ImageModel, system: &System) -> Fit {
    match system.gpu_memory_gb {
        Some(gpu) if model.memory_gb <= gpu => Fit::Good,
        // Parts can stay in the normal memory. Without a known card, it may still be one from AMD or Intel.
        _ if model.memory_gb <= system.ram_gb * 0.6 => Fit::Slow,
        _ => Fit::TooBig,
    }
}

/// What a node needs to know about its model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spec {
    pub files: Files,
    pub defaults: Defaults,
    /// A fixed schedule that some fast models need. It also decides the number of steps.
    pub sigmas: Option<String>,
    pub kind: Option<String>,
    pub lora_dir: Option<PathBuf>,
    /// Only known for suggested models
    pub memory_gb: Option<f64>,
    pub video: Option<VideoFormat>,
    /// How many reference images it takes, if the owner said so
    pub references: Option<u32>,
}

/// How many reference images a model takes. sd-server ignores them for all others.
pub const MAX_REFERENCES: u32 = 4;

impl Spec {
    /// Decided by the names of its files, because nothing else says it.
    pub fn max_references(&self) -> u32 {
        if self.video.is_some() {
            return 0;
        }
        if let Some(count) = self.references {
            return count.min(MAX_REFERENCES);
        }
        let names = [&self.files.diffusion, &self.files.checkpoint].into_iter().flatten();
        let names: String = names.map(|f| f.rsplit(['/', '\\']).next().unwrap_or(f).to_lowercase().replace(['_', '.', ' '], "-")).collect();
        let has = |words: &[&str]| words.iter().any(|w| names.contains(w));
        let takes_them = has(&["flux-2", "flux2", "klein", "kontext"])
            || (self.files.vision.is_some() && has(&["qwen-image-2-1", "qwen-image-edit"]));
        if takes_them { MAX_REFERENCES } else { 0 }
    }

    /// Reads the source of a node: `image:<id>` or `video:<id>` for a suggested model, one checkpoint, or several
    /// settings such as `diffusion=hf:...;text_encoder=path:...;vae=...;steps=8;guidance=1`.
    pub fn parse(source: &str) -> Result<Self> {
        let source = source.trim();
        let mut spec = Self::default();
        let mut settings = source.split(';').map(str::trim).filter(|s| !s.is_empty()).peekable();
        let is_setting = |s: &str| s.split_once('=').is_some_and(|(k, _)| k.chars().all(|c| c.is_ascii_lowercase() || c == '_'));
        if let Some(first) = settings.next_if(|s| !is_setting(s)) {
            let suggested = [("image:", all as fn() -> Vec<ImageModel>), ("video:", videos)]
                .into_iter()
                .find_map(|(prefix, models)| Some((first.strip_prefix(prefix)?, models)));
            if let Some((id, models)) = suggested {
                let model = models().into_iter().find(|m| m.id == id).ok_or_else(|| {
                    anyhow!("This version of yumed does not know the model '{id}'. Please update it")
                })?;
                spec.sigmas = model.sigmas;
                spec.video = model.video;
                spec.files = model.files;
                spec.defaults = model.defaults;
                spec.kind = Some(model.kind);
                spec.memory_gb = Some(model.memory_gb);
            } else {
                spec.files.checkpoint = Some(first.to_string());
            }
        }
        for setting in settings {
            let (key, value) = setting.split_once('=').ok_or_else(|| anyhow!("Expected name=value instead of '{setting}'"))?;
            let text = || Some(value.trim().to_string());
            let invalid = || format!("'{value}' is not a valid value for {key}");
            match key {
                "checkpoint" => spec.files.checkpoint = text(),
                "diffusion" => spec.files.diffusion = text(),
                "text_encoder" => spec.files.text_encoder = text(),
                "vision" => spec.files.vision = text(),
                "vae" => spec.files.vae = text(),
                "loras" => {
                    let path = value.trim();
                    spec.lora_dir = Some(PathBuf::from(path.strip_prefix("path:").unwrap_or(path)));
                }
                "kind" => spec.kind = text(),
                "steps" => spec.defaults.steps = value.trim().parse().with_context(invalid)?,
                "guidance" => spec.defaults.guidance = value.trim().parse().with_context(invalid)?,
                "sampler" => spec.defaults.sampler = value.trim().into(),
                "scheduler" => spec.defaults.scheduler = text(),
                "negative" => spec.defaults.negative_prompt = value.trim().into(),
                "size" => spec.defaults.size = value.trim().parse().with_context(invalid)?,
                "sigmas" => spec.sigmas = text(),
                "references" => spec.references = Some(value.trim().parse().with_context(invalid)?),
                _ => bail!("Unknown setting '{key}' for an image model"),
            }
        }
        if spec.files.checkpoint.is_none() && spec.files.diffusion.is_none() {
            bail!("No image model was chosen");
        }
        if !(1..=crate::sd_manager::MAX_STEPS).contains(&spec.defaults.steps)
            || !(0.0..=crate::sd_manager::MAX_GUIDANCE).contains(&spec.defaults.guidance)
        {
            bail!("The default steps or guidance of the image model are out of range");
        }
        spec.defaults.size = crate::sd_manager::fit_size(spec.defaults.size, spec.defaults.size, crate::sd_manager::MAX_GUEST_PIXELS)?.0;
        Ok(spec)
    }
}

/// The files of a model on this computer
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LocalFiles {
    pub checkpoint: Option<PathBuf>,
    pub diffusion: Option<PathBuf>,
    pub text_encoder: Option<PathBuf>,
    pub vision: Option<PathBuf>,
    pub t5xxl: Option<PathBuf>,
    pub connectors: Option<PathBuf>,
    pub vae: Option<PathBuf>,
}

impl LocalFiles {
    pub fn all(&self) -> impl Iterator<Item = &PathBuf> {
        [&self.checkpoint, &self.diffusion, &self.text_encoder, &self.vision, &self.t5xxl, &self.connectors, &self.vae]
            .into_iter()
            .flatten()
    }
}

pub async fn download(files: &Files, work_dir: &Path, downloader: &Downloader) -> Result<LocalFiles> {
    let dir = work_dir.join("models").join("image");
    let mut local = LocalFiles::default();
    for (source, target) in [
        (&files.checkpoint, &mut local.checkpoint),
        (&files.diffusion, &mut local.diffusion),
        (&files.text_encoder, &mut local.text_encoder),
        (&files.vision, &mut local.vision),
        (&files.t5xxl, &mut local.t5xxl),
        (&files.connectors, &mut local.connectors),
        (&files.vae, &mut local.vae),
    ] {
        if let Some(source) = source {
            *target = Some(resolve(source, &dir, downloader).await?);
        }
    }
    Ok(local)
}

/// The address of a file and where it is kept. Files have the same name in many repositories, so
/// the folders are kept too.
pub fn remote_file(source: &str) -> Result<Option<(String, PathBuf)>> {
    if let Some(rest) = source.strip_prefix("hf:") {
        let is_normal = Path::new(rest).components().all(|c| matches!(c, Component::Normal(_)));
        let mut parts = rest.splitn(3, '/');
        return match (parts.next(), parts.next(), parts.next()) {
            (Some(owner), Some(repo), Some(file)) if is_normal && !rest.contains('\\') => Ok(Some((
                format!("https://huggingface.co/{owner}/{repo}/resolve/main/{file}"),
                PathBuf::from(rest),
            ))),
            _ => bail!("Expected hf:owner/repository/file instead of '{source}'"),
        };
    }
    if source.starts_with("https://") || source.starts_with("http://") {
        let name = source.split(['?', '#']).next().and_then(|s| s.rsplit('/').next()).unwrap_or_default();
        let name: String = name.chars().filter(|c| c.is_ascii_alphanumeric() || "-_.".contains(*c)).collect();
        let hash = hex::encode(&Sha256::digest(source)[..6]);
        return Ok(Some((source.to_string(), PathBuf::from("url").join(format!("{hash}-{name}")))));
    }
    Ok(None)
}

pub async fn resolve(source: &str, dir: &Path, downloader: &Downloader) -> Result<PathBuf> {
    let Some((url, file)) = remote_file(source)? else {
        let path = PathBuf::from(source.strip_prefix("path:").unwrap_or(source));
        // sd-server runs in another folder
        return std::fs::canonicalize(&path).map_err(|_| anyhow!("The model file {} does not exist", path.display()));
    };
    let path = dir.join(file);
    if !path.is_file() {
        info!("Downloading {} to {}...", url, path.display());
        downloader
            .download_file(&url, &path)
            .await
            .map_err(|e| anyhow!("Could not download the model from {}: {}", url, e))?;
    }
    Ok(path)
}

/// The start of a safetensors file: names of its parts, and what its creator wrote about it.
fn safetensors_header(path: &Path) -> Option<Value> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut length = [0; 8];
    file.read_exact(&mut length).ok()?;
    let length = u64::from_le_bytes(length);
    if length > 100_000_000 {
        return None;
    }
    let mut header = vec![0; length as usize];
    file.read_exact(&mut header).ok()?;
    serde_json::from_slice(&header).ok()
}

fn kind_in_text(text: &str) -> Option<&'static str> {
    let text = text.to_lowercase().replace(['_', '.', ' '], "-");
    let has = |words: &[&str]| words.iter().any(|w| text.contains(w));
    Some(match () {
        _ if has(&["qwen-image-2-1", "qwen-image-2", "qwen-2-1"]) => "qwen-image-2.1",
        _ if has(&["qwen-image", "qwen-edit"]) => "qwen-image",
        _ if has(&["zimage", "z-image"]) => "z-image",
        _ if has(&["flux2-klein-4b", "flux-2-klein-4b", "klein-4b"]) => "flux2-klein-4b",
        _ if has(&["flux2-klein-9b", "flux-2-klein-9b", "klein-9b"]) => "flux2-klein-9b",
        _ if has(&["sdxl", "stable-diffusion-xl"]) => "sdxl",
        _ if has(&["sd-v1", "sd-1-5", "sd1", "stable-diffusion-v1"]) => "sd1",
        _ => return None,
    })
}

/// What kind of model a file is or was made for, if that can be found out.
pub fn kind_of_file(path: &Path) -> Option<String> {
    if let Some(header) = safetensors_header(path) {
        let info = &header["__metadata__"];
        let known = ["modelspec.architecture", "ss_base_model_version"]
            .iter()
            .find_map(|key| info[key].as_str().and_then(kind_in_text));
        if let Some(kind) = known {
            return Some(kind.into());
        }
        let has_part = |start: &str| header.as_object().is_some_and(|h| h.keys().any(|k| k.starts_with(start)));
        if has_part("conditioner.embedders.1.") {
            return Some("sdxl".into());
        }
        if has_part("cond_stage_model.transformer.") {
            return Some("sd1".into());
        }
    }
    kind_in_text(&path.file_name()?.to_string_lossy()).map(Into::into)
}

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Lora {
    /// Stands for the file in requests, so that they never contain a path
    pub id: String,
    pub name: String,
    #[serde(skip)]
    pub file: String,
}

/// The LoRAs in a folder that can work with this kind of model. Those that don't say are included.
pub fn loras(dir: &Path, kind: Option<&str>) -> Vec<Lora> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        warn!("The LoRA folder {} cannot be read", dir.display());
        return Vec::new();
    };
    let mut loras: Vec<Lora> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && path.extension().is_some_and(|e| e == "safetensors" || e == "gguf"))
        .filter(|path| match (kind, kind_of_file(path)) {
            (Some(wanted), Some(found)) => wanted == found,
            _ => true,
        })
        .filter_map(|path| {
            let file = path.file_name()?.to_str()?.to_string();
            let id = hex::encode(&Sha256::digest(&file)[..8]);
            Some(Lora { id, name: path.file_stem()?.to_str()?.to_string(), file })
        })
        .collect();
    loras.sort_by_key(|lora| lora.name.to_lowercase());
    loras
}
