//! Suggested models, and which of them suit this computer.

use crate::hardware::System;
use serde::{Deserialize, Serialize};

/// Lets yumed choose the model when the node starts for the first time.
pub const AUTOMATIC: &str = "auto";

/// Ordered from small to large. The web app has a copy in web/src/lib/models.json.
const MODELS: &str = include_str!("../models.json");

/// Without a graphics card, larger models answer too slowly to be a good suggestion.
const MAX_CPU_DOWNLOAD_GB: f64 = 3.0;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub description: String,
    pub source: String,
    /// The file that lets it see pictures, if it can
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<String>,
    pub download_gb: f64,
    /// Graphics memory it needs, including a normal conversation
    pub memory_gb: f64,
    /// For models that keep a large part in normal memory: how much of that they need too
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_gb: Option<f64>,
    pub license: String,
    /// Options for llama-server. Thinking is off for small models, which often do not find an end.
    pub args: Vec<String>,
    /// For models that would otherwise search the web for every message, even a greeting
    pub checks_before_search: bool,
    /// Never chosen automatically, because it is only right for some people
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub only_by_choice: bool,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Fit {
    Good,
    /// Works, but at least partly on the CPU
    Slow,
    TooBig,
}

pub fn all() -> Vec<Model> {
    serde_json::from_str(MODELS).expect("models.json is checked by a test")
}

/// Splits `path:/model.gguf;vision=path:/mmproj.gguf` into the model and the file that lets it see pictures.
pub fn split_vision(source: &str) -> (&str, Option<&str>) {
    match source.split_once(";vision=") {
        Some((model, vision)) => (model.trim(), Some(vision.trim()).filter(|v| !v.is_empty())),
        None => (source, None),
    }
}

/// The suggested model with this source, if it is one.
pub fn find(source: &str) -> Option<Model> {
    all().into_iter().find(|m| m.source == source)
}

pub fn fit(model: &Model, system: &System) -> Fit {
    // The rest is for the system and other programs
    let usable_ram = system.ram_gb * 0.6;
    if let Some(ram) = model.ram_gb {
        let has_ram = ram <= usable_ram;
        return match system.gpu_memory_gb {
            // Several cards can hold all of it
            Some(gpu) if model.memory_gb + ram <= gpu => Fit::Good,
            Some(gpu) if model.memory_gb <= gpu && has_ram => Fit::Good,
            _ if model.memory_gb + ram <= system.gpu_memory_gb.unwrap_or(0.0) + usable_ram => Fit::Slow,
            _ => Fit::TooBig,
        };
    }
    match system.gpu_memory_gb {
        Some(gpu) if model.memory_gb <= gpu => Fit::Good,
        None if model.download_gb <= MAX_CPU_DOWNLOAD_GB && model.memory_gb <= usable_ram => Fit::Good,
        _ if model.memory_gb <= usable_ram => Fit::Slow,
        _ => Fit::TooBig,
    }
}

/// The largest model that runs well and can be downloaded, or else the smallest one.
pub fn recommend(system: &System) -> Model {
    let mut models = all();
    // llama.cpp and the CUDA libraries need space too
    let has_space = |m: &Model| system.free_disk_gb.is_none_or(|free| m.download_gb + 3.0 <= free);
    let best = models.iter().rposition(|m| !m.only_by_choice && fit(m, system) == Fit::Good && has_space(m)).unwrap_or(0);
    models.swap_remove(best)
}
