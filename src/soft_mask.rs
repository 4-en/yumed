//! Masks with soft edges. sd-server turns every mask into black and white, so new content ends at a hard edge. But it
//! runs each request as a script, and returns that script with the result. This changes the lines about the mask, so
//! that the area that may change grows during the steps: where the mask is dark, only the last steps change something.
//! New content then continues what is around it, instead of being cut off.
//!
//! Mixing the old and the new content by the grey of the mask would be simpler, but leaves both visible, like ghosts.

use serde_json::{json, Map, Value};

/// How often the area grows. More makes no visible difference.
const MAX_STAGES: u32 = 8;
/// For a first run that only has to return the script. Unusual numbers, to find them if the script contains them.
pub const PROBE_SIZE: (u32, u32) = (320, 256);

/// The request that returns the script: the same, but with as little work as possible
pub fn probe(body: &Value, is_full_size: bool) -> Value {
    let mut probe = body.clone();
    probe["sample_params"]["sample_steps"] = json!(1);
    if !is_full_size {
        (probe["width"], probe["height"]) = (json!(PROBE_SIZE.0), json!(PROBE_SIZE.1));
    }
    probe
}

/// Whether the script only works in the size of the probe, for example because it has reference images.
pub fn has_fixed_size(script: &str) -> bool {
    let main = script.split_once("\nfn main(").map_or(script, |(_, main)| main);
    [PROBE_SIZE.0, PROBE_SIZE.1].iter().any(|side| {
        main.split(|c: char| !c.is_ascii_digit()).any(|number| number.parse() == Ok(*side))
    })
}

pub fn stages(steps: u32) -> u32 {
    steps.clamp(1, MAX_STAGES)
}

/// The script with a soft mask, or `None` if it does not look as expected, such as with another version of sd-server.
/// Texts from the request are in quotes and have no line breaks, so they cannot be mistaken for a line of the script.
pub fn soften(script: &str, body: &Value, quality: u32) -> Option<String> {
    let steps = u32::try_from(body["sample_params"]["sample_steps"].as_u64()?).ok()?;
    let mut settings = vec![("steps", steps.into()), ("width", body["width"].as_u64()?), ("height", body["height"].as_u64()?)];
    let (mut has_main, mut has_mask, mut has_sample, mut has_result) = (false, false, false, false);
    let mut lines: Vec<String> = Vec::new();
    for line in script.lines() {
        if let Some(names) = line.strip_prefix("fn main(").and_then(|rest| rest.strip_suffix(") {")) {
            let names: Vec<&str> = names.split(", ").collect();
            // Jobs with a script get files instead of images
            let files: Vec<String> = names.iter().map(|name| format!("{name}_file")).collect();
            lines.push(format!("fn main({}) {{", files.join(", ")));
            lines.extend(names.iter().map(|name| format!("    {name} = image::decode({name}_file)")));
            has_main = true;
        } else if let Some(mask) = line.strip_prefix("    mask_pixels = tensor::threshold(").and_then(|l| l.strip_suffix(", threshold = 0.5)")) {
            lines.push(format!("    mask_pixels = {mask}"));
            has_mask = true;
        } else if let Some(options) = line.strip_prefix("    latent = sample(start, sigmas, ").and_then(|l| l.strip_suffix(", denoise_mask = mask_latent)")) {
            lines.push("    step_count = tensor::numel(sigmas) - 1".into());
            let (count, mut last) = (stages(steps), "start".to_string());
            for i in 0..count {
                let name = if i + 1 == count { "latent".to_string() } else { format!("latent_{i}") };
                let threshold = 1.0 - (f64::from(i) + 0.5) / f64::from(count);
                lines.push(format!(
                    "    {name} = sample({last}, sigmas[math::floor(step_count * {i} / {count}):math::floor(step_count * {} / {count}) + 1], \
                     {options}, denoise_mask = tensor::threshold(mask_latent, threshold = {threshold}))",
                    i + 1
                ));
                last = name;
            }
            has_sample = true;
        } else if line == "    return {image = image, latent = latent}" {
            // Without the empty metadata, the file would contain the prompt
            lines.push(format!("    return image::encode(image::to_u8(image), format = \"webp\", quality = {quality}, metadata = \"\")"));
            has_result = true;
        } else if let Some(at) = settings.iter().position(|(name, _)| !has_main && line.starts_with(&format!("    {name} = "))) {
            let (name, value) = settings.remove(at);
            lines.push(format!("    {name} = {value}"));
        } else {
            lines.push(line.into());
        }
    }
    (has_main && has_mask && has_sample && has_result && settings.is_empty()).then(|| lines.join("\n") + "\n")
}

/// The files for `soften`, by the names that sd-server gives them.
pub fn inputs(body: &Value) -> Value {
    let mut files = Map::new();
    let mut add = |name: String, value: &Value| {
        files.insert(format!("{name}_file"), json!({ "type": "bytes", "value": value }));
    };
    add("input_image".into(), &body["init_image"]);
    add("input_mask".into(), &body["mask_image"]);
    for (i, image) in body["ref_images"].as_array().into_iter().flatten().enumerate() {
        add(format!("reference_{i}"), image);
    }
    files.into()
}
