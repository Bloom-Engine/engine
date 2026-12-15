//! `bloom-cook shaders`: a pack of cooked shaders from recorded requests, over `bgpu`'s
//! `gpu::cook` (RFC 0004, section 4).
//!
//! ```text
//! bloom-cook shaders --target vulkan|metal|d3d12 --requests <folder>[,<folder>...] \
//!     --out <pack> --about "<which run asked>" [--variants L] [--systems L] [--models L] [--salt S]
//!     [--dxc-folder <folder>]
//! ```
//!
//! A run with `BLOOM_COOK_RECORD=<folder>` records the requests. `--about` ships in the pack: no
//! names of people, computers or folders. Vulkan needs `spirv-val` on `PATH`, Metal Xcode's
//! `xcrun`, Direct3D 12 DXC; this tool must be built for the backend it cooks for: with
//! `--features shader-cook` for Vulkan, on a Mac for Metal, with `--features d3d12-backend` on
//! Windows for Direct3D 12.

use bloom_shared::gpu::cook::{self, CookTarget};
use std::path::PathBuf;

pub fn shaders_command(args: &[String]) -> Result<String, String> {
    let mut target = None;
    let (mut requests, mut out, mut about) = (None, None, None);
    let (mut variants, mut systems, mut models, mut salt) = (None, None, None, None);
    let mut dxc_folder = None;
    let mut at = 0;
    while at < args.len() {
        let value = || {
            args.get(at + 1)
                .cloned()
                .ok_or(format!("{} wants a value", args[at]))
        };
        match args[at].as_str() {
            "--target" => target = Some(value()?),
            "--requests" => requests = Some(value()?),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--about" => about = Some(value()?),
            "--variants" => variants = Some(value()?),
            "--systems" => systems = Some(value()?),
            "--models" => models = Some(value()?),
            "--salt" => salt = Some(value()?),
            "--dxc-folder" => dxc_folder = Some(PathBuf::from(value()?)),
            other => return Err(format!("shaders: unknown argument {other}")),
        }
        at += 2;
    }
    let target = match target.as_deref() {
        Some("vulkan") => CookTarget::Vulkan { variants },
        Some("metal") => CookTarget::Metal { systems, salt },
        Some("d3d12") => CookTarget::D3d12 { models, dxc_folder },
        _ => return Err("shaders: --target vulkan, metal or d3d12".into()),
    };
    let requests = requests.ok_or("shaders: --requests <folder>")?;
    let out = out.ok_or("shaders: --out <pack>")?;
    let about = about.ok_or("shaders: --about \"<which run asked>\"")?;
    let folders: Vec<&str> = requests.split(',').collect();
    let requests = cook::requests_in(&folders).map_err(|e| e.to_string())?;
    let mut file = std::fs::File::create(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let summary = cook::pack(&target, &requests, &about, &mut file).map_err(|e| e.to_string())?;
    let mut said = format!("{}; pack {}", summary.said, out.display());
    for line in &summary.refused {
        said.push_str(&format!("\n  {line}"));
    }
    if summary.refused.is_empty() {
        return Ok(said);
    }
    Err(format!(
        "{said}\n{} modules were refused",
        summary.refused.len()
    ))
}
