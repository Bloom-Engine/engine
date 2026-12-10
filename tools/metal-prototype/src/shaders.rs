use crate::{pass::compile, shader};
use naga::ShaderStage;
use objc2_metal::MTLDevice;
use std::collections::BTreeMap;

pub fn run(dir: &str) {
    let device = objc2_metal::MTLCreateSystemDefaultDevice().expect("a Metal device");
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|f| f.unwrap().path())
        .filter(|f| f.extension().is_some_and(|e| e == "wgsl"))
        .collect();
    files.sort();
    let (mut modules, mut entries, mut groups, mut direct, mut sizes) = (0, 0, 0, 0, 0);
    let mut stages = BTreeMap::new();
    let mut failures: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for file in &files {
        let name = file.file_stem().unwrap().to_string_lossy().into_owned();
        let wgsl = std::fs::read_to_string(file).unwrap();
        // Direct bindings first: a failure there is not the argument buffers'.
        for wrapped in [false, true] {
            let how = if wrapped {
                "argument buffers"
            } else {
                "direct"
            };
            match shader::translate(&wgsl, wrapped) {
                Err(e) => {
                    let first = e.lines().next().unwrap_or_default().to_string();
                    failures
                        .entry(format!("{how}, translation: {first}"))
                        .or_default()
                        .push(name.clone());
                    break;
                }
                Ok(list) => {
                    modules += usize::from(wrapped);
                    for entry in list {
                        if wrapped {
                            entries += 1;
                            groups += entry.groups.len();
                            direct += entry.direct_groups.len();
                            sizes += usize::from(entry.sizes_buffer);
                            *stages
                                .entry(match entry.stage {
                                    ShaderStage::Vertex => "vertex",
                                    ShaderStage::Fragment => "fragment",
                                    ShaderStage::Compute => "compute",
                                    _ => "other",
                                })
                                .or_insert(0) += 1;
                        }
                        // A compute pipeline is also compiled for this GPU; a library is not.
                        let built = objc2::rc::autoreleasepool(|_| {
                            let function = compile(&device, &entry)?;
                            if entry.stage == ShaderStage::Compute {
                                device
                                    .newComputePipelineStateWithFunction_error(&function)
                                    .map_err(|e| {
                                        format!("pipeline: {}", e.localizedDescription())
                                    })?;
                            }
                            Ok::<_, String>(())
                        });
                        if let Err(e) = built {
                            let line = e.lines().find(|l| l.contains("error:")).unwrap_or(&e);
                            let line = line.split("error:").last().unwrap().trim().to_string();
                            failures
                                .entry(format!("{how}, Metal: {line}"))
                                .or_default()
                                .push(format!("{name}:{}", entry.name));
                        }
                    }
                }
            }
        }
    }
    println!(
        "{} files, {modules} translated, {entries} entry points {stages:?}",
        files.len()
    );
    println!("{groups} groups as argument buffers, {direct} left direct, {sizes} entry points need buffer sizes");
    for (what, who) in &failures {
        println!(
            "{:4}  {what}\n        {}",
            who.len(),
            who[..who.len().min(4)].join(", ")
        );
    }
    println!("{} kinds of failure", failures.len());
}
