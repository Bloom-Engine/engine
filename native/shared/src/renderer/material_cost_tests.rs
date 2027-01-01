//! The round of `BLOOM_MATERIAL_COST` without a GPU: which material is left out when, what the
//! table says, and how a material is named. That a material left out is not drawn, and the others
//! are, is in `opaque_material_pass_tests.rs`.

use super::*;
use crate::renderer::perf_ab::place;

const FROM: u32 = 100;
/// Frames of an entry, and of one of its windows.
const BLOCK: u32 = 320;
const WINDOW: u32 = 40;

fn drawing(materials: &[MaterialHandle]) -> Frame {
    materials
        .iter()
        .map(|&material| {
            let drawn = Drawn {
                draws: 2,
                instances: 10 * u64::from(material),
                triangles: 1000,
            };
            (Target::Material(material), drawn)
        })
        .collect()
}

/// The finished rounds and what was left out in each frame, of `frames` frames that draw
/// `drawn(frame)` and take 10 ms less what `cost` says of the material left out.
fn run(
    frames: u32,
    drawn: impl Fn(u32) -> Vec<MaterialHandle>,
    cost: impl Fn(u32, MaterialHandle) -> f64,
) -> (Vec<Round>, Vec<Option<MaterialHandle>>) {
    let mut sweep = Sweep::new();
    let (mut rounds, mut left_out) = (Vec::new(), Vec::new());
    for frame in 0..frames {
        let place = place(frame, FROM);
        let step = sweep.frame(place, &drawing(&drawn(frame)));
        rounds.extend(step.finished);
        let material = step.left_out.map(handle);
        left_out.push(material);
        if let Some(place) = place {
            let saved = material.map_or(0.0, |material| cost(frame, material));
            sweep.record(place, 10.0 - saved, 1.0, None);
        }
    }
    (rounds, left_out)
}

fn handle(target: Target) -> MaterialHandle {
    match target {
        Target::Material(material) => material,
        model => panic!("{model:?} is no custom material"),
    }
}

fn materials(round: &Round) -> Vec<Option<MaterialHandle>> {
    let targets = round.entries.iter().map(|entry| entry.target);
    targets.map(|target| target.map(handle)).collect()
}

fn plain(round: &Round) -> String {
    round.table(
        |target| {
            let material = handle(target).to_string();
            let source = format!("source {material}");
            (material, "opaque".to_string(), source)
        },
        Some("main_hdr_pass"),
    )
}

#[test]
fn each_material_has_a_balanced_block_after_the_control() {
    let (rounds, left_out) = run(FROM + 3 * BLOCK + 1, |_| vec![4, 7], |_, _| 1.0);
    assert!(left_out[..FROM as usize].iter().all(Option::is_none));
    for (entry, material) in [None, Some(4), Some(7)].into_iter().enumerate() {
        for window in 0..8 {
            let start = FROM + entry as u32 * BLOCK + window * WINDOW;
            // on, off, off, on
            let expected = material.filter(|_| matches!(window % 4, 1 | 2));
            for frame in [start, start + WINDOW - 1] {
                assert_eq!(left_out[frame as usize], expected, "frame {frame}");
            }
        }
    }
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].number, 1);
    assert_eq!(materials(&rounds[0]), [None, Some(4), Some(7)]);
}

#[test]
fn a_drift_cancels_and_the_control_shows_it() {
    // 0.01 ms a frame, on top of what the material costs
    let mut sweep = Sweep::new();
    let mut finished = None;
    for frame in 0..=FROM + 2 * BLOCK {
        let place = place(frame, FROM);
        let step = sweep.frame(place, &drawing(&[1]));
        finished = finished.or(step.finished);
        if let Some(place) = place {
            let saved = if step.left_out.is_some() { 2.0 } else { 0.0 };
            sweep.record(place, 50.0 + 0.01 * f64::from(frame) - saved, 1.0, None);
        }
    }
    let round = finished.expect("a round");
    for (entry, expected) in round.entries.iter().zip([0.0, 2.0]) {
        let cost = entry.block.as_ref().unwrap().cost_of_on().unwrap();
        assert!((cost.mean - expected).abs() < 1e-9, "{}", cost.mean);
        // the pairs are 40 frames apart, one way and the other
        assert!((cost.least - (expected - 0.4)).abs() < 1e-9);
        assert!((cost.most - (expected + 0.4)).abs() < 1e-9);
    }
}

#[test]
fn the_table_has_the_dearest_first() {
    let cost = |_: u32, material: MaterialHandle| [0.5, 3.0, -0.25][material as usize - 1];
    let (rounds, _) = run(FROM + 4 * BLOCK + 1, |_| vec![1, 2, 3], cost);
    let table = plain(&rounds[0]);
    let lines: Vec<&str> = table.lines().collect();
    assert_eq!(
        lines[0],
        "bloom material-cost round 1: 3 materials, GPU ms saved by leaving each out of a frame of 10.000"
    );
    let first: Vec<_> = lines[1..6]
        .iter()
        .map(|line| line.split_whitespace().next().unwrap())
        .collect();
    assert_eq!(first, ["material", "2", "1", "control", "3"]);
    assert_eq!(
        lines[2].split_whitespace().collect::<Vec<_>>(),
        ["2", "opaque", "2", "20", "1000", "3.000", "3.000", "3.000", "source", "2"]
    );
    assert_eq!(
        lines[4].split_whitespace().collect::<Vec<_>>()[..8],
        ["control", "-", "-", "-", "-", "0.000", "0.000", "0.000"]
    );
    assert!(lines[6].starts_with("Lower bounds"));
    assert_eq!(lines.len(), 7);
}

#[test]
fn an_entry_without_a_time_comes_last() {
    let mut sweep = Sweep::new();
    let mut finished = None;
    for frame in 0..=FROM + 2 * BLOCK {
        let place = place(frame, FROM);
        finished = finished.or(sweep.frame(place, &drawing(&[1])).finished);
        // the control alone is timed
        if let Some(place) = place.filter(|place| place.block == 0) {
            sweep.record(place, 10.0, 1.0, None);
        }
    }
    let table = plain(&finished.expect("a round"));
    let lines: Vec<&str> = table.lines().collect();
    assert!(lines[2].trim_start().starts_with("control"));
    assert!(
        lines[3].ends_with("-        -        -  source 1"),
        "{table}"
    );
}

#[test]
fn a_material_that_appears_later_joins_the_next_round() {
    // 5 from the middle of the first round on; 1 draws no more after it
    let drawn = |frame| match frame {
        frame if frame < FROM + BLOCK => vec![1, 2],
        frame if frame < FROM + 3 * BLOCK => vec![1, 2, 5],
        _ => vec![2, 5],
    };
    // rounds of 3, 4 and 3 entries
    let (rounds, _) = run(FROM + 10 * BLOCK + 1, drawn, |_, _| 1.0);
    let listed: Vec<_> = rounds.iter().map(materials).collect();
    assert_eq!(
        listed,
        [
            vec![None, Some(1), Some(2)],
            vec![None, Some(1), Some(2), Some(5)],
            vec![None, Some(2), Some(5)],
        ]
    );
    assert_eq!(rounds[1].entries[1].drawn, Drawn::default(), "drew nothing");
    assert_eq!(rounds[1].entries[3].drawn.instances, 50);
    assert_eq!([1, 2, 3], [0, 1, 2].map(|round| rounds[round].number));
}

#[test]
fn a_frame_without_materials_measures_the_control_alone() {
    let (rounds, left_out) = run(FROM + 2 * BLOCK + 1, |_| vec![], |_, _| 1.0);
    assert!(left_out.iter().all(Option::is_none));
    assert_eq!(rounds.len(), 2);
    assert_eq!(materials(&rounds[1]), [None]);
}

#[test]
fn a_material_is_named_by_its_handle_file_or_hash() {
    let wgsl = "#include \"material_abi.wgsl\"\n// bloom: reads_impulse\n// ----\n  /// Wind.\n";
    let mut source = Source::new(wgsl);
    assert_eq!(source.comment.as_deref(), Some("Wind."));
    let hash = format!("#{:08x}", source.hash);
    assert_eq!(source.text(), format!("{hash} \"Wind.\""));
    assert!(is_named(&hash, 3, Some(&source)));
    assert!(!is_named("grass", 3, Some(&source)));
    source.file = Some("grass.wgsl".to_string());
    assert!(is_named("grass", 3, Some(&source)) && is_named("grass.wgsl", 3, Some(&source)));
    assert!(!is_named("gras", 3, Some(&source)) && !is_named("#0", 3, Some(&source)));
    assert!(is_named("3", 3, None) && !is_named("3", 13, Some(&source)));
    assert_ne!(Source::new("// Wind").hash, source.hash);
}

#[test]
fn a_reloaded_material_has_its_new_source_and_its_old_file() {
    let mut cost = MaterialCost::default();
    cost.sources.insert(3, Source::new("// Wind"));
    cost.compiled_from(3, std::path::Path::new("shaders/grass.wgsl"));
    cost.listed.extend([3, 4]);
    cost.held_against = Some(2);
    let old = cost.sources[&3].text();

    // Nothing was compiled under the temporary handle: all stays as it was.
    cost.reloaded(3, 9);
    assert_eq!(cost.sources[&3].text(), old);
    assert!(cost.listed.contains(&3));
    assert_eq!(cost.held_against, Some(2));

    let edited = Source::new("// Storm");
    let hash = format!("#{:08x}", edited.hash);
    cost.sources.insert(9, edited);
    cost.reloaded(3, 9);
    let source = &cost.sources[&3];
    assert_eq!(source.text(), format!("grass.wgsl {hash} \"Storm\""));
    assert!(is_named(&hash, 3, Some(source)) && is_named("grass", 3, Some(source)));
    assert!(!cost.sources.contains_key(&9));
    assert!(!cost.listed.contains(&3) && cost.listed.contains(&4));
    assert_eq!(cost.held_against, None);
}

#[test]
fn the_tags_are_picked_out_of_the_lists() {
    let tags = "ssgi, material:3 ,material:grass,material_pass,material:";
    assert_eq!(names(tags.split(','), TAG), ["3", "grass"]);
    let tags = ["skip:material:3", "material:4", "skip:ssgi"];
    assert_eq!(names(tags.into_iter(), "skip:material:"), ["3"]);
}

#[test]
fn the_round_is_of_all_materials_or_of_those_named() {
    for off in ["", " ", "0", ",", "material:"] {
        assert_eq!(round_of(off), None, "{off:?}");
    }
    let all = round_of("1").unwrap();
    assert!(all.all && all.materials.is_empty() && all.models.is_empty());
    let names = |value| {
        let asked = round_of(value).unwrap();
        assert!(!asked.all && asked.models.is_empty());
        asked.materials
    };
    assert_eq!(names("grass"), ["grass"]);
    assert_eq!(
        names(" 3, grass.wgsl ,,#1f3a9c02,material:1"),
        ["3", "grass.wgsl", "#1f3a9c02", "1"]
    );
    // the material with handle 1 alone
    assert_eq!(names("material:1"), ["1"]);
}

#[test]
fn a_round_takes_cached_models_beside_custom_materials() {
    let asked = round_of("grass, model:crate ,model_material:cloth,model:").unwrap();
    assert!(!asked.all);
    assert_eq!(asked.materials, ["grass"]);
    assert_eq!(asked.models.len(), 2);
    let models = round_of("model:crate").unwrap();
    assert!(!models.all && models.materials.is_empty());

    let targets = [
        Target::Material(3),
        Target::Model(7),
        Target::ModelMaterial(7),
    ];
    let drawn: Frame = targets.map(|target| (target, Drawn::default())).into();
    let mut sweep = Sweep::new();
    let mut turns = Vec::new();
    for frame in 0..FROM + 4 * BLOCK {
        let turn = sweep.frame(place(frame, FROM), &drawn).left_out;
        if turn.is_some() && turns.last() != Some(&turn) {
            turns.push(turn);
        }
    }
    assert_eq!(turns, targets.map(Some));
    let finished = sweep.frame(place(FROM + 4 * BLOCK, FROM), &drawn).finished;
    let describe = |target| (format!("{target:?}"), String::new(), String::new());
    let table = finished.expect("a round").table(describe, None);
    assert!(table.contains("round 1: 3 entries, "), "{table}");
    assert!(table.contains("keeps its depth"), "{table}");
}

#[test]
fn a_name_that_means_no_material_is_found() {
    let mut grass = Source::new("// Wind");
    grass.file = Some("grass.wgsl".to_string());
    let sources = HashMap::from([(3, grass), (4, Source::new("// Never drawn"))]);
    let drew = HashSet::from([3]);
    let names = ["grass", "3", "4", "gras"].map(String::from);
    assert_eq!(unknown(&names, &drew, &sources), ["4", "gras"]);
    assert!(unknown(&[], &drew, &sources).is_empty());
}

#[test]
fn an_unmatched_material_is_listed_with_the_near_name() {
    let mut grass = Source::new("// Wind");
    grass.file = Some("grass.v2.wgsl".to_string());
    for name in ["grass", "grass.v2", "grass.v2.wgsl"] {
        assert!(is_named(name, 3, Some(&grass)), "{name}");
    }
    assert!(!is_named("v2", 3, Some(&grass)));
    let sources = HashMap::from([(3, grass)]);
    let drew = HashSet::from([3]);
    let names = ["grass", "gras", "Grass", "gr", "water"].map(String::from);
    let line = unmatched_line(unmatched_materials(&names, &drew, &sources)).expect("a line");
    let _ = std::io::Write::write_fmt(&mut std::io::stderr(), format_args!("cost names: {line}\n"));
    assert_eq!(
        line,
        "bloom material-cost: NOT MEASURED, no such name has drawn: \
         material:gras (did you mean material:grass?), \
         material:Grass (did you mean material:grass?), material:gr, material:water"
    );

    let mut numbered = Source::new("// Numbered");
    numbered.file = Some("123.wgsl".to_string());
    let sources = HashMap::from([(3, numbered)]);
    let names = ["123x".to_string()];
    let line = unmatched_line(unmatched_materials(&names, &drew, &sources)).expect("a line");
    assert!(!line.ends_with("material:123?)"), "{line}");
}

#[test]
fn the_table_gives_the_pass_beside_the_frame() {
    let mut sweep = Sweep::new();
    let mut finished = None;
    for frame in 0..=FROM + 2 * BLOCK {
        let place = place(frame, FROM);
        let step = sweep.frame(place, &drawing(&[1]));
        finished = finished.or(step.finished);
        if let Some(place) = place {
            let saved = if step.left_out.is_some() { 0.3 } else { 0.0 };
            sweep.record(place, 10.0, 1.0, Some(4.0 - saved));
        }
    }
    let round = finished.expect("a round");
    let table = plain(&round);
    let lines: Vec<&str> = table.lines().collect();
    assert!(
        lines[0].ends_with(" of a frame of 10.000, and of its pass main_hdr_pass of 4.000"),
        "{table}"
    );
    assert!(lines[1].ends_with("greatest     pass    least greatest  source"));
    let row = |name: &str| {
        let is_row = |line: &&&str| line.split_whitespace().next() == Some(name);
        let line = lines.iter().find(is_row).expect("a row");
        line.split_whitespace().skip(5).take(6).collect::<Vec<_>>()
    };
    assert_eq!(
        row("1"),
        ["0.000", "0.000", "0.000", "0.300", "0.300", "0.300"]
    );
    assert_eq!(row("control"), ["0.000"; 6]);
}

#[test]
fn a_frame_counts_for_the_entry_it_was_drawn_in() {
    let mut sweep = Sweep::new();
    let frame = |sweep: &mut Sweep, at: u32| {
        let place = place(FROM + at, FROM).unwrap();
        sweep.frame(Some(place), &drawing(&[1]));
        place
    };
    let first = frame(&mut sweep, BLOCK - 1);
    frame(&mut sweep, BLOCK);
    // the first entry's last frame comes back when the second one's turn has begun
    sweep.record(first, 10.0, 1.0, Some(4.0));
    let mean = |entry: &Entry| perf_ab::mean_on_pass_ms(entry.block.iter());
    assert_eq!(mean(&sweep.entries[0]), Some(4.0));
}
