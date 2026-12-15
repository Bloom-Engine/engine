use super::*;

fn device(name: &str, major: u32, minor: u32, swapchain: bool) -> ProbedDevice {
    ProbedDevice {
        name: name.into(),
        vendor_id: 0x5143,
        device_id: 0x6060,
        driver_version: 0,
        api_version: (major << 22) | (minor << 12),
        swapchain,
    }
}

fn reason(v: &Verdict) -> Option<Reason> {
    match v {
        Verdict::Supported => None,
        Verdict::Unsupported { reason, .. } => Some(*reason),
    }
}

#[test]
fn each_guard_refuses_with_its_reason() {
    assert_eq!(reason(&verdict(&Probe::NoLoader)), Some(Reason::NoVulkan));
    let loader_1_0 = verdict(&Probe::LoaderVersion(1 << 22));
    assert_eq!(reason(&loader_1_0), Some(Reason::Below11));
    assert_eq!(loader_1_0.found(), Some("Vulkan 1.0 only"));
    let refused = verdict(&Probe::InstanceRefused("ERROR_INCOMPATIBLE_DRIVER".into()));
    assert_eq!(reason(&refused), Some(Reason::NoVulkan));
    assert_eq!(
        reason(&verdict(&Probe::Devices(vec![]))),
        Some(Reason::NoVulkan)
    );
    let old = verdict(&Probe::Devices(vec![device("Adreno 405", 1, 0, true)]));
    assert_eq!(reason(&old), Some(Reason::Below11));
    assert_eq!(old.found(), Some("Vulkan 1.0 only (Adreno 405)"));
    let headless = verdict(&Probe::Devices(vec![device("Mali", 1, 1, false)]));
    assert_eq!(reason(&headless), Some(Reason::NoSwapchain));
}

#[test]
fn a_1_1_device_with_a_swapchain_is_supported() {
    let one = Probe::Devices(vec![device("Adreno 618", 1, 1, true)]);
    assert_eq!(verdict(&one), Verdict::Supported);
    // One good device is enough, whatever the others are.
    let mixed = Probe::Devices(vec![device("old", 1, 0, true), device("new", 1, 3, true)]);
    assert_eq!(verdict(&mixed), Verdict::Supported);
    assert_eq!(verdict(&mixed).sentence(), None);
}

#[test]
fn the_sentence_is_the_minimum_one() {
    let sentence = verdict(&Probe::NoLoader).sentence().unwrap();
    assert_eq!(
        sentence,
        crate::minimum::below(crate::minimum::VULKAN, "no Vulkan graphics driver")
    );
}

#[test]
fn the_marker_refuses_after_two_starts_of_one_build_and_a_new_build_retries() {
    let first = on_launch(None, "42");
    assert_eq!(
        first,
        Launch::Probe {
            marker: "1 42\n".into()
        }
    );
    let second = on_launch(Some("1 42\n"), "42");
    assert_eq!(
        second,
        Launch::Probe {
            marker: "2 42\n".into()
        }
    );
    assert_eq!(on_launch(Some("2 42\n"), "42"), Launch::Refuse);
    // A new build starts the count again.
    assert_eq!(
        on_launch(Some("2 42\n"), "43"),
        Launch::Probe {
            marker: "1 43\n".into()
        }
    );
    // A build name with spaces, and a marker that cannot be read, count from nothing.
    assert_eq!(
        on_launch(Some("1 1.2 (7)\n"), "1.2 (7)"),
        Launch::Probe {
            marker: "2 1.2 (7)\n".into()
        }
    );
    assert_eq!(
        on_launch(Some("garbage"), "42"),
        Launch::Probe {
            marker: "1 42\n".into()
        }
    );
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("bloom-verdict-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn check_clears_the_marker_after_a_probe_and_keeps_it_while_refusing() {
    let dir = scratch("check");
    let good = || Probe::Devices(vec![device("Adreno 618", 1, 1, true)]);
    // A probe that returns leaves no marker, whatever it found.
    assert_eq!(check(&dir, "42", good), Verdict::Supported);
    assert!(!dir.join(MARKER).exists());
    assert_eq!(
        reason(&check(&dir, "42", || Probe::NoLoader)),
        Some(Reason::NoVulkan)
    );
    assert!(!dir.join(MARKER).exists());
    // The probe sees its marker on disk while it runs.
    let seen = std::cell::Cell::new(String::new());
    check(&dir, "42", || {
        seen.set(std::fs::read_to_string(dir.join(MARKER)).unwrap_or_default());
        good()
    });
    assert_eq!(seen.take(), "1 42\n");
    // Two crashed starts (markers left behind) refuse without probing; a new build probes.
    std::fs::write(dir.join(MARKER), "2 42\n").unwrap();
    let refused = check(&dir, "42", || panic!("probed after two crashes"));
    assert_eq!(reason(&refused), Some(Reason::ProbeCrashed));
    assert!(dir.join(MARKER).exists());
    assert_eq!(check(&dir, "43", good), Verdict::Supported);
    assert!(!dir.join(MARKER).exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_directory_without_write_access_still_probes() {
    let missing =
        std::env::temp_dir().join(format!("bloom-verdict-{}-none/a/b", std::process::id()));
    assert_eq!(
        check(&missing, "42", || Probe::Devices(vec![device(
            "d", 1, 1, true
        )])),
        Verdict::Supported
    );
}

#[test]
fn a_device_on_the_deny_list_counts_as_not_there() {
    assert!(
        deny::DENY_LIST.is_empty(),
        "entries come only from crash reports"
    );
    let list = [deny::DenyEntry {
        vendor_id: Some(0x5143),
        device_id: None,
        name_contains: Some("Adreno 618"),
        driver_versions: Some((0, 10)),
        source: "test",
    }];
    let listed = Probe::Devices(vec![device("Adreno 618", 1, 1, true)]);
    let refused = verdict_with(&listed, &list);
    assert_eq!(reason(&refused), Some(Reason::Denied));
    assert_eq!(
        refused.found(),
        Some("a graphics driver known not to work with Bloom (Adreno 618, driver 0x0)")
    );
    // Another driver version, or a second device that is not listed, starts.
    let mut newer = device("Adreno 618", 1, 1, true);
    newer.driver_version = 11;
    assert_eq!(
        verdict_with(&Probe::Devices(vec![newer]), &list),
        Verdict::Supported
    );
    let two = Probe::Devices(vec![
        device("Adreno 618", 1, 1, true),
        device("Mali", 1, 1, true),
    ]);
    assert_eq!(verdict_with(&two, &list), Verdict::Supported);
    // Bloom's own (empty) list refuses nothing.
    assert_eq!(verdict(&listed), Verdict::Supported);
}
