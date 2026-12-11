//! Steps: what one node records, in order, and what each part touches.
//!
//! A node (`hdr_scene`, `bloom`) records several GPU passes, copies and
//! dispatches. wgpu finds the transitions between them by tracking. A backend
//! that does not track needs them said: per step, which subresources, in which
//! shader stages, read or written. `plan_steps` turns that into the barriers
//! before each step, including the ones between two writes.
//!
//! A step is as small as the barriers need, which can be smaller than a GPU
//! pass: the Hi-Z chain is one compute pass whose every dispatch reads what the
//! one before wrote, so it is five steps.
//!
//! Two things are only known when the frame is recorded:
//!
//! - which of a ping-pong pair is read and which written. Each side of a pair
//!   is declared as a resource of its own by role ("ssr-history-current",
//!   "ssr-history-previous"); the role's place in the frame is fixed, the
//!   texture behind it is chosen when the step is entered.
//! - whether and how often a step runs (a pass per shadow page or cube face,
//!   morphing only when something morphs). Such a step is `returning`: it is
//!   entered from the state the steps before it left and puts everything it
//!   touched back in its resting state when it is left, so the next step's
//!   barriers are right however often it ran. `enter` and `leave` come in pairs
//!   around it (around the whole loop when the loop only repeats one step).
//!
//! Nothing here touches the GPU and nothing reads it yet: the plan's order and
//! allocations do not depend on steps.

// A default build plans no steps (`compiler.rs`), so most of this is unused there.
#![cfg_attr(
    not(any(
        test,
        feature = "graph-check",
        feature = "vulkan-hybrid",
        feature = "vulkan-backend"
    )),
    allow(dead_code, unused_imports)
)]

use super::model::{GraphBuilder, PassId, ResourceDesc, ResourceId, Usage};

/// Shader stages an access is made from. Empty for attachments and copies.
#[derive(Copy, Clone, Default, Eq, Hash, PartialEq)]
pub struct Stages(pub(crate) u8);

impl Stages {
    pub const NONE: Self = Self(0);
    pub const VERTEX: Self = Self(1);
    pub const FRAGMENT: Self = Self(2);
    pub const COMPUTE: Self = Self(4);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl std::fmt::Debug for Stages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names = [(1, "vertex"), (2, "fragment"), (4, "compute")];
        let on: Vec<_> = names.iter().filter(|(bit, _)| self.0 & bit != 0).collect();
        let on: Vec<_> = on.iter().map(|(_, name)| *name).collect();
        write!(f, "Stages({})", on.join(" | "))
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub enum StepKind {
    /// One render pass.
    Render,
    /// Dispatches that do not depend on each other. They may share a compute
    /// pass with other steps.
    Compute,
    Copy,
    /// `clear_buffer`.
    Clear,
    AccelerationBuild,
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub struct Mips {
    pub first: u32,
    /// `u32::MAX`: to the last.
    pub count: u32,
}

impl Mips {
    pub const ALL: Self = Self {
        first: 0,
        count: u32::MAX,
    };

    pub const fn one(mip: u32) -> Self {
        Self {
            first: mip,
            count: 1,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub enum Layers {
    All,
    Range { first: u32, count: u32 },
}

impl Layers {
    pub const fn one(layer: u32) -> Self {
        Self::Range {
            first: layer,
            count: 1,
        }
    }
}

/// How a subresource is used at one moment.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub struct AccessState {
    pub usage: Usage,
    pub stages: Stages,
    pub write: bool,
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub struct StepAccess {
    pub resource: ResourceId,
    pub mips: Mips,
    pub layers: Layers,
    pub state: AccessState,
}

#[derive(Copy, Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct StepId(pub(crate) u32);

#[derive(Clone, Debug)]
pub(crate) struct StepDeclaration {
    pub pass: PassId,
    /// The GPU pass's label where there is one.
    pub name: &'static str,
    pub kind: StepKind,
    pub returning: bool,
    pub accesses: Vec<StepAccess>,
}

impl GraphBuilder {
    /// The next step of `pass`. Steps of one node run in the order they are added.
    pub fn add_step(&mut self, pass: PassId, name: &'static str, kind: StepKind) -> StepId {
        let id = StepId(self.steps.len() as u32);
        self.steps.push(StepDeclaration {
            pass,
            name,
            kind,
            returning: false,
            accesses: Vec::new(),
        });
        id
    }

    /// A step that runs any number of times in a frame, or not at all. It is
    /// left as well as entered.
    pub fn add_returning_step(
        &mut self,
        pass: PassId,
        name: &'static str,
        kind: StepKind,
    ) -> StepId {
        let id = self.add_step(pass, name, kind);
        self.steps[id.0 as usize].returning = true;
        id
    }

    pub fn step_access(&mut self, step: StepId, access: StepAccess) {
        self.steps[step.0 as usize].accesses.push(access);
    }

    /// A whole resource, read.
    pub fn step_reads(&mut self, step: StepId, resource: ResourceId, usage: Usage, stages: Stages) {
        self.step_access(step, whole(resource, usage, stages, false));
    }

    /// A whole resource, written.
    pub fn step_writes(
        &mut self,
        step: StepId,
        resource: ResourceId,
        usage: Usage,
        stages: Stages,
    ) {
        self.step_access(step, whole(resource, usage, stages, true));
    }
}

fn whole(resource: ResourceId, usage: Usage, stages: Stages, write: bool) -> StepAccess {
    StepAccess {
        resource,
        mips: Mips::ALL,
        layers: Layers::All,
        state: AccessState {
            usage,
            stages,
            write,
        },
    }
}

/// A change of state a backend must make before a step, or after it for
/// `CompiledStep::after`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Barrier {
    pub resource: ResourceId,
    pub mip: u32,
    /// First and count.
    pub layers: (u32, u32),
    /// `None`: never used before in the frame and without a resting state.
    pub before: Option<AccessState>,
    pub after: AccessState,
}

#[derive(Clone, Debug)]
pub struct CompiledStep {
    pub id: StepId,
    pub pass: PassId,
    pub name: &'static str,
    pub kind: StepKind,
    pub accesses: Vec<StepAccess>,
    pub returning: bool,
    pub before: Vec<Barrier>,
    /// For a returning step: back to the resting state.
    pub after: Vec<Barrier>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StepError {
    /// A subresource is used in two ways by one step.
    Conflict {
        step: &'static str,
        resource: String,
    },
    /// A returning step touches a resource that has no resting state to go back to.
    ReturnsWithoutRest {
        step: &'static str,
        resource: String,
    },
    OutOfRange {
        step: &'static str,
        resource: String,
    },
}

impl std::fmt::Display for StepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Conflict { step, resource } => {
                write!(f, "step '{step}' uses '{resource}' in two ways")
            }
            Self::ReturnsWithoutRest { step, resource } => write!(
                f,
                "returning step '{step}' touches '{resource}', which has no resting state"
            ),
            Self::OutOfRange { step, resource } => {
                write!(f, "step '{step}' names a mip or layer '{resource}' lacks")
            }
        }
    }
}

/// Whether a backend has anything to do between two states of a subresource.
/// Two reads of the same kind need nothing, whatever their stages.
fn needs_barrier(before: Option<AccessState>, after: AccessState) -> bool {
    match before {
        None => true,
        Some(before) => before.write || after.write || before.usage != after.usage,
    }
}

pub(crate) fn shape(desc: &ResourceDesc) -> (u32, u32) {
    match desc {
        ResourceDesc::Buffer(_) => (1, 1),
        ResourceDesc::Texture(desc) => {
            let (_, _, layers) = desc.extent.resolve((1, 1), (1, 1));
            (desc.mip_count.max(1), layers)
        }
    }
}

/// The barriers of every step, in the order the plan runs its passes.
/// `order` holds indices into `builder.passes`.
pub(crate) fn plan_steps(
    builder: &GraphBuilder,
    order: &[usize],
) -> Result<Vec<CompiledStep>, StepError> {
    let shapes: Vec<(u32, u32)> = builder.resources.iter().map(|r| shape(&r.desc)).collect();
    let rest: Vec<Option<AccessState>> = builder
        .resources
        .iter()
        .map(|resource| {
            resource.origin.initial_usage().map(|usage| AccessState {
                usage,
                stages: Stages::NONE,
                write: false,
            })
        })
        .collect();
    // per resource: state of [mip][layer]
    let mut states: Vec<Vec<Option<AccessState>>> = shapes
        .iter()
        .zip(&rest)
        .map(|((mips, layers), rest)| vec![*rest; (mips * layers) as usize])
        .collect();

    let mut out = Vec::with_capacity(builder.steps.len());
    for pass_index in order {
        let pass = builder.passes[*pass_index].id;
        for (index, step) in builder.steps.iter().enumerate() {
            if step.pass != pass {
                continue;
            }
            let mut compiled = CompiledStep {
                id: StepId(index as u32),
                pass,
                name: step.name,
                kind: step.kind,
                returning: step.returning,
                accesses: step.accesses.clone(),
                before: Vec::new(),
                after: Vec::new(),
            };
            let mut touched: Vec<(ResourceId, u32, u32)> = Vec::new();
            for access in &step.accesses {
                let at = access.resource.0 as usize;
                let name = || builder.resources[at].name.clone();
                let (mip_count, layer_count) = shapes[at];
                let first_mip = access.mips.first;
                let mips = access.mips.count.min(mip_count.saturating_sub(first_mip));
                if mips == 0 {
                    return Err(StepError::OutOfRange {
                        step: step.name,
                        resource: name(),
                    });
                }
                let (first_layer, layers) = match access.layers {
                    Layers::All => (0, layer_count),
                    Layers::Range { first, count } => (first, count),
                };
                if layers == 0 || first_layer + layers > layer_count {
                    return Err(StepError::OutOfRange {
                        step: step.name,
                        resource: name(),
                    });
                }
                for mip in first_mip..first_mip + mips {
                    // one barrier per run of layers that share a state
                    let mut run: Option<(u32, Option<AccessState>)> = None;
                    for layer in first_layer..=first_layer + layers {
                        let slot = (mip * layer_count + layer) as usize;
                        let before = (layer < first_layer + layers).then(|| states[at][slot]);
                        if let Some(before) = before {
                            if touched.contains(&(access.resource, mip, layer)) {
                                if before != Some(access.state) {
                                    return Err(StepError::Conflict {
                                        step: step.name,
                                        resource: name(),
                                    });
                                }
                            } else {
                                touched.push((access.resource, mip, layer));
                            }
                        }
                        let wanted = before.filter(|before| needs_barrier(*before, access.state));
                        match (run, wanted) {
                            (Some((_, state)), Some(before)) if state == before => {}
                            _ => {
                                if let Some((start, state)) = run.take() {
                                    compiled.before.push(Barrier {
                                        resource: access.resource,
                                        mip,
                                        layers: (start, layer - start),
                                        before: state,
                                        after: access.state,
                                    });
                                }
                                run = wanted.map(|before| (layer, before));
                            }
                        }
                        if before.is_some() {
                            states[at][slot] = Some(access.state);
                        }
                    }
                }
            }
            if step.returning {
                for (resource, mip, layer) in touched {
                    let at = resource.0 as usize;
                    let slot = (mip * shapes[at].1 + layer) as usize;
                    let Some(rest) = rest[at] else {
                        return Err(StepError::ReturnsWithoutRest {
                            step: step.name,
                            resource: builder.resources[at].name.clone(),
                        });
                    };
                    let now = states[at][slot].expect("touched");
                    if needs_barrier(Some(now), rest) {
                        compiled.after.push(Barrier {
                            resource,
                            mip,
                            layers: (layer, 1),
                            before: Some(now),
                            after: rest,
                        });
                    }
                    states[at][slot] = Some(rest);
                }
            }
            out.push(compiled);
        }
    }
    Ok(out)
}

/// What a build does with a plan of steps that failed. `strict` (builds that check): the
/// error. Otherwise no steps, and the error is said the first time only (`said`): graphs are
/// compiled again for every new plan key, and one wrong declaration fails each of them.
pub(super) fn planned_or_none(
    planned: Result<Vec<CompiledStep>, StepError>,
    strict: bool,
    said: &std::sync::atomic::AtomicBool,
    say: impl FnOnce(&StepError),
) -> Result<Vec<CompiledStep>, StepError> {
    match planned {
        Err(error) if !strict => {
            if !said.swap(true, std::sync::atomic::Ordering::Relaxed) {
                say(&error);
            }
            Ok(Vec::new())
        }
        other => other,
    }
}

/// Marks the beginning of a step in a test build, and is nothing otherwise.
/// It stands where `plan.enter` will.
#[macro_export]
macro_rules! graph_step {
    ($recorder:expr, $name:expr) => {
        #[cfg(any(feature = "graph-check", feature = "vulkan-hybrid"))]
        $recorder.mark(&format!("bloom-step:{}", $name));
    };
}

/// The end of a returning step, as `graph_step!` is its beginning.
#[macro_export]
macro_rules! graph_leave {
    ($recorder:expr, $name:expr) => {
        #[cfg(any(feature = "graph-check", feature = "vulkan-hybrid"))]
        $recorder.mark(&format!("bloom-leave:{}", $name));
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu;
    use crate::renderer::graph::{
        AliasClass, Extent, Ownership, ResourceOrigin, TextureDesc, TextureUsage,
    };

    const SAMPLED: Usage = Usage::Texture(TextureUsage::SAMPLED);
    const COLOR: Usage = Usage::Texture(TextureUsage::COLOR_ATTACHMENT);
    const STORAGE_WRITE: Usage = Usage::Texture(TextureUsage::STORAGE_WRITE);
    const DEPTH_WRITE: Usage = Usage::Texture(TextureUsage::DEPTH_ATTACHMENT_WRITE);

    fn texture(graph: &mut GraphBuilder, name: &str, layers: u32) -> ResourceId {
        let mut desc = TextureDesc::color(
            gpu::TextureFormat::Rgba16Float,
            Extent::Fixed {
                width: 64,
                height: 64,
                layers,
            },
            TextureUsage(u32::MAX),
        );
        desc.alias_class = AliasClass::Never;
        let origin = ResourceOrigin::Persistent {
            initial_usage: SAMPLED,
            final_usage: SAMPLED,
            ownership: Ownership::Graph,
        };
        graph.import_texture(name, desc, origin).resource()
    }

    fn plan(graph: &GraphBuilder) -> Vec<CompiledStep> {
        let order: Vec<usize> = (0..graph.passes.len()).collect();
        plan_steps(graph, &order).unwrap()
    }

    #[test]
    fn a_chain_reads_what_the_step_before_wrote() {
        let mut graph = GraphBuilder::new("test");
        let pass = graph.add_pass("hiz");
        let mips = [
            texture(&mut graph, "hiz-0", 1),
            texture(&mut graph, "hiz-1", 1),
            texture(&mut graph, "hiz-2", 1),
        ];
        for pair in mips.windows(2) {
            let step = graph.add_step(pass, "hiz_downsample", StepKind::Compute);
            graph.step_reads(step, pair[0], SAMPLED, Stages::COMPUTE);
            graph.step_writes(step, pair[1], STORAGE_WRITE, Stages::COMPUTE);
        }
        let steps = plan(&graph);
        // first: hiz-0 rests sampled, so only the write needs a barrier
        assert_eq!(steps[0].before.len(), 1);
        assert_eq!(steps[0].before[0].resource, mips[1]);
        // second: hiz-1 from written to sampled, and hiz-2 to written
        assert_eq!(steps[1].before.len(), 2);
        assert_eq!(steps[1].before[0].resource, mips[1]);
        assert!(steps[1].before[0].before.unwrap().write);
        assert!(!steps[1].before[0].after.write);
    }

    #[test]
    fn a_write_after_a_write_of_the_same_kind_is_a_barrier() {
        let mut graph = GraphBuilder::new("test");
        let pass = graph.add_pass("ssgi");
        let history = texture(&mut graph, "history", 1);
        for name in ["temporal", "spatial"] {
            let step = graph.add_step(pass, name, StepKind::Compute);
            graph.step_writes(step, history, STORAGE_WRITE, Stages::COMPUTE);
        }
        let steps = plan(&graph);
        assert_eq!(steps[1].before.len(), 1);
        assert_eq!(steps[1].before[0].before, Some(steps[1].before[0].after));
    }

    #[test]
    fn two_reads_of_one_kind_need_nothing_between_them() {
        let mut graph = GraphBuilder::new("test");
        let pass = graph.add_pass("post");
        let hdr = texture(&mut graph, "hdr", 1);
        let a = graph.add_step(pass, "a", StepKind::Compute);
        graph.step_reads(a, hdr, SAMPLED, Stages::COMPUTE);
        let b = graph.add_step(pass, "b", StepKind::Render);
        graph.step_reads(b, hdr, SAMPLED, Stages::FRAGMENT);
        let steps = plan(&graph);
        assert!(steps[0].before.is_empty() && steps[1].before.is_empty());
    }

    #[test]
    fn layers_are_tracked_apart_and_joined_where_they_agree() {
        let mut graph = GraphBuilder::new("test");
        let pass = graph.add_pass("shadow");
        let cascades = texture(&mut graph, "cascades", 3);
        let draw = graph.add_step(pass, "shadow_pass_dynamic", StepKind::Render);
        graph.step_access(
            draw,
            StepAccess {
                resource: cascades,
                mips: Mips::ALL,
                layers: Layers::one(1),
                state: AccessState {
                    usage: DEPTH_WRITE,
                    stages: Stages::NONE,
                    write: true,
                },
            },
        );
        let read = graph.add_step(pass, "scene", StepKind::Render);
        graph.step_reads(read, cascades, SAMPLED, Stages::FRAGMENT);
        let steps = plan(&graph);
        assert_eq!(steps[0].before[0].layers, (1, 1));
        // layers 0 and 2 never left the sampled state
        assert_eq!(steps[1].before.len(), 1);
        assert_eq!(steps[1].before[0].layers, (1, 1));
    }

    #[test]
    fn a_returning_step_puts_back_what_it_touched() {
        let mut graph = GraphBuilder::new("test");
        let pass = graph.add_pass("shadow");
        let pages = texture(&mut graph, "pages", 4);
        let page = graph.add_returning_step(pass, "virtual_shadow_page", StepKind::Render);
        graph.step_writes(page, pages, DEPTH_WRITE, Stages::NONE);
        let read = graph.add_step(pass, "scene", StepKind::Render);
        graph.step_reads(read, pages, SAMPLED, Stages::FRAGMENT);
        let steps = plan(&graph);
        assert_eq!(steps[0].before[0].layers, (0, 4));
        assert_eq!(steps[0].after.len(), 4);
        assert_eq!(steps[0].after[0].after.usage, SAMPLED);
        // whether the page pass ran or not, the reader finds the resting state
        assert!(steps[1].before.is_empty());
    }

    #[test]
    fn one_step_cannot_use_a_subresource_in_two_ways() {
        let mut graph = GraphBuilder::new("test");
        let pass = graph.add_pass("translucent");
        let hdr = texture(&mut graph, "hdr", 1);
        let step = graph.add_step(pass, "bloom_translucent_pass", StepKind::Render);
        graph.step_writes(step, hdr, COLOR, Stages::NONE);
        graph.step_reads(step, hdr, SAMPLED, Stages::FRAGMENT);
        let order = [0];
        assert!(matches!(
            plan_steps(&graph, &order),
            Err(StepError::Conflict { .. })
        ));
    }

    /// A game's build (`compiler.rs`, not strict) with a wrong declaration: no panic, no
    /// steps, and the error said once however many graphs fail on it. A build that checks
    /// gets the error.
    #[test]
    fn a_wrong_declaration_leaves_a_game_without_steps_and_is_said_once() {
        let mut graph = GraphBuilder::new("test");
        let pass = graph.add_pass("translucent");
        let hdr = texture(&mut graph, "hdr", 1);
        let step = graph.add_step(pass, "bloom_translucent_pass", StepKind::Render);
        graph.step_writes(step, hdr, COLOR, Stages::NONE);
        graph.step_reads(step, hdr, SAMPLED, Stages::FRAGMENT);
        let order = [0];
        let said = std::sync::atomic::AtomicBool::new(false);
        let times = std::cell::Cell::new(0);
        for _frame in 0..3 {
            let planned = plan_steps(&graph, &order);
            let steps = planned_or_none(planned, false, &said, |error| {
                assert!(matches!(error, StepError::Conflict { .. }));
                times.set(times.get() + 1);
            });
            assert_eq!(steps.map(|steps| steps.len()), Ok(0));
        }
        assert_eq!(times.get(), 1);
        let strict = planned_or_none(plan_steps(&graph, &order), true, &said, |_| {
            panic!("a build that checks does not go on")
        });
        assert!(matches!(strict, Err(StepError::Conflict { .. })));
        // A plan that worked passes through untouched.
        let fine = planned_or_none(Ok(Vec::new()), false, &said, |_| unreachable!());
        assert_eq!(fine.map(|steps| steps.len()), Ok(0));
    }
}
