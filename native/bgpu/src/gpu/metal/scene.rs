//! The scene rays are traced through.

use super::keep::List;
use super::{AccelerationStructure, Kept, Queue, ResidencySet};
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// The structure over all instances, and the meshes they refer to. The scene names its meshes
/// by numbers Metal does not follow, so they must be made resident some other way:
///
/// - **A residency set** (macOS 15, iOS, tvOS and visionOS 18 / 2 and later): the scene's meshes
///   are in one `MTLResidencySet` on the queue, so every command buffer has them. The set changes
///   only when a mesh enters or leaves the scene. A set makes the meshes resident, but Metal's
///   hazard tracking orders passes only by what each pass names: a trace pass that named only
///   `all` was not ordered after the refit of a mesh under it, nor that refit after the trace
///   before it, and frames in flight traced a mesh between two refits (`tests/refit_ordering.rs`).
///   So a pass still names the meshes, in one `useResources` call.
/// - **Before those systems**, or with `Lacking::residency_sets`: every compute pass that
///   binds the scene names each mesh (`useResource`), once per mesh.
#[derive(Debug)]
pub struct Scene {
    pub all: AccelerationStructure,
    meshes: Mutex<Vec<Option<Kept<AccelerationStructure>>>>,
    residency: Option<Arc<Residency>>,
    /// `all`'s bytes in `gpu::memory`, until the scene is freed.
    _memory: crate::gpu::memory::Held,
    /// The meshes named to passes one by one (the old path), for the tests.
    #[cfg(test)]
    pub(crate) named: std::sync::atomic::AtomicU64,
}

/// The scene's residency set and the meshes in it.
///
/// A mesh leaves the set only when the commands that may still trace it are done: when its last
/// slot lets go of it, a `Leaving` goes on the device's list, which is freed after the next
/// submission completes (as any dropped object is, `keep.rs`), and only then is the mesh removed
/// from the set; the set's own `Kept` of the mesh goes after that, so a mesh is never freed while
/// the set has it, and never taken from the set while a command buffer in flight can reach it. A
/// mesh that comes back before that stays in the set.
#[derive(Debug)]
struct Residency {
    set: ResidencySet,
    queue: Queue,
    list: Arc<List>,
    members: Mutex<HashMap<usize, Member>>,
    changed: AtomicBool,
}

#[derive(Debug)]
struct Member {
    /// Slots of the scene holding the mesh.
    slots: usize,
    mesh: Kept<AccelerationStructure>,
}

struct Leaving {
    residency: Arc<Residency>,
    at: usize,
}

fn key(mesh: &Kept<AccelerationStructure>) -> usize {
    let pointer: *const AccelerationStructure = &**mesh;
    pointer as usize
}

/// Whether the system has residency sets, and they are not turned off.
fn residency_sets(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    // `Lacking::residency_sets`, process-wide; unsaid, they are used.
    let off = crate::gpu::vocab::NO_RESIDENCY_SETS.get().unwrap_or(false);
    let object: &objc2::runtime::AnyObject = device.as_ref();
    !off && object
        .class()
        .responds_to(objc2::sel!(newResidencySetWithDescriptor:error:))
}

impl Scene {
    pub fn new(
        all: AccelerationStructure,
        device: &ProtocolObject<dyn MTLDevice>,
        queue: &Queue,
        list: &Arc<List>,
    ) -> Self {
        let bytes = MTLAllocation::allocatedSize(&*all);
        let residency = residency_sets(device)
            .then(|| {
                let desc = MTLResidencySetDescriptor::new();
                desc.setLabel(Some(&objc2_foundation::NSString::from_str(
                    "ray scene meshes",
                )));
                let set = device.newResidencySetWithDescriptor_error(&desc).ok()?;
                queue.addResidencySet(&set);
                Some(Arc::new(Residency {
                    set: set.into(),
                    queue: queue.clone(),
                    list: list.clone(),
                    members: Mutex::default(),
                    changed: AtomicBool::new(false),
                }))
            })
            .flatten();
        Self {
            all,
            meshes: Mutex::default(),
            residency,
            _memory: crate::gpu::memory::Held::new(crate::gpu::memory::Kind::Tlas, bytes),
            #[cfg(test)]
            named: Default::default(),
        }
    }

    pub fn set(&self, index: usize, mesh: Option<Kept<AccelerationStructure>>) {
        let mut meshes = self.meshes.lock().unwrap_or_else(|e| e.into_inner());
        if index >= meshes.len() {
            meshes.resize(index + 1, None);
        }
        if let Some(residency) = &self.residency {
            if let Some(new) = &mesh {
                residency.enter(new);
            }
            if let Some(old) = &meshes[index] {
                residency.leave(old);
            }
        }
        meshes[index] = mesh;
    }

    /// Before the scene is built or traced in a command buffer: the set's changes committed.
    pub fn commit(&self) {
        if let Some(residency) = &self.residency {
            if residency.changed.swap(false, Relaxed) {
                residency.set.commit();
            }
        }
    }

    /// Whether the meshes are named to each pass (the old path) rather than in a residency set.
    /// For the tests: the scene build names them on every path since issue 428.
    #[cfg(test)]
    pub fn names_meshes(&self) -> bool {
        self.residency.is_none()
    }

    pub fn reside(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let reads = MTLResourceUsage::Read;
        encoder.useResource_usage(ProtocolObject::from_ref(&*self.all), reads);
        if self.residency.is_some() {
            self.commit();
            self.order(encoder);
            return;
        }
        let meshes = self.meshes.lock().unwrap_or_else(|e| e.into_inner());
        // Once for each mesh, however many instances it has and wherever they are.
        let mut told = std::collections::HashSet::new();
        for mesh in meshes.iter().flatten() {
            let pointer: *const AccelerationStructure = &**mesh;
            if told.insert(pointer) {
                encoder.useResource_usage(ProtocolObject::from_ref(&***mesh), reads);
                crate::gpu::totals::count_builds(|b| b.residency_calls += 1);
                #[cfg(test)]
                self.named.fetch_add(1, Relaxed);
            }
        }
    }

    /// With a residency set: every mesh named to the pass in one call, so hazard tracking orders
    /// the pass after the refits and builds of the meshes it reads, and the next ones after it.
    fn order(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let meshes = self.meshes.lock().unwrap_or_else(|e| e.into_inner());
        let mut told = std::collections::HashSet::new();
        let mut all: Vec<std::ptr::NonNull<ProtocolObject<dyn MTLResource>>> = Vec::new();
        for mesh in meshes.iter().flatten() {
            let pointer: *const AccelerationStructure = &**mesh;
            if told.insert(pointer) {
                all.push(std::ptr::NonNull::from(ProtocolObject::from_ref(&***mesh)));
            }
        }
        if let Some(first) = std::ptr::NonNull::new(all.as_mut_ptr()) {
            // The meshes stay alive under the lock for the call; Metal retains what it tracks.
            unsafe { encoder.useResources_count_usage(first, all.len(), MTLResourceUsage::Read) };
            crate::gpu::totals::count_builds(|b| b.residency_calls += 1);
        }
    }

    /// The meshes in the residency set, committed or not (none on the old path).
    #[cfg(test)]
    pub(crate) fn in_set(&self) -> usize {
        self.residency
            .as_ref()
            .map_or(0, |r| r.set.allocationCount())
    }
}

impl Residency {
    fn members(&self) -> std::sync::MutexGuard<'_, HashMap<usize, Member>> {
        self.members.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn enter(&self, mesh: &Kept<AccelerationStructure>) {
        let mut members = self.members();
        let member = members.entry(key(mesh)).or_insert_with(|| {
            self.set.addAllocation(ProtocolObject::from_ref(&***mesh));
            self.changed.store(true, Relaxed);
            crate::gpu::totals::count_builds(|b| b.residency_calls += 1);
            Member {
                slots: 0,
                mesh: mesh.clone(),
            }
        });
        member.slots += 1;
    }

    fn leave(self: &Arc<Self>, mesh: &Kept<AccelerationStructure>) {
        let at = key(mesh);
        let mut members = self.members();
        let Some(member) = members.get_mut(&at) else {
            return;
        };
        member.slots -= 1;
        if member.slots == 0 {
            drop(members);
            // Out of the set when what was submitted after this is done.
            let leaving = Leaving {
                residency: self.clone(),
                at,
            };
            self.list.put_back(vec![Box::new(leaving)]);
        }
    }
}

impl Drop for Leaving {
    fn drop(&mut self) {
        let residency = &self.residency;
        let mut members = residency.members();
        // Not if it came back meanwhile.
        if members.get(&self.at).is_some_and(|m| m.slots == 0) {
            let member = members.remove(&self.at).expect("a member");
            residency
                .set
                .removeAllocation(ProtocolObject::from_ref(&**member.mesh));
            residency.set.commit();
            crate::gpu::totals::count_builds(|b| b.residency_calls += 1);
            drop(members);
            // The mesh itself goes on the list now, and is freed after the next submission.
            drop(member);
        }
    }
}

impl Drop for Residency {
    fn drop(&mut self) {
        self.queue.removeResidencySet(&self.set);
    }
}
