use std::sync::atomic::{AtomicU32, Ordering};

use crossbeam_utils::CachePadded;
use cubecl_core::CubeDim;
use cubecl_llvm::KernelPart;

/// How many parts a launch of independent units is cut into for each core.
///
/// The launch waits for whoever runs its last part, so a part has to be small beside a core's share
/// of the launch, however much cubes differ in cost. Dealing one costs an atomic addition.
const PARTS_PER_CORE: u32 = 32;

/// Cuts a launch into parts, and deals them one at a time to whichever of its tasks is free, as parts
/// may differ in cost by a lot.
///
/// # Guarantees
///
/// The parts hold every unit of every cube exactly once, and each part is dealt once.
pub struct PartDealer {
    cubes: u64,
    cube_ranges: u32,
    layers: u32,
    units_per_layer: u32,
    layer_ranges: u32,
    tasks: u32,
    /// On a cache line of its own: every task writes it, and reads the rest for each part.
    next: CachePadded<AtomicU32>,
}

impl PartDealer {
    /// One part a unit, each running its unit in every cube, one cube after the other, and one task
    /// a part.
    pub fn per_unit(cubes: u64, cube_dim: CubeDim) -> Self {
        let units = cube_dim.num_elems();
        Self {
            cubes,
            cube_ranges: 1,
            layers: units,
            units_per_layer: 1,
            layer_ranges: units,
            tasks: units,
            next: CachePadded::default(),
        }
    }

    /// Parts as even as the grid allows, for at most one task a core: cubes next to each other, or
    /// layers of one cube where there are too few cubes.
    ///
    /// # Assumptions
    ///
    /// `cubes` and `cores` are not zero.
    pub fn even(cubes: u64, cube_dim: CubeDim, cores: u32) -> Self {
        let wanted = cores * PARTS_PER_CORE;
        let units_per_layer = KernelPart::units_per_layer(*cube_dim);
        let layers = cube_dim.num_elems() / units_per_layer;
        let cube_ranges = cubes.min(u64::from(wanted)) as u32;
        let layer_ranges = layers.min(wanted.div_ceil(cube_ranges));
        let tasks = cores.min(cube_ranges * layer_ranges);
        Self {
            cubes,
            cube_ranges,
            layers,
            units_per_layer,
            layer_ranges,
            tasks,
            next: CachePadded::default(),
        }
    }

    pub fn task_count(&self) -> u32 {
        self.tasks
    }

    pub fn part_count(&self) -> u32 {
        self.cube_ranges * self.layer_ranges
    }

    /// Deals a part, until there is none left.
    pub fn deal(&self) -> Option<KernelPart> {
        // Relaxed: only which part is whose depends on it. What the parts read was written before
        // the launch was ready, and what they write is published as they are counted off.
        let part = self.next.fetch_add(1, Ordering::Relaxed);
        (part < self.part_count()).then(|| self.part(part))
    }
}

impl PartDealer {
    fn part(&self, part: u32) -> KernelPart {
        let cube_range = u64::from(part / self.layer_ranges);
        let layer_range = u64::from(part % self.layer_ranges);
        let cube = |range| range_start(self.cubes, u64::from(self.cube_ranges), range);
        let layer = |range| range_start(self.layers.into(), self.layer_ranges.into(), range) as u32;
        KernelPart {
            cubes: cube(cube_range)..cube(cube_range + 1),
            units: layer(layer_range) * self.units_per_layer
                ..layer(layer_range + 1) * self.units_per_layer,
        }
    }
}

/// Where range `range` starts of the `ranges` that `len` is cut into, whose lengths differ by one
/// at most.
fn range_start(len: u64, ranges: u64, range: u64) -> u64 {
    len / ranges * range + range.min(len % ranges)
}

#[cfg(test)]
mod tests {
    use std::iter;

    use super::*;

    fn parts(dealer: &PartDealer) -> Vec<KernelPart> {
        iter::from_fn(|| dealer.deal()).collect()
    }

    /// Whether the parts of a launch hold each unit of each of its cubes once.
    fn hold_each_unit_once(dealer: &PartDealer, cubes: u64, cube_dim: CubeDim) -> bool {
        let units = cube_dim.num_elems() as usize;
        let mut held = vec![0; cubes as usize * units];
        for part in parts(dealer) {
            for cube in part.cubes {
                for unit in part.units.clone() {
                    held[cube as usize * units + unit as usize] += 1;
                }
            }
        }
        held.iter().all(|held| *held == 1)
    }

    const CUBE_DIMS: [CubeDim; 6] = [
        CubeDim::new_single(),
        CubeDim::new_1d(256),
        CubeDim::new_2d(1, 32),
        CubeDim::new_2d(8, 8),
        CubeDim::new_3d(4, 3, 5),
        CubeDim::new_3d(1, 1, 7),
    ];

    #[test]
    fn even_parts_hold_each_unit_once() {
        for cube_dim in CUBE_DIMS {
            for cubes in [1, 2, 31, 32, 33, 1000] {
                for cores in [1, 3, 32] {
                    let dealer = PartDealer::even(cubes, cube_dim, cores);
                    assert!(
                        hold_each_unit_once(&dealer, cubes, cube_dim),
                        "{cubes} cubes of {cube_dim:?} on {cores} cores"
                    );
                }
            }
        }
    }

    #[test]
    fn a_part_a_unit_holds_it_in_every_cube() {
        for cube_dim in CUBE_DIMS {
            let dealer = PartDealer::per_unit(3, cube_dim);
            let expected: Vec<_> = (0..cube_dim.num_elems())
                .map(|unit| KernelPart {
                    cubes: 0..3,
                    units: unit..unit + 1,
                })
                .collect();
            assert_eq!(parts(&dealer), expected);
        }
    }

    #[test]
    fn a_core_has_one_task_at_most() {
        let tasks = |cubes, cube_dim| PartDealer::even(cubes, cube_dim, 8).task_count();
        assert_eq!(tasks(1, CubeDim::new_single()), 1);
        assert_eq!(tasks(3, CubeDim::new_1d(2)), 6);
        assert_eq!(tasks(1000, CubeDim::new_1d(256)), 8);
    }

    #[test]
    fn a_lone_cube_is_cut_along_its_units() {
        let dealer = PartDealer::even(1, CubeDim::new_1d(256), 32);
        assert_eq!(parts(&dealer).len(), 256);
    }

    #[test]
    fn a_part_holds_whole_layers() {
        let dealer = PartDealer::even(2, CubeDim::new_3d(4, 3, 5), 32);
        for part in parts(&dealer) {
            assert_eq!(part.units.start % 12, 0, "{part:?}");
            assert_eq!(part.units.end % 12, 0, "{part:?}");
        }
    }

    #[test]
    fn a_grid_past_32_bits_is_cut_without_overflow() {
        let dealer = PartDealer::even(u64::MAX, CubeDim::new_single(), 32);
        let mut end = 0;
        for part in parts(&dealer) {
            assert_eq!(part.cubes.start, end);
            end = part.cubes.end;
        }
        assert_eq!(end, u64::MAX);
    }
}
