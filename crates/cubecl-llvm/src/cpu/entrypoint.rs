use crate::{
    cpu::{jit::data::KernelPart, synchronization::ATTR_SYNC_CUBE_STATE},
    prelude::*,
    shared::{
        builtin_values::{
            BuiltinValues, Replacer, absolute_pos, absolute_pos_x, absolute_pos_y, absolute_pos_z,
            constant, cube_count, cube_pos, set_dim_and_cluster_constants, unit_pos,
        },
        shared_memory::declares_shared_memory,
    },
};
use cubecl_core::{
    ir::dialect::{
        branch::{RangeLoopOp, YieldOp},
        general::ReadBuiltinOp,
        synchronization::{SyncOp, SyncScope},
    },
    prelude::*,
};
use pliron::linked_list::ContainsLinkedList;

pub const CPU_RUNTIME_BUILTINS: [Builtin; 3] = [
    Builtin::CubeCountX,
    Builtin::CubeCountY,
    Builtin::CubeCountZ,
];

/// CPU launch grid emulation: the entry point runs one [`KernelPart`], looping
/// over its cubes, and in each cube over its units.
pub struct InsertConstantEmulationPass {
    /// Each unit of a cube has its own thread, so a part holds one unit and needs no loop.
    pub needs_parallelism: bool,
}

/// The entry point's arguments that hold a [`KernelPart`], as starts and ends.
struct PartArgs {
    cubes: [Value; 2],
    units: [Value; 2],
}

#[pass_name]
impl Pass for InsertConstantEmulationPass {
    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let mut res = PassResult::default();

        let Some(func) = op.as_op::<FuncOp>(ctx) else {
            return Ok(res);
        };
        let Some(abi) = func.get_entrypoint_abi(ctx) else {
            return Ok(res);
        };
        let cube_dim = abi.cube_dim;
        let cluster_dim = abi.cluster_dim.unwrap_or(Dim3::new_single());

        let fence_cubes = cube_dim.num_elems() > 1 && declares_shared_memory(ctx, op);

        let entry_block = func.get_entry_block(ctx);
        let terminator = entry_block
            .deref(ctx)
            .get_terminator(ctx)
            .expect("Entry block should be terminated with a return");

        let body_ops: Vec<Ptr<Operation>> = entry_block
            .deref(ctx)
            .iter(ctx)
            .filter(|body_op| *body_op != terminator)
            .collect();
        for body_op in body_ops.iter() {
            body_op.unlink(ctx);
        }

        let mut builtins = BuiltinValues::default();

        let body_block = {
            let mut inserter = OpInserter::new_before_operation(terminator);
            let scope = Scope::from_context_and_inserter(ctx, &mut inserter);

            let u32_ty = u32::__expand_as_type(&scope);
            for builtin in CPU_RUNTIME_BUILTINS {
                let arg = func.push_argument(scope.ctx(), u32_ty);
                let value = entry_block.deref(scope.ctx()).get_argument(arg);
                builtins.set(builtin, value);
            }

            let u64_ty = u64::__expand_as_type(&scope);
            let range_arg = |ty| {
                let arg = func.push_argument(scope.ctx(), ty);
                entry_block.deref(scope.ctx()).get_argument(arg)
            };
            let part = PartArgs {
                cubes: [u64_ty; 2].map(range_arg),
                units: [u32_ty; 2].map(range_arg),
            };

            let ptr_ty = LlvmPointerType::get(scope.ctx_mut(), 0).into();
            let state_arg = func.push_argument(scope.ctx(), ptr_ty);
            func.set_arg_attr_unit(scope.ctx(), state_arg, &ATTR_SYNC_CUBE_STATE);

            insert_skeleton(
                &scope,
                &mut builtins,
                part,
                self.needs_parallelism,
                cube_dim,
                cluster_dim,
            )
        };

        for body_op in body_ops {
            body_op.insert_at_back(body_block, ctx);
        }
        if fence_cubes {
            SyncOp::new(ctx, SyncScope::Cube)
                .get_operation()
                .insert_at_back(body_block, ctx);
        }
        YieldOp::new(ctx)
            .get_operation()
            .insert_at_back(body_block, ctx);

        let mut replacer = Replacer {
            builtins: &builtins,
            replacements: Vec::new(),
        };
        visit_all_ops_of_type::<ReadBuiltinOp, _>(ctx, &mut replacer, op, |ctx, replacer, op| {
            if let Some(value) = replacer.builtins.get(op.builtin(ctx).0) {
                replacer.replacements.push((op.get_result(ctx), value));
            }
        });
        for (old_value, new_value) in replacer.replacements {
            old_value.replace_all_uses_with(ctx, &new_value);
        }

        res.ir_changed = IRStatus::Changed;
        Ok(res)
    }
}

pub fn runtime_arg(ctx: &Context, func: FuncOp, key: &Identifier) -> Value {
    let entry = func.get_entry_block(ctx);
    let num_args = entry.deref(ctx).get_num_arguments();
    (0..num_args)
        .find(|idx| func.has_arg_attr(ctx, *idx, key))
        .map(|idx| entry.deref(ctx).get_argument(idx))
        .unwrap_or_else(|| panic!("entry point must carry the '{key}' argument"))
}

/// The rows, along x, of the grid that hold the cubes from `first` on and before `end`, as the
/// first row and the one after the last.
#[cube]
fn rows_of_cubes(first: u64, end: u64, count_x: u32) -> (u64, u64) {
    let count_x = count_x as u64;
    (first / count_x, end.div_ceil(count_x))
}

/// Which cubes of `row` lie from `first` on and before `end`, as the first and the one after the
/// last.
#[cube]
fn cubes_in_row(row: u64, first: u64, end: u64, count_x: u32) -> (u32, u32) {
    let count_x = count_x as u64;
    let start = row * count_x;
    (
        (first.max(start) - start) as u32,
        (end.min(start + count_x) - start) as u32,
    )
}

/// A row's position along y and z.
#[cube]
fn row_position(row: u64, count_y: u32) -> (u32, u32) {
    let count_y = count_y as u64;
    ((row % count_y) as u32, (row / count_y) as u32)
}

/// A unit's position along x, y and z.
#[cube]
fn unit_position(
    unit: u32,
    #[comptime] cube_dim_x: u32,
    #[comptime] cube_dim_y: u32,
) -> (u32, u32, u32) {
    let row = unit / cube_dim_x;
    (unit % cube_dim_x, row % cube_dim_y, row / cube_dim_y)
}

#[cube]
fn layer(unit: u32, #[comptime] units_per_layer: u32) -> u32 {
    unit / units_per_layer
}

#[cube]
fn next_row() -> u64 {
    1u64
}

/// Opens a loop over `start..end` at the end of `scope`, and returns its body and its counter.
fn enter_loop(scope: &Scope, [start, end]: [Value; 2], one: Value) -> (Scope, Value) {
    let op = RangeLoopOp::new(scope.ctx_mut(), start, end, one);
    scope.register(&op);
    scope.terminate_yield();
    let body = scope.branch_child(OpInserter::new_at_block_end(op.loop_body(scope.ctx())));
    (body, op.iter_var(scope.ctx()))
}

/// Loops over the cubes of a [`KernelPart`], and in each over its units.
fn insert_skeleton(
    scope: &Scope,
    builtins: &mut BuiltinValues,
    part: PartArgs,
    needs_parallelism: bool,
    cube_dim: Dim3,
    cluster_dim: Dim3,
) -> Ptr<BasicBlock> {
    set_dim_and_cluster_constants(scope, builtins, cube_dim, cluster_dim);

    let mut set_const = |builtin: Builtin, value: u32| {
        builtins.set(builtin, constant::expand(scope, value).value(scope));
    };

    // CPU planes contain one unit.
    set_const(Builtin::PlaneDim, 1);
    set_const(Builtin::UnitPosPlane, 0);

    let in_cube = enter_cubes(scope, builtins, part.cubes);
    let (in_unit, unit) = match needs_parallelism {
        true => enter_unit(in_cube, part.units, cube_dim),
        false => enter_units(in_cube, part.units, cube_dim),
    };
    set_unit_builtins(&in_unit, builtins, unit, cube_dim);
    let body = in_unit.inserter().get_insertion_block(in_unit.ctx());
    body.expect("a loop's body should be a block")
}

/// Loops over `cubes` row by row, so only a row costs a division, and sets the builtins of a cube.
fn enter_cubes(scope: &Scope, builtins: &mut BuiltinValues, cubes: [Value; 2]) -> Scope {
    let [first, end] = cubes;
    let count_x = builtins.expect(Builtin::CubeCountX);
    let count_y = builtins.expect(Builtin::CubeCountY);
    let count_z = builtins.expect(Builtin::CubeCountZ);
    let cube_count = cube_count::expand(scope, count_x.into(), count_y.into(), count_z.into());
    builtins.set(Builtin::CubeCount, cube_count.value(scope));

    let one = constant::expand(scope, 1).value(scope);
    let (first_row, end_row) =
        rows_of_cubes::expand(scope, first.into(), end.into(), count_x.into());
    let rows = [first_row.value(scope), end_row.value(scope)];
    let (in_row, row) = enter_loop(scope, rows, next_row::expand(scope).value(scope));
    let (y, z) = row_position::expand(&in_row, row.into(), count_y.into());
    let (y, z) = (y.value(&in_row), z.value(&in_row));
    let (start, stop) = cubes_in_row::expand(
        &in_row,
        row.into(),
        first.into(),
        end.into(),
        count_x.into(),
    );
    let along_x = [start.value(&in_row), stop.value(&in_row)];
    let (in_cube, x) = enter_loop(&in_row, along_x, one);
    let cube_pos = cube_pos::expand(
        &in_cube,
        x.into(),
        y.into(),
        z.into(),
        count_x.into(),
        count_y.into(),
    );
    builtins.set(Builtin::CubePosX, x);
    builtins.set(Builtin::CubePosY, y);
    builtins.set(Builtin::CubePosZ, z);
    builtins.set(Builtin::CubePos, cube_pos.value(&in_cube));
    in_cube
}

/// The position of the one unit of `units`, for a kernel each of whose units has its own thread.
fn enter_unit(scope: Scope, units: [Value; 2], cube_dim: Dim3) -> (Scope, [Value; 3]) {
    let [unit, _] = units;
    let Dim3 { x, y, .. } = cube_dim;
    let (x, y, z) = unit_position::expand(&scope, unit.into(), x, y);
    let position = [x.value(&scope), y.value(&scope), z.value(&scope)];
    (scope, position)
}

/// Loops over the layers of `units` and over the whole of the axes inside them, x innermost.
fn enter_units(scope: Scope, units: [Value; 2], cube_dim: Dim3) -> (Scope, [Value; 3]) {
    let units_per_layer = KernelPart::units_per_layer(cube_dim);
    let layers =
        units.map(|unit| layer::expand(&scope, unit.into(), units_per_layer).value(&scope));
    let one = constant::expand(&scope, 1).value(&scope);
    let whole = |extent| [0, extent].map(|at| constant::expand(&scope, at).value(&scope));
    let mut bounds = [cube_dim.x, cube_dim.y, cube_dim.z].map(whole);
    // The constant bounds of a cube of one unit fold its loops away, and leave the loop over the
    // cubes as the one LLVM vectorizes.
    if cube_dim.num_elems() > 1 {
        bounds[KernelPart::layer_axis(cube_dim)] = layers;
    }

    let (in_z, z) = enter_loop(&scope, bounds[2], one);
    let (in_y, y) = enter_loop(&in_z, bounds[1], one);
    let (in_x, x) = enter_loop(&in_y, bounds[0], one);
    (in_x, [x, y, z])
}

/// Sets the builtins that differ between the units of a cube, after those of the cube.
fn set_unit_builtins(
    scope: &Scope,
    builtins: &mut BuiltinValues,
    [x, y, z]: [Value; 3],
    cube_dim: Dim3,
) {
    let [cube_x, cube_y, cube_z, cube] = [
        Builtin::CubePosX,
        Builtin::CubePosY,
        Builtin::CubePosZ,
        Builtin::CubePos,
    ]
    .map(|builtin| builtins.expect(builtin));
    let unit =
        unit_pos::expand(scope, x.into(), y.into(), z.into(), cube_dim.x, cube_dim.y).value(scope);
    let absolute_x = absolute_pos_x::expand(scope, cube_x.into(), x.into(), cube_dim.x);
    let absolute_y = absolute_pos_y::expand(scope, cube_y.into(), y.into(), cube_dim.y);
    let absolute_z = absolute_pos_z::expand(scope, cube_z.into(), z.into(), cube_dim.z);
    let absolute = absolute_pos::expand(scope, cube.into(), unit.into(), cube_dim.num_elems());

    builtins.set(Builtin::UnitPosX, x);
    builtins.set(Builtin::UnitPosY, y);
    builtins.set(Builtin::UnitPosZ, z);
    builtins.set(Builtin::UnitPos, unit);
    builtins.set(Builtin::PlanePos, unit);
    builtins.set(Builtin::AbsolutePosX, absolute_x.value(scope));
    builtins.set(Builtin::AbsolutePosY, absolute_y.value(scope));
    builtins.set(Builtin::AbsolutePosZ, absolute_z.value(scope));
    builtins.set(Builtin::AbsolutePos, absolute.value(scope));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cubes the loops over the cubes `first..end` of a grid visit, as x, y and z.
    fn visited(first: u64, end: u64, [count_x, count_y]: [u32; 2]) -> Vec<[u32; 3]> {
        let mut visited = Vec::new();
        let (first_row, end_row) = rows_of_cubes(first, end, count_x);
        for row in first_row..end_row {
            let (y, z) = row_position(row, count_y);
            let (start, stop) = cubes_in_row(row, first, end, count_x);
            visited.extend((start..stop).map(|x| [x, y, z]));
        }
        visited
    }

    #[test]
    fn a_range_of_cubes_visits_its_own_in_order() {
        let grid = [5, 3];
        let whole = visited(0, 60, grid);
        let expected: Vec<_> = (0..60)
            .map(|cube| [cube % 5, cube / 5 % 3, cube / 15])
            .collect();
        assert_eq!(whole, expected);
        for first in 0..60 {
            for end in first + 1..=60 {
                let range = first as usize..end as usize;
                assert_eq!(visited(first, end, grid), expected[range]);
            }
        }
    }

    #[test]
    fn a_unit_lies_where_its_position_in_the_cube_says() {
        for unit in 0..24 {
            let (x, y, z) = unit_position(unit, 4, 3);
            assert_eq!(unit_pos(x, y, z, 4, 3), unit);
            assert!(x < 4 && y < 3);
        }
    }
}
