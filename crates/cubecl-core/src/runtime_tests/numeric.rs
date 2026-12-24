use crate::{self as cubecl};
use alloc::{vec, vec::Vec};
use cubecl::prelude::*;
use cubecl_ir::{ElemType, FloatKind, IntKind, UIntKind, features::TypeUsage};
use cubecl_runtime::runtime::Runtime;

#[cube(launch)]
pub fn kernel_define<N: Numeric>(array: &mut [N], #[define(N)] _elem: ElemType) {
    array[UNIT_POS as usize] += N::cast_from(5.0f32);
}

#[cube(launch)]
pub fn kernel_define_many<N: Numeric, N2: Numeric>(
    array: &mut [N],
    second: &[N2],
    #[define(N, N2)] _defines: [ElemType; 2],
) {
    array[UNIT_POS as usize] += N::cast_from(second[UNIT_POS as usize]);
}

pub fn test_kernel_define<R: Runtime>(client: Client) {
    let handle = client.create_from_slice(f32::as_bytes(&[f32::new(0.0), f32::new(1.0)]));

    let elem = ElemType::Float(FloatKind::F32);

    kernel_define::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(2),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 2) },
        elem,
    );

    let actual = client.read_one_unchecked(handle);
    let actual = f32::from_bytes(&actual);

    assert_eq!(actual[0], f32::new(5.0));
    assert_eq!(actual[1], f32::new(6.0));
}

pub fn test_kernel_define_many<R: Runtime>(client: Client) {
    let first = client.create_from_slice(f32::as_bytes(&[f32::new(0.0), f32::new(1.0)]));
    let second = client.create_from_slice(u32::as_bytes(&[u32::new(5), u32::new(6)]));

    let elem_first = ElemType::Float(FloatKind::F32);
    let elem_second = ElemType::UInt(UIntKind::U32);

    kernel_define_many::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(2),
        unsafe { BufferArg::from_raw_parts(first.clone(), 2) },
        unsafe { BufferArg::from_raw_parts(second.clone(), 2) },
        [elem_first, elem_second],
    );

    let actual = client.read_one_unchecked(first);
    let actual = f32::from_bytes(&actual);

    assert_eq!(actual[0], f32::new(5.0));
    assert_eq!(actual[1], f32::new(7.0));
}

type Tf32 = tf32;

#[cube(launch)]
pub fn kernel_tf32_round_scalar(array: &mut [f32]) {
    if ABSOLUTE_POS < array.len() {
        let rounded = Tf32::cast_from(array[ABSOLUTE_POS]);
        array[ABSOLUTE_POS] = f32::cast_from(rounded);
    }
}

#[cube(launch)]
pub fn kernel_tf32_round_vector(array: &mut [Vector<f32, Const<4>>]) {
    if ABSOLUTE_POS < array.len() {
        let rounded = Vector::<tf32, Const<4>>::cast_from(array[ABSOLUTE_POS]);
        array[ABSOLUTE_POS] = Vector::<f32, Const<4>>::cast_from(rounded);
    }
}

pub fn test_tf32_scalar_and_vector_rounding<R: Runtime>(client: Client) {
    if !tf32::supported_uses(&client).contains(TypeUsage::Conversion) {
        return;
    }

    // TF32 has 10 fraction bits: its spacing at 1.0 is 1/1024.
    let step = 1.0f32 / 1024.0;
    let tie = 1.0 + step / 2.0;
    let cases = [
        (tie - f32::EPSILON, 1.0),
        (tie, 1.0 + step),
        (tie + f32::EPSILON, 1.0 + step),
        (-tie, -(1.0 + step)),
    ];
    let values = cases.map(|(input, _)| input);
    let expected = cases.map(|(_, expected)| expected);
    let launches = [
        kernel_tf32_round_scalar::launch,
        kernel_tf32_round_vector::launch,
    ];
    for (lanes, launch) in [1, 4].into_iter().zip(launches) {
        let handle = client.create_from_slice(f32::as_bytes(&values));
        launch(
            &client,
            CubeCount::new_single(),
            CubeDim::new_1d(32),
            unsafe { BufferArg::from_raw_parts(handle.clone(), values.len()) },
        );
        let bytes = client.read_one(handle).unwrap();
        assert_eq!(f32::from_bytes(&bytes), expected, "width={lanes}");
    }
}

/// What the shift tests fill their output with before the launch: no expected value.
const UNWRITTEN: u32 = 0x5A5A_5A5A;

/// Arithmetic shift of an `i32` reinterpreted from a `u32`: signedness must come from the shift,
/// not from where the operand came from.
#[cube(launch)]
pub fn kernel_shr_signed_from_unsigned(input: &[u32], output: &mut [i32]) {
    if ABSOLUTE_POS < input.len() {
        output[ABSOLUTE_POS] = i32::cast_from(input[ABSOLUTE_POS]) >> 1;
    }
}

#[cube(launch)]
pub fn kernel_shr_signed_from_unsigned_vector(
    input: &[Vector<u32, Const<4>>],
    output: &mut [Vector<i32, Const<4>>],
) {
    if ABSOLUTE_POS < input.len() {
        output[ABSOLUTE_POS] =
            Vector::<i32, Const<4>>::cast_from(input[ABSOLUTE_POS]) >> Vector::new(1);
    }
}

pub fn test_shr_signed_from_unsigned<R: Runtime>(client: Client) {
    let values = [0x8000_0000u32, 0xFFFF_FFF0, 0x7FFF_FFFF, 4];
    let expected = values.map(|v| (v as i32) >> 1);
    let launches = [
        kernel_shr_signed_from_unsigned::launch,
        kernel_shr_signed_from_unsigned_vector::launch,
    ];
    for (lanes, launch) in [1, 4].into_iter().zip(launches) {
        let input = client.create_from_slice(u32::as_bytes(&values));
        // Filled, so a launch that writes nothing fails rather than reading back memory an
        // earlier buffer left holding the expected values.
        let output = client.create_from_slice(i32::as_bytes(&[UNWRITTEN as i32; 4]));
        launch(
            &client,
            CubeCount::new_single(),
            CubeDim::new_1d(32),
            unsafe { BufferArg::from_raw_parts(input, values.len()) },
            unsafe { BufferArg::from_raw_parts(output.clone(), values.len()) },
        );
        let bytes = client.read_one(output).unwrap();
        assert_eq!(i32::from_bytes(&bytes), expected, "width={lanes}");
    }
}

/// The reverse: a logical shift of a `u32` reinterpreted from an `i32`.
#[cube(launch)]
pub fn kernel_shr_unsigned_from_signed(input: &[i32], output: &mut [u32]) {
    if ABSOLUTE_POS < input.len() {
        output[ABSOLUTE_POS] = u32::cast_from(input[ABSOLUTE_POS]) >> 1;
    }
}

#[cube(launch)]
pub fn kernel_shr_unsigned_from_signed_vector(
    input: &[Vector<i32, Const<4>>],
    output: &mut [Vector<u32, Const<4>>],
) {
    if ABSOLUTE_POS < input.len() {
        output[ABSOLUTE_POS] =
            Vector::<u32, Const<4>>::cast_from(input[ABSOLUTE_POS]) >> Vector::new(1);
    }
}

pub fn test_shr_unsigned_from_signed<R: Runtime>(client: Client) {
    let values = [i32::MIN, -16, i32::MAX, 4];
    let expected = values.map(|v| (v as u32) >> 1);
    let launches = [
        kernel_shr_unsigned_from_signed::launch,
        kernel_shr_unsigned_from_signed_vector::launch,
    ];
    for (lanes, launch) in [1, 4].into_iter().zip(launches) {
        let input = client.create_from_slice(i32::as_bytes(&values));
        // Filled, so a launch that writes nothing fails rather than reading back memory an
        // earlier buffer left holding the expected values.
        let output = client.create_from_slice(u32::as_bytes(&[UNWRITTEN; 4]));
        launch(
            &client,
            CubeCount::new_single(),
            CubeDim::new_1d(32),
            unsafe { BufferArg::from_raw_parts(input, values.len()) },
            unsafe { BufferArg::from_raw_parts(output.clone(), values.len()) },
        );
        let bytes = client.read_one(output).unwrap();
        assert_eq!(u32::from_bytes(&bytes), expected, "width={lanes}");
    }
}

/// `abs` of a scalar and of a vector in one kernel: one operation on two types.
#[cube(launch)]
pub fn kernel_abs_two_types(input: &[i32], vectors: &[Vector<i32, Const<4>>], output: &mut [i32]) {
    if UNIT_POS == 0 {
        output[0] = input[0].abs();
        output[1] = vectors[0].abs().vector_sum();
    }
}

pub fn test_abs_two_types<R: Runtime>(client: Client) {
    let input = client.create_from_slice(i32::as_bytes(&[-3, 5, -7, 0]));
    let output = client.create_from_slice(i32::as_bytes(&[UNWRITTEN as i32; 2]));
    kernel_abs_two_types::launch(
        &client,
        CubeCount::new_single(),
        CubeDim::new_single(),
        unsafe { BufferArg::from_raw_parts(input.clone(), 4) },
        unsafe { BufferArg::from_raw_parts(input, 4) },
        unsafe { BufferArg::from_raw_parts(output.clone(), 2) },
    );
    let bytes = client.read_one(output).unwrap();
    assert_eq!(i32::from_bytes(&bytes), [3, 15]);
}

/// Sums of vectors of two sizes in one kernel: one operation on two types.
#[cube(launch)]
pub fn kernel_vector_sum_two_types<N: Numeric>(
    fours: &[Vector<N, Const<4>>],
    twos: &[Vector<N, Const<2>>],
    output: &mut [N],
) {
    if UNIT_POS == 0 {
        output[0] = fours[0].vector_sum();
        output[1] = twos[0].vector_sum();
    }
}

fn vector_sum_two_types<N: Numeric + CubeElement + PartialEq>(client: Client) {
    let [one, two, three, four, sum] = [1, 2, 3, 4, 10].map(N::from_int);
    let input = client.create_from_slice(N::as_bytes(&[one, two, three, four]));
    let output = client.create_from_slice(N::as_bytes(&[N::from_int(0); 2]));
    kernel_vector_sum_two_types::launch::<N>(
        &client,
        CubeCount::new_single(),
        CubeDim::new_single(),
        unsafe { BufferArg::from_raw_parts(input.clone(), 4) },
        unsafe { BufferArg::from_raw_parts(input, 4) },
        unsafe { BufferArg::from_raw_parts(output.clone(), 2) },
    );
    let bytes = client.read_one(output).unwrap();
    assert_eq!(N::from_bytes(&bytes), [sum, three]);
}

pub fn test_float_vector_sum_two_types<R: Runtime>(client: Client) {
    vector_sum_two_types::<f32>(client);
}

pub fn test_integer_vector_sum_two_types<R: Runtime>(client: Client) {
    vector_sum_two_types::<u32>(client);
}

/// Numbers that become wider integers of the other sign.
#[cube(launch)]
pub fn kernel_widen_to_other_sign(
    unsigned: &[u32],
    signed: &[i32],
    from_unsigned: &mut [i64],
    from_signed: &mut [u64],
) {
    if UNIT_POS == 0 {
        from_unsigned[0] = i64::cast_from(unsigned[0]);
        from_signed[0] = u64::cast_from(signed[0]);
    }
}

/// The number is extended by its own sign, not by that of the integer it becomes.
pub fn test_widen_to_other_sign<R: Runtime>(client: Client) {
    let wide = [ElemType::Int(IntKind::I64), ElemType::UInt(UIntKind::U64)];
    if !wide.iter().all(|ty| client.properties().supports_type(*ty)) {
        return;
    }
    let number = i32::MIN;
    let input = client.create_from_slice(i32::as_bytes(&[number]));
    let from_unsigned = client.create_from_slice(i64::as_bytes(&[0]));
    let from_signed = client.create_from_slice(u64::as_bytes(&[0]));
    kernel_widen_to_other_sign::launch(
        &client,
        CubeCount::new_single(),
        CubeDim::new_single(),
        unsafe { BufferArg::from_raw_parts(input.clone(), 1) },
        unsafe { BufferArg::from_raw_parts(input, 1) },
        unsafe { BufferArg::from_raw_parts(from_unsigned.clone(), 1) },
        unsafe { BufferArg::from_raw_parts(from_signed.clone(), 1) },
    );
    let from_unsigned = client.read_one(from_unsigned).unwrap();
    let from_signed = client.read_one(from_signed).unwrap();
    assert_eq!(i64::from_bytes(&from_unsigned), [i64::from(number as u32)]);
    assert_eq!(u64::from_bytes(&from_signed), [number as u64]);
}

/// The same bits as a signed and as an unsigned number, both of which become `T`s. The first number
/// of a slice is cast to the other sign, the second one reinterpreted.
#[cube(launch)]
pub fn kernel_both_signs<T: Numeric, N: Size>(
    unsigned: &[Vector<u32, N>],
    signed: &[Vector<i32, N>],
    output: &mut [Vector<T, N>],
) {
    if UNIT_POS == 0 {
        let number = unsigned[0];
        output[0] = Vector::cast_from(Vector::<i32, N>::cast_from(number));
        output[1] = Vector::cast_from(number);
        let number = signed[0];
        output[2] = Vector::cast_from(Vector::<u32, N>::cast_from(number));
        output[3] = Vector::cast_from(number);
        let number = unsigned[1];
        output[4] = Vector::cast_from(Vector::<i32, N>::reinterpret(number));
        output[5] = Vector::cast_from(number);
        let number = signed[1];
        output[6] = Vector::cast_from(Vector::<u32, N>::reinterpret(number));
        output[7] = Vector::cast_from(number);
    }
}

fn both_signs<T: Numeric + CubeElement + PartialEq>(client: Client) {
    let limit = -i64::from(i32::MIN);
    let numbers = [-limit, limit, limit, -limit].map(T::from_int).repeat(2);
    for lanes in [1, 4] {
        let input = client.create_from_slice(i32::as_bytes(&vec![i32::MIN; 2 * lanes]));
        let output = client.create_from_slice(T::as_bytes(&vec![T::from_int(0); 8 * lanes]));
        kernel_both_signs::launch::<T>(
            &client,
            CubeCount::new_single(),
            CubeDim::new_single(),
            lanes,
            unsafe { BufferArg::from_raw_parts(input.clone(), 2 * lanes) },
            unsafe { BufferArg::from_raw_parts(input, 2 * lanes) },
            unsafe { BufferArg::from_raw_parts(output.clone(), 8 * lanes) },
        );
        let bytes = client.read_one(output).unwrap();
        let expected: Vec<T> = numbers.iter().flat_map(|n| vec![*n; lanes]).collect();
        assert_eq!(T::from_bytes(&bytes), expected, "width={lanes}");
    }
}

/// A cast between signed and unsigned leaves the bits alone, but not what the number is.
pub fn test_float_from_both_signs<R: Runtime>(client: Client) {
    both_signs::<f32>(client);
}

/// The same for a wider integer, which extends the number by its sign or by zeros.
pub fn test_wider_integer_from_both_signs<R: Runtime>(client: Client) {
    if !client
        .properties()
        .supports_type(ElemType::Int(IntKind::I64))
    {
        return;
    }
    both_signs::<i64>(client);
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_numeric {
    () => {
        use super::*;
        use cubecl_core::prelude::*;

        #[$crate::runtime_tests::test_log::test]
        fn test_kernel_define() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::numeric::test_kernel_define::<TestRuntime>(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_kernel_define_many() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::numeric::test_kernel_define_many::<TestRuntime>(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_tf32_scalar_and_vector_rounding() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::numeric::test_tf32_scalar_and_vector_rounding::<TestRuntime>(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_shr_signed_from_unsigned() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::numeric::test_shr_signed_from_unsigned::<TestRuntime>(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_shr_unsigned_from_signed() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::numeric::test_shr_unsigned_from_signed::<TestRuntime>(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_widen_to_other_sign() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::numeric::test_widen_to_other_sign::<TestRuntime>(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_float_from_both_signs() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::numeric::test_float_from_both_signs::<TestRuntime>(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_wider_integer_from_both_signs() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::numeric::test_wider_integer_from_both_signs::<TestRuntime>(
                client,
            );
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_abs_two_types() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::numeric::test_abs_two_types::<TestRuntime>(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_float_vector_sum_two_types() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::numeric::test_float_vector_sum_two_types::<TestRuntime>(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_integer_vector_sum_two_types() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::numeric::test_integer_vector_sum_two_types::<TestRuntime>(client);
        }
    };
}
