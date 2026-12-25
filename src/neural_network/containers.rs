use std::{
    fs,
    f32,
    mem,
    rc::Rc,
    path::Path,
    num::NonZero,
    num::NonZeroU64,
    convert,
    debug_assert_matches,
    fmt::{self, Debug},
    borrow::Borrow,
    collections::HashSet,
    ops::Range
};

#[allow(unused_imports)]
use std::{iter, cell::RefCell, marker::PhantomData, cmp::Ordering, collections::HashMap};

use serde::{Serialize, Deserialize};

use wgpu::util::DeviceExt;

use ywrapper::*;
use rawarray::*;
use live_ranges::*;
use optimizers::{
    OptimizerInterface,
    OptimizerInfo,
    OptimizerInfoPtr,
    Optimizer,
    PowerSignGradientInfo,
    AdamGradientInfo
};

mod shader_preprocessor;

mod ywrapper;
mod rawarray;
mod live_ranges;
pub mod optimizers;


pub type LayerType = YWrapper;
pub type LayerTypeRef<'a> = YWrapperRef<'a>;
pub type LayerTypeMut<'a> = YWrapperMut<'a>;

pub type LayerTypeVectorRef<'a> = YVectorWrapperRef<'a>;
pub type LayerTypeVectorMut<'a> = YVectorWrapperMut<'a>;

pub const LEAKY_SLOPE: f32 = 0.01;

const FLOAT_BYTES: usize = mem::size_of::<f32>();


pub fn close_enough(a: f32, b: f32, epsilon: f32) -> bool
{
    (a - b).abs() <= epsilon * a.abs().max(b.abs())
}

// i have no clue where else to put this
pub fn leaky_relu_d(value: f32) -> f32
{
    if value > 0.0
    {
        1.0
    } else
    {
        LEAKY_SLOPE
    }
}

fn get_raw_array(data: &[RawArray], raw_data_pointer: TensorRawDataPointer) -> &RawArray
{
    &data[raw_data_pointer.raw_index.0]
}

struct SendBuffer(wgpu::Buffer);
unsafe impl Send for SendBuffer {}

fn get_mapped_data<T: bytemuck::Pod + wgpu::WasmNotSend>(
    output_buffer: SendBuffer,
    result: Result<(), wgpu::BufferAsyncError>
) -> Box<[T]>
{
    if let Err(err) = result
    {
        panic!("error mapping tensor: {err}");
    }

    let output = {
        let view: wgpu::BufferView = output_buffer.0.get_mapped_range(..).unwrap();

        let data: &[u8] = &view;
        let data: &[T] = bytemuck::cast_slice(data);

        data.into()
    };

    output_buffer.0.unmap();

    output
}

fn get_buffer_blocking<T: bytemuck::Pod + wgpu::WasmNotSend>(
    device: &wgpu::Device,
    output_buffer: &wgpu::Buffer
) -> Box<[T]>
{
    output_buffer.map_async(wgpu::MapMode::Read, .., |result|
    {
        if let Err(err) = result
        {
            panic!("error mapping tensor: {err}");
        }
    });

    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();

    let output = {
        let view: wgpu::BufferView = output_buffer.get_mapped_range(..).unwrap();

        let data: &[u8] = &view;
        let data: &[T] = bytemuck::cast_slice(data);

        data.into()
    };

    output_buffer.unmap();

    output
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorShape
{
    pub rows: usize,
    pub columns: usize,
    pub batch_size: usize
}

impl TensorShape
{
    pub fn size(&self) -> usize
    {
        self.rows * self.columns * self.batch_size
    }

    pub fn single_size(&self) -> usize
    {
        self.rows * self.columns
    }

    pub fn is_batched_scalar(&self) -> bool
    {
        self.rows == 1 && self.columns == 1
    }

    pub fn batch_range(&self, batch_index: usize) -> Range<usize>
    {
        let size = self.single_size();

        (batch_index * size)..((batch_index + 1) * size)
    }
}

#[derive(Debug)]
pub struct Softmaxer;

impl Softmaxer
{
    #[allow(dead_code)]
    pub fn softmax_temperature(mut layer: LayerTypeMut, temperature: f32)
    {
        if temperature != 1.0
        {
            layer.mul_scalar_inplace(temperature.recip());
        }

        Self::softmax(layer)
    }

    pub fn softmax(mut layer: LayerTypeMut)
    {
        let biggest_value = layer.as_ref().max_value();

        layer.sub_scalar_inplace(biggest_value);

        layer.exp_inplace();

        let s = layer.as_ref().sum();

        layer.mul_scalar_inplace(s.recip());
    }

    pub fn pick_weighed_inner<I, T>(mut iter: I) -> usize
    where
        T: Borrow<f32>,
        I: Iterator<Item=T> + ExactSizeIterator
    {
        let mut c = fastrand::f32();

        let max_index = iter.len() - 1;

        iter.position(|v|
        {
            c -= v.borrow();

            c <= 0.0
        }).unwrap_or(max_index)
    }

    pub fn highest_index<'b, I>(iter: I) -> usize
    where
        I: Iterator<Item=&'b f32>
    {
        iter.enumerate().max_by(|a, b|
        {
            a.1.partial_cmp(b.1).unwrap()
        }).unwrap().0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RecorderState
{
    Recording,
    AwaitingGradient,
    AwaitingResolve,
    Ready
}

impl RecorderState
{
    fn before_or_at(self, other: Self) -> bool
    {
        let as_id = |s|
        {
            match s
            {
                Self::Recording => 0,
                Self::AwaitingGradient => 1,
                Self::AwaitingResolve => 2,
                Self::Ready => 3
            }
        };

        as_id(self) <= as_id(other)
    }
}

struct ForceNoPretty<T>(T);
impl<T: Debug> Debug for ForceNoPretty<T>
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result
    {
        write!(f, "{:?}", self.0)
    }
}

struct LayerNoLong<'a>(usize, &'a LayerType);

impl Debug for LayerNoLong<'_>
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result
    {
        if self.1.total_len() > self.0
        {
            let shape = self.1.shape();

            write!(
                f,
                "{{rows: {}, columns: {}, batch_size: {}, values: (has {} values)}}",
                shape.rows,
                shape.columns,
                shape.batch_size,
                self.1.total_len()
            )
        } else
        {
            LayerType::fmt(self.1, f)
        }
    }
}

#[derive(Debug, Clone)]
enum TensorMemoryValue
{
    Value(LayerType),
    Size{rows: usize, columns: usize, batch_size: usize}
}

impl From<TensorShape> for TensorMemoryValue
{
    fn from(TensorShape{rows, columns, batch_size}: TensorShape) -> Self
    {
        Self::Size{rows, columns, batch_size}
    }
}

impl TensorMemoryValue
{
    fn tensor_shape(&self) -> TensorShape
    {
        match self
        {
            Self::Value(tensor) => tensor.shape(),
            Self::Size{rows, columns, batch_size} => TensorShape{rows: *rows, columns: *columns, batch_size: *batch_size}
        }
    }
}

#[derive(Debug, Clone)]
struct TensorMemorySlot
{
    memory: Option<TensorIndex>,
    value: TensorMemoryValue
}

struct SlotNoLong<'a>(usize, &'a TensorMemorySlot);

impl Debug for SlotNoLong<'_>
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result
    {
        let mut head = f.debug_struct("TensorMemorySlot");

        let head = head.field("memory", &self.1.memory);

        match &self.1.value
        {
            TensorMemoryValue::Value(x) => head.field("value", &LayerNoLong(self.0, x)).finish(),
            x => head.field("value", x).finish()
        }
    }
}

struct DebugStringRaw(String);

impl Debug for DebugStringRaw
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result
    {
        write!(f, "{}", &self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StoreCheckKey<P, R>
{
    PreResolve(P),
    Resolved(R)
}

#[cfg(debug_assertions)]
fn verify_store_check<T: Eq, K: Eq + Debug + Copy>(
    store_checks: &Vec<StoreCheckKey<T, K>>,
    index: K,
    name: &str
)
{
    debug_assert!(
        store_checks.contains(&StoreCheckKey::Resolved(index)),
        "store_{name}_as_output must be called on {index:?}"
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TensorRawDataPointer
{
    raw_index: TensorIndexRaw,
    shape: TensorShape
}

impl Debug for TensorRawDataPointer
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result
    {
        write!(f, "{{[{}x{}; {}] {:?}}}", self.shape.rows, self.shape.columns, self.shape.batch_size, self.raw_index)
    }
}

impl TensorRawDataPointer
{
    fn undefined() -> Self
    {
        Self{
            raw_index: TensorIndexRaw::undefined(),
            shape: TensorShape{
                rows: 0,
                columns: 0,
                batch_size: 0
            }
        }
    }

    fn to_linear_pointer(self) -> LinearRawDataPointer
    {
        LinearRawDataPointer{raw_index: self.raw_index, size: self.shape.size()}
    }

    pub fn range(&self) -> Range<usize>
    {
        self.raw_index.0..(self.raw_index.0 + self.shape.size())
    }

    pub fn size(&self) -> usize
    {
        self.shape.size()
    }
}

#[derive(Debug, Clone)]
struct LoopInputInfo
{
    condition: LoopInputCondition,
    input: InputType
}

#[derive(Debug, Clone)]
struct LoopInfo
{
    times: usize,
    times_total: usize,
    current_index: usize,
    reversed: bool,
    loops_gradient: Option<LoopIndex>,
    gradient_of_loop: Option<LoopIndex>,
    kept_inside: Vec<DiffValue>,
    defined_values: Vec<DiffValue>,
    used_values: Vec<DiffValue>,
    input_values: LoopValuesIndex,
    stack_values: LoopStackIndex,
    inputs: Vec<Option<LoopInputInfo>>,
    expected_pairs: Vec<(DiffValue, DiffValue)>
}

impl LoopInfo
{
    fn is_first(&self) -> bool
    {
        self.times == self.times_total
    }
}

#[allow(dead_code)]
struct LoopInfoDebug<'a>
{
    memory: &'a OperationsRecorderMemory,
    info: &'a LoopInfo
}

impl Debug for LoopInfoDebug<'_>
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result
    {
        let info = self.info;

        let fmd = |values: &[DiffValue]| -> ForceNoPretty<Vec<DebugStringRaw>>
        {
            ForceNoPretty(values.iter().map(|x| DebugStringRaw(self.memory.format_variable(*x))).collect::<Vec<_>>())
        };

        let kept_inside = fmd(&info.kept_inside);
        let defined_values = fmd(&info.defined_values);
        let used_values = fmd(&info.used_values);

        let mut struct_info = f.debug_struct("LoopInfo");

        let expected_pairs = info.expected_pairs.iter().map(|(source, target)|
        {
            ForceNoPretty((DebugStringRaw(self.memory.format_variable(*source)), DebugStringRaw(self.memory.format_variable(*target))))
        }).collect::<Vec<_>>();

        struct_info.field("times", &DebugStringRaw(format!("{}/{}", info.times, info.times_total)))
            .field("current_index", &info.current_index)
            .field("reversed", &info.reversed)
            .field("loops_gradient", &ForceNoPretty(&info.loops_gradient))
            .field("gradient_of_loop", &ForceNoPretty(&info.gradient_of_loop))
            .field("kept_inside", &kept_inside)
            .field("defined_values", &defined_values)
            .field("used_values", &used_values)
            .field("input_values", &ForceNoPretty(&info.input_values))
            .field("inputs", &info.inputs)
            .field("expected_pairs", &expected_pairs)
            .finish()
    }
}

fn set_inside_loop_context(inside_loop: &mut Option<LoopIndex>, op: &StandardGradientOp) -> bool
{
    match op
    {
        GradientOp::Jump(JumpInfo::JumpTo{index, ..}) =>
        {
            debug_assert!(inside_loop.is_none());

            *inside_loop = Some(*index);

            true
        },
        GradientOp::Jump(JumpInfo::JumpFrom(_)) =>
        {
            debug_assert!(inside_loop.is_some());

            *inside_loop = None;

            true
        },
        _ => false
    }
}

#[cfg(debug_assertions)]
#[derive(Debug, Default, Clone)]
struct LoopStackValue<T, TargetType>
{
    value: T,
    source: Option<TargetType>
}

#[cfg(debug_assertions)]
impl<T, TargetType> From<T> for LoopStackValue<T, TargetType>
{
    fn from(value: T) -> Self
    {
        Self{value, source: None}
    }
}

#[allow(dead_code)]
trait Targettable
{
    fn convert(self, recorder: &OperationsRecorder) -> Option<DiffValue>;
}

impl Targettable for ValueIndex
{
    fn convert(self, _recorder: &OperationsRecorder) -> Option<DiffValue> { Some(DiffValue::Value(self)) }
}

impl Targettable for TensorRawDataPointer
{
    fn convert(self, recorder: &OperationsRecorder) -> Option<DiffValue>
    {
        recorder.memory.raw_ptr_to_ptr(self.to_linear_pointer()).map(DiffValue::Tensor)
    }
}

#[cfg(debug_assertions)]
impl<T, TargetType: Targettable> LoopStackValue<T, TargetType>
{
    fn get_stack_value_for(
        self,
        recorder: &OperationsRecorder,
        loop_index: LoopIndex,
        target: TargetType
    ) -> T
    {
        let expected_pairs = &recorder.loops[loop_index.0].expected_pairs;

        let source = self.source.expect("source must be initialized").convert(recorder);
        let target = target.convert(recorder);

        if let (Some(source), Some(target)) = (source, target)
        {
            let target_fmt = recorder.memory.format_variable(target);

            let (expected_source, _target) = expected_pairs.iter().find(|(_, expected_target)|
            {
                *expected_target == target
            }).expect("pop target must exist").clone();

            assert_eq!(
                expected_source, source,
                "stack operation expected to push from {} and pop to {}, instead pushed from {} and popped to {}",
                recorder.memory.format_variable(expected_source),
                target_fmt,
                recorder.memory.format_variable(source),
                target_fmt
            );
        }

        self.value
    }

    fn set_source(&mut self, source: TargetType)
    {
        self.source = Some(source);
    }
}

#[cfg(not(debug_assertions))]
#[derive(Debug, Default, Clone)]
struct LoopStackValue<T, TargetType>
{
    value: T,
    target_type: PhantomData<TargetType>
}

#[cfg(not(debug_assertions))]
impl<T, TargetType> From<T> for LoopStackValue<T, TargetType>
{
    fn from(value: T) -> Self
    {
        Self{value, target_type: PhantomData}
    }
}

#[cfg(not(debug_assertions))]
impl<T, TargetType> LoopStackValue<T, TargetType>
{
    fn get_stack_value_for(
        self,
        _recorder: &OperationsRecorder,
        _loop_index: LoopIndex,
        _target: TargetType
    ) -> T
    {
        self.value
    }

    fn set_source(&self, _x: TargetType) {}
}

#[derive(Debug, Clone, Copy)]
pub enum LoopInputCondition
{
    ExistsNonLast,
    ExistsLast,
    ExistsNonFirst,
    Always
}

impl From<JumpCondition> for LoopInputCondition
{
    fn from(value: JumpCondition) -> Self
    {
        match value
        {
            JumpCondition::IfLast => Self::ExistsNonLast,
            JumpCondition::IfNotLast => Self::ExistsLast,
            JumpCondition::IfFirst => Self::ExistsNonFirst
        }
    }
}

impl LoopInputCondition
{
    fn combine_with_loop_condition(self, condition: JumpCondition) -> Self
    {
        let condition: Self = condition.into();

        match (self, condition)
        {
            (_, Self::Always) => unreachable!(),
            (Self::ExistsNonLast, Self::ExistsNonLast) => self,
            (Self::ExistsLast, Self::ExistsLast) => self,
            (Self::ExistsNonFirst, Self::ExistsNonFirst) => self,
            (Self::ExistsLast, Self::ExistsNonFirst)
            | (Self::ExistsNonFirst, Self::ExistsLast) => unreachable!(),
            (Self::ExistsNonLast, Self::ExistsLast)
            | (Self::ExistsLast, Self::ExistsNonLast)
            | (Self::ExistsNonLast, Self::ExistsNonFirst)
            | (Self::ExistsNonFirst, Self::ExistsNonLast) => Self::Always,
            (Self::Always, _) => Self::Always
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum LoopInputs
{
    Values(Vec<OwnedInputType>),
    Dependent(usize)
}

impl From<Vec<OwnedInputType>> for LoopInputs
{
    fn from(inputs: Vec<OwnedInputType>) -> Self
    {
        Self::Values(inputs)
    }
}

#[derive(Debug, Clone)]
struct LoopValues
{
    input_values: LoopInputs
}

impl Default for LoopValues
{
    fn default() -> Self
    {
        Self{
            input_values: LoopInputs::Values(Vec::new())
        }
    }
}

#[derive(Debug, Default, Clone)]
struct LoopStack
{
    values_stack: Vec<LoopStackValue<f32, ValueIndex>>,
    tensors_stack: Vec<LoopStackValue<usize, TensorRawDataPointer>>
}

#[derive(Debug, Clone)]
struct RawJumpInfo
{
    loop_index: LoopIndex,
    operation_index: GradientOperationIndex
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct LoopValuesIndex(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct LoopStackIndex(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopIndex(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScratchBufferIndex(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UniformBufferIndex(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedIndex(usize);

#[derive(Debug, Clone)]
enum OperationsTarget
{
    Normal,
    Loop(LoopOperationIndex)
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum InputCheckType
{
    Ptr(TensorPtr),
    Index(TensorIndex)
}

impl From<TensorPtr> for InputCheckType
{
    fn from(x: TensorPtr) -> Self
    {
        Self::Ptr(x)
    }
}

impl From<TensorIndex> for InputCheckType
{
    fn from(x: TensorIndex) -> Self
    {
        Self::Index(x)
    }
}

#[derive(Debug, Clone)]
struct PhiOtherSelectorRecording
{
    first: DiffWrapper,
    other: Option<DiffWrapper>,
    value_index: Option<PhiOtherSelectorIndex>,
    gradient_index: Option<PhiOtherSelectorIndex>
}

#[derive(Debug, Clone)]
struct PhiOtherSelectorValue
{
    loop_index: LoopIndex,
    is_set: bool
}

#[derive(Debug)]
struct AssignedInfo
{
    value: DiffValue,
    operation_index: GradientOperationIndex,
    extra_operation_index: Option<GradientOperationIndex>,
    loop_selected: Option<LoopIndex>
}

#[derive(Debug)]
struct LoopSelectorInfo
{
    next_total: DiffValue,
    next_previous: DiffValue,
    other: DiffValue
}

#[derive(Debug, Clone)]
struct UsedStackValueInfo
{
    loop_index: LoopIndex,
    source: DiffValue,
    target: DiffValue
}

#[cfg(debug_assertions)]
#[derive(Debug, Clone)]
struct VariableNames(HashMap<DiffValue, String>);

#[cfg(debug_assertions)]
impl VariableNames
{
    fn new() -> Self
    {
        Self(HashMap::new())
    }

    fn format_variable<V: Into<DiffValue> + Clone + Debug>(&self, variable: V) -> String
    {
        let value: DiffValue = variable.clone().into();

        self.0.get(&value).cloned().unwrap_or_else(|| format!("{variable:?}"))
    }
}

#[cfg(not(debug_assertions))]
#[derive(Debug, Clone)]
struct VariableNames;

#[cfg(not(debug_assertions))]
impl VariableNames
{
    fn new() -> Self { Self }

    fn format_variable(&self, variable: impl Debug) -> String
    {
        format!("{variable:?}")
    }
}

#[cfg(debug_assertions)]
#[derive(Clone)]
struct SetTensorMemoryChecks
{
    set_ptrs: Vec<TensorPtr>,
    allow_unread: Vec<StoreCheckKey<DiffValue, DiffValueRaw>>,
    allow_reassign: Vec<StoreCheckKey<DiffValue, DiffValueRaw>>,
    unread_memory: Vec<DiffValueRaw>,
    read_memory: Vec<DiffValueRaw>,
    set_memory: Vec<DiffValueRaw>
}

#[cfg(debug_assertions)]
struct SetTensorMemoryChecksDebug<'a>
{
    memory: &'a OperationsRecorderMemory,
    info: &'a SetTensorMemoryChecks
}

#[cfg(debug_assertions)]
impl Debug for SetTensorMemoryChecksDebug<'_>
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result
    {
        let fm = |x: &DiffValueRaw|
        {
            DebugStringRaw(self.memory.format_diff_value_raw(*x))
        };

        let fv = |x: &[DiffValueRaw]| -> Vec<_>
        {
            x.iter().map(fm).collect()
        };

        let fsck = |x: &[_]| -> Vec<_>
        {
            x.iter().map(|x|
            {
                DebugStringRaw(match *x
                {
                    StoreCheckKey::PreResolve(x) => self.memory.format_variable(x),
                    StoreCheckKey::Resolved(x) => self.memory.format_diff_value_raw(x)
                })
            }).collect()
        };

        f.debug_struct("SetTensorMemoryChecks")
            .field("set_ptrs", &self.info.set_ptrs.iter().map(|x| self.memory.format_variable(*x)).collect::<Vec<_>>())
            .field("allow_unread", &fsck(&self.info.allow_unread))
            .field("allow_reassign", &fsck(&self.info.allow_reassign))
            .field("unread_memory", &fv(&self.info.unread_memory))
            .field("read_memory", &fv(&self.info.read_memory))
            .field("set_memory", &fv(&self.info.set_memory))
            .finish()
    }
}

#[cfg(debug_assertions)]
impl SetTensorMemoryChecks
{
    fn new() -> Self
    {
        Self{
            set_ptrs: Vec::new(),
            allow_unread: Vec::new(),
            allow_reassign: Vec::new(),
            unread_memory: Vec::new(),
            read_memory: Vec::new(),
            set_memory: Vec::new()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LinearRawDataPointer
{
    raw_index: TensorIndexRaw,
    size: usize
}

impl From<TensorRawDataPointer> for LinearRawDataPointer
{
    fn from(ptr: TensorRawDataPointer) -> Self
    {
        ptr.to_linear_pointer()
    }
}

impl LinearRawDataPointer
{
    fn undefined() -> Self
    {
        Self{raw_index: TensorIndexRaw::undefined(), size: 0}
    }

    fn with_shape(self, shape: TensorShape) -> TensorRawDataPointer
    {
        debug_assert_eq!(shape.size(), self.size);

        TensorRawDataPointer{raw_index: self.raw_index, shape}
    }

    #[allow(dead_code)]
    fn range(&self) -> Range<usize>
    {
        self.raw_index.0..(self.raw_index.0 + self.size)
    }
}

pub struct OperationsRecorderMemory
{
    values: Vec<f32>,
    tensors: Vec<LinearRawDataPointer>,
    live_ranges: LiveRanges,
    tensors_memory: Vec<TensorMemorySlot>,
    tensors_raw_data: Vec<RawArray>,
    one_hot_layers: Vec<OneHotLayer>,
    one_hot_buffers: Vec<Option<TensorRawDataPointer>>,
    phi_other_selectors_values: Vec<PhiOtherSelectorValue>,
    seeds: Vec<u64>,
    variable_names: VariableNames,
    store_tensors_check: Vec<StoreCheckKey<TensorPtr, TensorIndex>>,
    input_raw_check: Vec<DiffValue>,
    forced_same_memory: Vec<Vec<TensorPtr>>,
    allow_after_coalesce_use: Vec<TensorPtr>,
    #[cfg(debug_assertions)]
    set_tensor_memory: RefCell<SetTensorMemoryChecks>,
    #[cfg(debug_assertions)]
    tensor_inputs: Vec<TensorPtr>,
    #[cfg(debug_assertions)]
    allow_discard: Vec<TensorPtr>,
    #[cfg(debug_assertions)]
    set_tensors_check: Vec<InputCheckType>,
    #[cfg(debug_assertions)]
    store_values_check: Vec<StoreCheckKey<ValueIndex, ValueIndex>>
}

impl Debug for OperationsRecorderMemory
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result
    {
        let max_length = 50;

        let mut s = f.debug_struct("OperationsRecorderMemory");

        let forced_same_memory = &self.forced_same_memory.iter()
            .map(|same_memory| same_memory.iter().map(|x| self.format_variable(*x)).map(ForceNoPretty).collect::<Vec<_>>())
            .map(ForceNoPretty)
            .collect::<Vec<_>>();

        s.field("live_ranges", &self.live_ranges)
            .field("tensors_memory", &self.tensors_memory.iter().map(|x| ForceNoPretty(SlotNoLong(max_length, x))).collect::<Vec<_>>())
            .field("values", &ForceNoPretty(&self.values))
            .field("tensors", &self.tensors.iter().map(ForceNoPretty).collect::<Vec<_>>())
            .field("tensors_raw_data", &DebugStringRaw(format!("{} values", self.tensors_raw_data.len())))
            .field("one_hot_layers", &self.one_hot_layers)
            .field("one_hot_buffers", &self.one_hot_buffers)
            .field("phi_other_selectors_values", &self.phi_other_selectors_values)
            .field("seeds", &self.seeds)
            .field("store_tensors_check", &self.store_tensors_check.iter().map(ForceNoPretty).collect::<Vec<_>>())
            .field("input_raw_check", &self.input_raw_check.iter().map(ForceNoPretty).collect::<Vec<_>>())
            .field("forced_same_memory", forced_same_memory)
            .field("allow_after_coalesce_use", &self.allow_after_coalesce_use.iter().map(ForceNoPretty).collect::<Vec<_>>());

        #[cfg(debug_assertions)]
        {
            let mut variable_names = self.variable_names.0.iter().collect::<Vec<_>>();

            variable_names.sort_by(|a, b|
            {
                match (&a.0, &b.0)
                {
                    (DiffValue::Value(_), DiffValue::Tensor(_)) => Ordering::Less,
                    (DiffValue::Value(_), DiffValue::OneHot(_)) => Ordering::Less,
                    (DiffValue::OneHot(_), DiffValue::Tensor(_)) => Ordering::Less,
                    (DiffValue::OneHot(_), DiffValue::Value(_)) => Ordering::Greater,
                    (DiffValue::Tensor(_), DiffValue::Value(_)) => Ordering::Greater,
                    (DiffValue::Tensor(_), DiffValue::OneHot(_)) => Ordering::Greater,
                    (DiffValue::Value(a), DiffValue::Value(b)) => a.0.cmp(&b.0),
                    (DiffValue::OneHot(a), DiffValue::OneHot(b)) => a.0.cmp(&b.0),
                    (DiffValue::Tensor(a), DiffValue::Tensor(b)) => a.0.cmp(&b.0)
                }
            });

            let variable_names = variable_names.into_iter().map(|(key, value)|
            {
                let key = match key
                {
                    DiffValue::Tensor(x) => format!("{x:?}"),
                    DiffValue::OneHot(x) => format!("{x:?}"),
                    DiffValue::Value(x) => format!("{x:?}")
                };

                DebugStringRaw(format!("{key}: {value}"))
            }).collect::<Vec<_>>();

            s.field("set_tensor_memory", &SetTensorMemoryChecksDebug{info: &self.set_tensor_memory.borrow(), memory: self})
                .field("variable_names", &variable_names)
                .field("tensor_inputs", &self.tensor_inputs.iter().map(ForceNoPretty).collect::<Vec<_>>())
                .field("allow_discard", &self.allow_discard.iter().map(ForceNoPretty).collect::<Vec<_>>())
                .field("set_tensors_check", &self.set_tensors_check.iter().map(ForceNoPretty).collect::<Vec<_>>())
                .field("store_values_check", &self.store_values_check.iter().map(ForceNoPretty).collect::<Vec<_>>());
        }

        s.finish()
    }
}

#[allow(dead_code)]
impl OperationsRecorderMemory
{
    pub fn new() -> Self
    {
        Self{
            live_ranges: LiveRanges::default(),
            tensors_memory: Vec::new(),
            values: Vec::new(),
            tensors: Vec::new(),
            tensors_raw_data: Vec::new(),
            one_hot_layers: Vec::new(),
            one_hot_buffers: Vec::new(),
            phi_other_selectors_values: Vec::new(),
            seeds: Vec::new(),
            variable_names: VariableNames::new(),
            store_tensors_check: Vec::new(),
            input_raw_check: Vec::new(),
            forced_same_memory: Vec::new(),
            allow_after_coalesce_use: Vec::new(),
            #[cfg(debug_assertions)]
            set_tensor_memory: RefCell::new(SetTensorMemoryChecks::new()),
            #[cfg(debug_assertions)]
            tensor_inputs: Vec::new(),
            #[cfg(debug_assertions)]
            allow_discard: Vec::new(),
            #[cfg(debug_assertions)]
            set_tensors_check: Vec::new(),
            #[cfg(debug_assertions)]
            store_values_check: Vec::new()
        }
    }

    fn new_tensor_index(&mut self, value: TensorMemoryValue) -> TensorPtr
    {
        let id = self.tensors_memory.len();

        self.live_ranges.tensors.push(LiveRange::default());
        self.tensors_memory.push(TensorMemorySlot{value, memory: None});

        TensorPtr(id)
    }

    fn new_value_index(&mut self) -> ValueIndex
    {
        let id = self.values.len();

        self.live_ranges.values.push(LiveRange::default());
        self.values.push(0.0);

        ValueIndex(id)
    }

    fn new_diff_intermediate(
        &mut self,
        other: DiffValue,
        f: impl FnOnce((DiffValue, DiffValue))
    ) -> DiffValue
    {
        match other
        {
            DiffValue::Value(other) =>
            {
                let next = self.new_value_index();
                f((next.into(), other.into()));

                DiffValue::Value(next)
            },
            DiffValue::Tensor(other) =>
            {
                let shape = self.tensor_shape_value(other);

                let next = self.new_tensor_index(shape);
                f((next.into(), other.into()));

                DiffValue::Tensor(next)
            },
            DiffValue::OneHot(_) => unimplemented!()
        }
    }

    fn new_tensor(&mut self, has_gradient: bool, value: TensorMemoryValue) -> DiffTensorPtr
    {
        let gradient_shape = value.tensor_shape();

        self.new_tensor_full_shape(has_gradient, value, gradient_shape.into())
    }

    fn new_tensor_full_shape(&mut self, has_gradient: bool, value: TensorMemoryValue, gradient_size_value: TensorMemoryValue) -> DiffTensorPtr
    {
        DiffTensorPtr{
            index: self.new_tensor_index(value),
            gradient: has_gradient.then(|| self.new_tensor_index(gradient_size_value))
        }
    }

    fn new_value(&mut self, has_gradient: bool) -> DiffScalar
    {
        DiffScalar{
            index: self.new_value_index(),
            gradient: has_gradient.then(|| self.new_value_index())
        }
    }

    fn set_value(&mut self, index: ValueIndex, value: f32)
    {
        self.values[index.0] = value
    }

    fn set_new_value(&mut self, value: f32) -> DiffScalar
    {
        let scalar = self.new_value(false);
        self.set_value(scalar.as_value(), value);

        self.live_ranges.inputs.push(scalar.as_value().into());

        scalar
    }

    fn set_tensor_inner(&mut self, raw_array_memory: &mut RawArrayMemory, index: LinearRawDataPointer, bytes: &[u8])
    {
        let input_buffer = &self.tensors_raw_data[index.raw_index.0].buffer;

        let mut view = raw_array_memory.staging_belt.write_buffer(
            raw_array_memory.encoder.as_mut().unwrap(),
            input_buffer,
            0,
            NonZero::new(bytes.len() as u64).unwrap()
        );

        view.copy_from_slice(bytes);
    }

    fn zero_tensor_inner(
        &mut self,
        raw_array_memory: &mut RawArrayMemory,
        index: LinearRawDataPointer,
        offset: wgpu::BufferAddress,
        size: Option<wgpu::BufferAddress>
    )
    {
        let input_buffer = &self.tensors_raw_data[index.raw_index.0].buffer;

        raw_array_memory.encoder.as_mut().unwrap().clear_buffer(input_buffer, offset, Some(size.unwrap_or_else(|| input_buffer.size())));
    }

    fn get_tensor_blocking(
        &self,
        raw_array_memory: &RawArrayMemory,
        index: ShapedTensorIndex
    ) -> LayerType
    {
        #[cfg(debug_assertions)]
        {
            verify_store_check(&self.store_tensors_check, index.index, "tensor");

            self.verify_raw_ptr_use_index(index.index);
        }

        self.get_tensor_blocking_unchecked(raw_array_memory, index)
    }

    fn get_tensor_async(
        &self,
        raw_array_memory: &mut RawArrayMemory,
        index: ShapedTensorIndex,
        f: impl FnOnce(LayerType) + Send + 'static
    )
    {
        #[cfg(debug_assertions)]
        {
            verify_store_check(&self.store_tensors_check, index.index, "tensor");
        }

        self.get_tensor_async_unchecked(raw_array_memory, index, f)
    }

    fn resolve_tensor_ptr(&self, index_ptr: TensorPtr) -> TensorIndex
    {
        let index = self.tensors_memory[index_ptr.0].memory.unwrap_or_else(||
        {
            panic!("{} must be resolved", self.format_variable(index_ptr))
        });

        debug_assert_ne!(index, TensorIndex::undefined());

        index
    }

    fn resolve_shaped_tensor_index(&self, index: ShapedTensorIndex) -> TensorRawDataPointer
    {
        self.tensors[index.index.0].with_shape(index.shape)
    }

    fn allow_after_coalesce_use(&mut self, value: TensorPtr)
    {
        self.allow_after_coalesce_use.push(value);
    }

    fn force_same_memory(&mut self, before: TensorPtr, after: TensorPtr)
    {
        if let Some(same_memories) = self.forced_same_memory.iter_mut().find(|x| x.contains(&before) || x.contains(&after))
        {
            if same_memories.contains(&before)
            {
                same_memories.push(after);
            } else
            {
                same_memories.push(before);
            }
        } else
        {
            self.forced_same_memory.push(vec![before, after]);
        }
    }

    fn get_tensor_blocking_unchecked(
        &self,
        raw_array_memory: &RawArrayMemory,
        index: ShapedTensorIndex
    ) -> LayerType
    {
        let info = self.resolve_shaped_tensor_index(index);
        debug_assert_ne!(info, TensorRawDataPointer::undefined(), "{index:?} location is undefined");

        self.get_tensor_blocking_ptr(raw_array_memory, info).map(|(data, shape)|
        {
            LayerType::from_raw(data, shape)
        }).unwrap_or_else(||
        {
            panic!("tried to get non output tensor: {}", self.format_tensor_index(index.index));
        })
    }

    fn get_tensor_async_unchecked(
        &self,
        raw_array_memory: &mut RawArrayMemory,
        index: ShapedTensorIndex,
        f: impl FnOnce(LayerType) + wgpu::WasmNotSend + 'static
    )
    {
        let info = self.resolve_shaped_tensor_index(index);
        debug_assert_ne!(info, TensorRawDataPointer::undefined(), "{index:?} location is undefined");

        let Some(output_buffer) = self.tensors_raw_data[info.raw_index.0].output_buffer.as_ref() else {
            panic!("tried to get non output tensor: {}", self.format_tensor_index(index.index));
        };

        raw_array_memory.map_on_submit_buffers.push(AsyncBufferReader{
            buffer: output_buffer.clone(),
            index: index.index,
            callback: Some(Box::new(move |data| f(LayerType::from_raw(data, info.shape))))
        });
    }

    fn get_tensor_blocking_ptr<T: bytemuck::Pod + Send>(
        &self,
        raw_array_memory: &RawArrayMemory,
        info: TensorRawDataPointer
    ) -> Option<(Box<[T]>, TensorShape)>
    {
        let output_buffer = self.tensors_raw_data[info.raw_index.0].output_buffer.as_ref()?;

        Some((get_buffer_blocking::<T>(&raw_array_memory.device, output_buffer), info.shape))
    }

    fn set_one_hot(&mut self, raw_array_memory: &mut RawArrayMemory, index: OneHotIndex, value: OneHotLayer)
    {
        #[cfg(debug_assertions)]
        {
            self.verify_raw_ptr_assign_index(index);
        }

        let index = self.one_hot_buffers[index.0].unwrap();

        debug_assert_eq!(index.shape.batch_size, value.batch_size);
        debug_assert_eq!(index.shape.rows, value.count);

        let bytes: &[u8] = bytemuck::cast_slice(&value.positions);

        self.set_tensor_inner(raw_array_memory, index.into(), bytes)
    }

    fn tensor_shape(&self, tensor: TensorPtr) -> TensorShape
    {
        self.tensors_memory[tensor.0].value.tensor_shape()
    }

    fn one_hot_batch_size(&self, index: OneHotIndex) -> usize
    {
        self.one_hot_layers[index.0].batch_size
    }

    fn tensor_shape_value(&self, tensor: TensorPtr) -> TensorMemoryValue
    {
        let TensorShape{rows, columns, batch_size} = self.tensor_shape(tensor);

        TensorMemoryValue::Size{rows, columns, batch_size}
    }

    fn get_live_range(&self, value: DiffValue) -> Option<&LiveRange>
    {
        self.live_ranges.get_live_range(value)
    }

    fn loop_of_selector(&self, selector_index: PhiOtherSelectorIndex) -> LoopIndex
    {
        self.phi_other_selectors_values[selector_index.0].loop_index
    }

    fn create_scratch_buffers(
        &self,
        raw_array_memory: &mut RawArrayMemory,
        gradient_op: &StandardGradientOp,
        raw_operation_index: usize
    )
    {
        struct ScratchInfo
        {
            is_copy_src: bool,
            size: usize
        }

        impl From<usize> for ScratchInfo
        {
            fn from(size: usize) -> Self
            {
                ScratchInfo{is_copy_src: false, size}
            }
        }

        let maybe_scratch = match *gradient_op
        {
            GradientOp::Dot{lhs: value, ..} => Some(vec![self.tensor_shape(value).size().into()]),
            GradientOp::Dropout{value, ..} =>
            {
                let shape = self.tensor_shape(value);
                let states = shape.size();

                // u32 stores 32 packed bools
                Some(vec![(states.div_ceil(32)).into()])
            },
            GradientOp::CapMagnitude{value, ..} => Some(vec![self.tensor_shape(value).batch_size.into()]),
            GradientOp::Softmax{values: value, ..} =>
            {
                let shape = self.tensor_shape(value);

                Some(vec![shape.batch_size.into()])
            },
            GradientOp::SoftmaxCrossEntropy{values: value, ..} =>
            {
                let shape = self.tensor_shape(value);

                Some(vec![shape.batch_size.into(), shape.batch_size.into()])
            },
            GradientOp::SoftmaxCrossEntropyNoSoftmaxed{values: value, ..} =>
            {
                let shape = self.tensor_shape(value);

                let softmaxed_values = ScratchInfo{is_copy_src: true, size: shape.size()};
                Some(vec![shape.batch_size.into(), shape.batch_size.into(), softmaxed_values])
            },
            _ => None
        };

        let Some(sizes) = maybe_scratch else {
            return;
        };

        let mut taken_indices = Vec::new();
        sizes.iter().enumerate().for_each(|(count_index, ScratchInfo{is_copy_src, size})|
        {
            let size = (size * FLOAT_BYTES) as u64;

            let scratch_buffer_index = if let Some(x) = raw_array_memory.scratch_buffers.iter().enumerate().position(|(index, buffer)|
            {
                buffer.size() == size && !taken_indices.contains(&ScratchBufferIndex(index))
            })
            {
                ScratchBufferIndex(x)
            } else
            {
                let usage = wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | if *is_copy_src { wgpu::BufferUsages::COPY_SRC } else { wgpu::BufferUsages::empty() };

                let buffer = raw_array_memory.device.create_buffer(&wgpu::BufferDescriptor{
                    label: None,
                    size,
                    usage,
                    mapped_at_creation: false
                });

                let index = ScratchBufferIndex(raw_array_memory.scratch_buffers.len());
                raw_array_memory.scratch_buffers.push(buffer);

                index
            };

            taken_indices.push(scratch_buffer_index);

            if count_index > 0
            {
                raw_array_memory.scratch_buffers_locations[raw_operation_index].push(scratch_buffer_index);
            } else
            {
                while raw_array_memory.scratch_buffers_locations.len() < raw_operation_index
                {
                    raw_array_memory.scratch_buffers_locations.push(Vec::new());
                }

                raw_array_memory.scratch_buffers_locations.push(vec![scratch_buffer_index]);
            }
        });
    }

    fn setup_uniform_buffers(
        &self,
        raw_array_memory: &mut RawArrayMemory,
        gradient_op: &StandardGradientOp,
        raw_operation_index: usize
    )
    {
        let maybe_uniform: Option<Vec<u8>> = match *gradient_op
        {
            GradientOp::MulScalar{rhs, ..} => Some(rhs.to_ne_bytes().into()),
            GradientOp::AddScalar{rhs, ..} => Some(rhs.to_ne_bytes().into()),
            GradientOp::SubFromScalar{lhs, ..} => Some(lhs.to_ne_bytes().into()),
            GradientOp::SumBatch{scalar, ..} => Some(scalar.to_ne_bytes().into()),
            GradientOp::CapMagnitude{magnitude, ..} => Some(magnitude.to_ne_bytes().into()),
            GradientOp::Pow{power, ..} => Some((power as u32).to_ne_bytes().into()),
            GradientOp::Matmulv{output, ..}
            | GradientOp::MatmulvAdd{output, ..}
            | GradientOp::MatmulvAddInplace{output, ..}
            | GradientOp::MatmulOneHotv{output, ..}
            | GradientOp::MatmulOneHotvAdd{output, ..}
            | GradientOp::MatmulOneHotvAddInplace{output, ..}
            | GradientOp::MatmulvTransposedAdd{output, ..}
            | GradientOp::MatmulvTransposed{output, ..}
            | GradientOp::MatmulvTransposedAddInplace{output, ..}
            | GradientOp::OuterProductOneHotAdd{output, ..}
            | GradientOp::OuterProductOneHot{output, ..}
            | GradientOp::OuterProductOneHotAddInplace{output, ..}
            | GradientOp::OuterProductAdd{output, ..}
            | GradientOp::OuterProduct{output, ..}
            | GradientOp::OuterProductAddInplace{output, ..} =>
            {
                Some((self.tensor_shape(output).batch_size as u32).to_ne_bytes().into())
            },
            _ => None
        };

        let Some(uniform_bytes) = maybe_uniform else {
            return;
        };

        let uniform_buffer_id = UniformBufferIndex(raw_array_memory.uniform_buffers.len());
        raw_array_memory.uniform_buffers.push(raw_array_memory.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{
            label: None,
            contents: &uniform_bytes,
            usage: wgpu::BufferUsages::UNIFORM
        }));

        while raw_array_memory.uniform_buffers_locations.len() < raw_operation_index
        {
            raw_array_memory.uniform_buffers_locations.push(None);
        }

        raw_array_memory.uniform_buffers_locations.push(Some(uniform_buffer_id));
    }

    fn setup_for_operation(
        &self,
        raw_array_memory: &mut RawArrayMemory,
        gradient_op: &StandardGradientOp,
        raw_operation_index: usize
    )
    {
        self.create_scratch_buffers(raw_array_memory, gradient_op, raw_operation_index);
        self.setup_uniform_buffers(raw_array_memory, gradient_op, raw_operation_index);
    }

    fn raw_ptr_to_diff_value_raw(&self, raw_ptr: LinearRawDataPointer) -> DiffValueRaw
    {
        if let Some(x) = self.try_raw_ptr_to_memory(raw_ptr)
        {
            DiffValueRaw::Tensor(x)
        } else
        {
            self.one_hot_buffers.iter().position(|ptr| ptr.map(|ptr| ptr.to_linear_pointer() == raw_ptr).unwrap_or(false))
                .map(OneHotIndex)
                .map(DiffValueRaw::OneHot)
                .unwrap_or_else(|| unimplemented!())
        }
    }

    fn try_raw_ptr_to_memory(&self, raw_ptr: LinearRawDataPointer) -> Option<TensorIndex>
    {
        self.tensors.iter().position(|x| *x == raw_ptr).map(TensorIndex)
    }

    fn raw_ptr_to_memory(&self, raw_ptr: LinearRawDataPointer) -> TensorIndex
    {
        self.try_raw_ptr_to_memory(raw_ptr).expect("must be a real ptr")
    }

    fn raw_ptr_to_ptr(&self, raw_ptr: LinearRawDataPointer) -> Option<TensorPtr>
    {
        let tensor_index = self.raw_ptr_to_memory(raw_ptr);

        self.memory_to_ptr(tensor_index)
    }

    fn memory_to_ptr(&self, tensor_index: TensorIndex) -> Option<TensorPtr>
    {
        let possible_tensor_ptrs: Vec<_> = self.tensors_memory.iter().enumerate().filter(|(_, x)|
        {
            x.memory == Some(tensor_index)
        }).collect();

        (possible_tensor_ptrs.len() == 1).then(||
        {
            let (tensor_ptr, _spot) = possible_tensor_ptrs.into_iter().next().unwrap();

            TensorPtr(tensor_ptr)
        })
    }

    fn format_variable<V: Into<DiffValue> + Clone + Debug>(&self, variable: V) -> String
    {
        self.variable_names.format_variable(variable)
    }

    fn format_tensor_index(&self, tensor_index: TensorIndex) -> String
    {
        if let Some(tensor_ptr) = self.memory_to_ptr(tensor_index)
        {
            self.format_variable(tensor_ptr)
        } else
        {
            format!("{tensor_index:?}")
        }
    }

    fn format_tensor_raw_ptr(&self, raw_ptr: TensorRawDataPointer) -> String
    {
        if let Some(tensor_ptr) = self.raw_ptr_to_ptr(raw_ptr.to_linear_pointer())
        {
            self.format_variable(tensor_ptr)
        } else
        {
            format!("{raw_ptr:?}")
        }
    }

    fn format_diff_value_raw(&self, tensor_index: DiffValueRaw) -> String
    {
        match tensor_index
        {
            DiffValueRaw::Tensor(index) => self.format_tensor_index(index),
            DiffValueRaw::Value(index) => self.format_variable(index),
            DiffValueRaw::OneHot(index) => self.format_variable(index)
        }
    }

    #[cfg(debug_assertions)]
    fn verify_raw_ptr_use(&self, raw_ptr: TensorRawDataPointer)
    {
        let memory_index = self.raw_ptr_to_diff_value_raw(raw_ptr.to_linear_pointer());

        self.verify_raw_ptr_use_index(memory_index)
    }

    #[cfg(debug_assertions)]
    fn verify_raw_ptr_use_index(&self, memory_index: impl Into<DiffValueRaw>)
    {
        let memory_index = memory_index.into();

        let mut set_tensor_memory = self.set_tensor_memory.borrow_mut();

        debug_assert!(
            set_tensor_memory.set_memory.contains(&memory_index),
            "{} was used without being set",
            self.format_diff_value_raw(memory_index)
        );

        if !set_tensor_memory.read_memory.contains(&memory_index)
        {
            set_tensor_memory.read_memory.push(memory_index);
        }

        if let Some(read_index) = set_tensor_memory.unread_memory.iter().position(|x| *x == memory_index)
        {
            set_tensor_memory.unread_memory.remove(read_index);
        }
    }

    #[cfg(debug_assertions)]
    fn verify_raw_ptr_assign(&mut self, raw_ptr: TensorRawDataPointer)
    {
        let memory_index = self.raw_ptr_to_diff_value_raw(raw_ptr.to_linear_pointer());

        self.verify_raw_ptr_assign_index(memory_index)
    }

    #[cfg(debug_assertions)]
    fn verify_raw_ptr_assign_index(&mut self, memory_index: impl Into<DiffValueRaw>)
    {
        let memory_index = memory_index.into();

        let mut set_tensor_memory = self.set_tensor_memory.borrow_mut();

        if let Some(read_index) = set_tensor_memory.read_memory.iter().position(|x| *x == memory_index)
        {
            set_tensor_memory.read_memory.remove(read_index);
        } else
        {
            let is_no_read_reassigned = set_tensor_memory.set_memory.contains(&memory_index);

            if is_no_read_reassigned && !set_tensor_memory.allow_reassign.contains(&StoreCheckKey::Resolved(memory_index))
            {
                panic!("{} was reassigned without being read", self.format_diff_value_raw(memory_index));
            }
        }

        set_tensor_memory.set_memory.push(memory_index);

        if !set_tensor_memory.unread_memory.contains(&memory_index)
        {
            set_tensor_memory.unread_memory.push(memory_index);
        }
    }
}

#[derive(Debug, Clone)]
struct LoopsMemory
{
    loops_values: Vec<LoopValues>,
    loops_stack: Vec<LoopStack>
}

impl LoopsMemory
{
    fn new() -> Self
    {
        Self{
            loops_values: Vec::new(),
            loops_stack: Vec::new()
        }
    }
}

pub struct InputsSpecifier<'a, 'b>
{
    raw_array_memory: &'b mut RawArrayMemory,
    memory: &'a OperationsRecorderMemory
}

impl<'a, 'b> InputsSpecifier<'a, 'b>
{
    fn new(
        raw_array_memory: &'b mut RawArrayMemory,
        memory: &'a OperationsRecorderMemory
    ) -> Self
    {
        Self{raw_array_memory, memory}
    }

    pub fn specify_get_input(self, tensor_index: ShapedTensorIndex) -> LayerType
    {
        let raw_array = get_raw_array(&self.memory.tensors_raw_data, self.memory.resolve_shaped_tensor_index(tensor_index));

        self.raw_array_memory.encoder.as_mut().unwrap().copy_buffer_to_buffer(
            &raw_array.buffer,
            0,
            raw_array.output_buffer.as_ref().expect("must exist"),
            0,
            raw_array.buffer.size()
        );

        self.raw_array_memory.staging_belt.finish_and_recall_on_submit(self.raw_array_memory.encoder.as_mut().unwrap());

        self.raw_array_memory.queue.submit([self.raw_array_memory.encoder.take().unwrap().finish()]);

        self.memory.get_tensor_blocking(self.raw_array_memory, tensor_index)
    }
}

const KERNELS_COUNT: usize = OpKernel::COUNT;

#[derive(Clone)]
struct KernelLayout
{
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout
}

#[derive(Clone)]
struct KernelLayouts
{
    u_r1_w1: KernelLayout,
    u_r2_w1: KernelLayout,
    u_r3_w1: KernelLayout,
    r1_w1: KernelLayout,
    r2_w1: KernelLayout,
    r2_w2: KernelLayout,
    powersign: KernelLayout,
    adam: KernelLayout,
    adamw: KernelLayout
}

const OPTIMIZER_UNIFORM_BUFFER_INDEX: usize = 0;

#[cfg(test)]
static WGPU_INIT_INFO: std::sync::LazyLock<WgpuInitInfo> = std::sync::LazyLock::new(|| { WgpuInitInfo::init() });

#[derive(Clone)]
pub struct WgpuInitInfo
{
    device: wgpu::Device,
    queue: wgpu::Queue,
    kernel_layouts: KernelLayouts,
    kernels: [wgpu::ComputePipeline; KERNELS_COUNT]
}

unsafe impl Send for WgpuInitInfo {}
unsafe impl Sync for WgpuInitInfo {}

impl WgpuInitInfo
{
    pub fn new() -> Self
    {
        #[cfg(test)]
        { WGPU_INIT_INFO.clone() }

        #[cfg(not(test))]
        { Self::init() }
    }

    fn init() -> Self
    {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .unwrap_or_else(|err| panic!("no compatible adapter found: {err}"));

        eprintln!("using adapter: {}", adapter.get_info().name);

        if !adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        {
            panic!("adapter doesnt support compute shaders");
        }

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor{
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off
        })).unwrap_or_else(|err| panic!("error creating device: {err}"));

        let float_element_size = FLOAT_BYTES as u64;

        enum EntryKind
        {
            Uniform,
            BufferRead,
            BufferReadWrite
        }

        let common_layout_entry = |binding, entry_kind: EntryKind, min_binding_size: u64|
        {
            let ty = match entry_kind
            {
                EntryKind::Uniform => wgpu::BufferBindingType::Uniform,
                EntryKind::BufferRead => wgpu::BufferBindingType::Storage{read_only: true},
                EntryKind::BufferReadWrite => wgpu::BufferBindingType::Storage{read_only: false}
            };

            wgpu::BindGroupLayoutEntry{
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer{
                    ty,
                    min_binding_size: Some(NonZeroU64::new(min_binding_size).unwrap()),
                    has_dynamic_offset: false
                },
                count: None
            }
        };

        let kernel_layouts = {
            let from_bind_group_layout = |bind_group_layout, name: &'static str|
            {
                let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor{
                    label: Some(name),
                    bind_group_layouts: &[Some(&bind_group_layout)],
                    immediate_size: 0
                });

                KernelLayout{
                    bind_group_layout,
                    pipeline_layout
                }
            };

            let uniform_sized = |binding, size| common_layout_entry(binding, EntryKind::Uniform, size);

            let u = |binding| uniform_sized(binding, float_element_size);
            let r = |binding| common_layout_entry(binding, EntryKind::BufferRead, float_element_size);
            let w = |binding| common_layout_entry(binding, EntryKind::BufferReadWrite, float_element_size);

            macro_rules! bind_group_layouts
            {
                ($($name:ident=$($entry:ident),+);+;;$($rest:tt)+) =>
                {
                    KernelLayouts{
                        $(
                            $name: {
                                let mut bind_index: i32 = -1;

                                from_bind_group_layout(device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor{
                                    label: Some(stringify!($name)),
                                    entries: &[$(
                                        $entry({bind_index += 1; bind_index as u32}),
                                    )+]
                                }), stringify!($name))
                            },
                        )+
                        $($rest)+
                    }
                }
            }

            bind_group_layouts!{
                u_r1_w1=u,r,w;
                u_r2_w1=u,r,r,w;
                u_r3_w1=u,r,r,r,w;
                r1_w1=r,w;
                r2_w1=r,r,w;
                r2_w2=r,r,w,w;
                ;
                powersign: from_bind_group_layout(device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor{
                    label: Some("powersign"),
                    entries: &[
                        uniform_sized(0, float_element_size * 2),
                        r(1),
                        w(2),
                        w(3)
                    ]
                }), "powersign"),
                adam: from_bind_group_layout(device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor{
                    label: Some("adam"),
                    entries: &[
                        uniform_sized(0, float_element_size * 5),
                        r(1),
                        w(2),
                        w(3),
                        w(4)
                    ]
                }), "adam"),
                adamw: from_bind_group_layout(device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor{
                    label: Some("adamw"),
                    entries: &[
                        uniform_sized(0, float_element_size * 6),
                        r(1),
                        w(2),
                        w(3),
                        w(4)
                    ]
                }), "adamw")
            }
        };

        let kernels = OpKernel::create_kernels(|kernel|
        {
            let (shader_path, kernel_layout) = match kernel
            {
                OpKernel::Add => ("kernels/add.wgsl", &kernel_layouts.r2_w1),
                OpKernel::AddScalar => ("kernels/add_scalar.wgsl", &kernel_layouts.u_r1_w1),
                OpKernel::Sub => ("kernels/sub.wgsl", &kernel_layouts.r2_w1),
                OpKernel::SubFromScalar => ("kernels/sub_from_scalar.wgsl", &kernel_layouts.u_r1_w1),
                OpKernel::MulComponentwise => ("kernels/mul_componentwise.wgsl", &kernel_layouts.r2_w1),
                OpKernel::MulComponentwiseAddInplace => ("kernels/mul_componentwise_add_inplace.wgsl", &kernel_layouts.r2_w1),
                OpKernel::MulScalar => ("kernels/mul_scalar.wgsl", &kernel_layouts.u_r1_w1),
                OpKernel::SumTensor => ("kernels/sum_tensor.wgsl", &kernel_layouts.r1_w1),
                OpKernel::SumBatch => ("kernels/sum_batch.wgsl", &kernel_layouts.u_r1_w1),
                OpKernel::Fill => ("kernels/fill.wgsl", &kernel_layouts.r1_w1),
                OpKernel::BatchReplicate => ("kernels/batch_replicate.wgsl", &kernel_layouts.r1_w1),
                OpKernel::Dropout => ("kernels/dropout.wgsl", &kernel_layouts.r2_w1),
                OpKernel::Magnitude => ("kernels/magnitude.wgsl", &kernel_layouts.r1_w1),
                OpKernel::CapMagnitude => ("kernels/cap_magnitude.wgsl", &kernel_layouts.u_r1_w1),
                OpKernel::Pow => ("kernels/pow.wgsl", &kernel_layouts.u_r1_w1),
                OpKernel::Tanh => ("kernels/tanh.wgsl", &kernel_layouts.r1_w1),
                OpKernel::TanhDiff => ("kernels/tanh_diff.wgsl", &kernel_layouts.r2_w1),
                OpKernel::Sigmoid => ("kernels/sigmoid.wgsl", &kernel_layouts.r1_w1),
                OpKernel::SigmoidDiff => ("kernels/sigmoid_diff.wgsl", &kernel_layouts.r2_w1),
                OpKernel::Relu => ("kernels/relu.wgsl", &kernel_layouts.r1_w1),
                OpKernel::ReluDiff => ("kernels/relu_diff.wgsl", &kernel_layouts.r2_w1),
                OpKernel::LeakyRelu => ("kernels/leaky_relu.wgsl", &kernel_layouts.r1_w1),
                OpKernel::LeakyReluDiff => ("kernels/leaky_relu_diff.wgsl", &kernel_layouts.r2_w1),
                OpKernel::GaussianRelu => ("kernels/gaussian_relu.wgsl", &kernel_layouts.r1_w1),
                OpKernel::GaussianReluDiff => ("kernels/gaussian_relu_diff.wgsl", &kernel_layouts.r2_w1),
                OpKernel::Matmulv => ("kernels/matmulv.wgsl", &kernel_layouts.u_r2_w1),
                OpKernel::MatmulvBatched => ("kernels/matmulv_batched.wgsl", &kernel_layouts.u_r2_w1),
                OpKernel::MatmulvAddInplace => ("kernels/matmulv_add_inplace.wgsl", &kernel_layouts.u_r2_w1),
                OpKernel::MatmulvBatchedAdd => ("kernels/matmulv_batched_add.wgsl", &kernel_layouts.u_r3_w1),
                OpKernel::MatmulvAddBatched => ("kernels/matmulv_add_batched.wgsl", &kernel_layouts.u_r3_w1),
                OpKernel::MatmulOneHotv => ("kernels/matmul_onehotv.wgsl", &kernel_layouts.u_r2_w1),
                OpKernel::MatmulOneHotvBatched => ("kernels/matmul_onehotv_batched.wgsl", &kernel_layouts.u_r2_w1),
                OpKernel::MatmulOneHotvAddInplace => ("kernels/matmul_onehotv_add_inplace.wgsl", &kernel_layouts.u_r2_w1),
                OpKernel::MatmulOneHotvAddBatched => ("kernels/matmul_onehotv_add_batched.wgsl", &kernel_layouts.u_r3_w1),
                OpKernel::MatmulvTransposed => ("kernels/matmulv_transposed.wgsl", &kernel_layouts.u_r2_w1),
                OpKernel::MatmulvTransposedBatched => ("kernels/matmulv_transposed_batched.wgsl", &kernel_layouts.u_r2_w1),
                OpKernel::MatmulvTransposedAddInplace => ("kernels/matmulv_transposed_add_inplace.wgsl", &kernel_layouts.u_r2_w1),
                OpKernel::MatmulvTransposedBatchedAdd => ("kernels/matmulv_transposed_batched_add.wgsl", &kernel_layouts.u_r3_w1),
                OpKernel::MatmulvTransposedAddBatched => ("kernels/matmulv_transposed_add_batched.wgsl", &kernel_layouts.u_r3_w1),
                OpKernel::OuterProduct => ("kernels/outer_product.wgsl", &kernel_layouts.u_r2_w1),
                OpKernel::OuterProductAdd => ("kernels/outer_product_add.wgsl", &kernel_layouts.u_r3_w1),
                OpKernel::OuterProductAddInplace => ("kernels/outer_product_add_inplace.wgsl", &kernel_layouts.u_r2_w1),
                OpKernel::OuterProductOneHot => ("kernels/outer_product_one_hot.wgsl", &kernel_layouts.u_r2_w1),
                OpKernel::OuterProductOneHotAddInplace => ("kernels/outer_product_one_hot_add_inplace.wgsl", &kernel_layouts.u_r2_w1),
                OpKernel::MaxTensor => ("kernels/max_tensor.wgsl", &kernel_layouts.r1_w1),
                OpKernel::SoftmaxPartA => ("kernels/softmax_part_a.wgsl", &kernel_layouts.r1_w1),
                OpKernel::SoftmaxPartB => ("kernels/softmax_part_b.wgsl", &kernel_layouts.r1_w1),
                OpKernel::SoftmaxCrossEntropyPartA => ("kernels/softmax_cross_entropy_part_a.wgsl", &kernel_layouts.r2_w2),
                OpKernel::SoftmaxCrossEntropyPartB => ("kernels/softmax_cross_entropy_part_b.wgsl", &kernel_layouts.r2_w2),
                OpKernel::SoftmaxCrossEntropyDiff => ("kernels/softmax_cross_entropy_diff.wgsl", &kernel_layouts.r2_w1),
                OpKernel::Sgd => ("kernels/sgd.wgsl", &kernel_layouts.u_r1_w1),
                OpKernel::PowerSign => ("kernels/powersign.wgsl", &kernel_layouts.powersign),
                OpKernel::Adam => ("kernels/adam.wgsl", &kernel_layouts.adam),
                OpKernel::AdamW => ("kernels/adamw.wgsl", &kernel_layouts.adamw)
            };

            let parent_dir = Path::new(shader_path).parent().unwrap();
            let shader_code_text = fs::read_to_string(shader_path).unwrap_or_else(|err|
            {
                panic!("error reading compute kernel {shader_path}: {err}");
            });

            let shader_source = wgpu::ShaderSource::Wgsl(shader_preprocessor::process_includes(parent_dir, shader_code_text).into());

            let shader = unsafe{
                device.create_shader_module_trusted(wgpu::ShaderModuleDescriptor{
                    label: wgpu::Label::Some(shader_path),
                    source: shader_source
                }, if cfg!(debug_assertions) { wgpu::ShaderRuntimeChecks::checked() } else { wgpu::ShaderRuntimeChecks::unchecked() })
            };

            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{
                label: Some(kernel.name()),
                layout: Some(&kernel_layout.pipeline_layout),
                module: &shader,
                entry_point: Some("run"),
                compilation_options: wgpu::PipelineCompilationOptions{
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None
            })
        });

        Self{
            device,
            queue,
            kernel_layouts,
            kernels
        }
    }
}

struct AsyncBufferReader
{
    buffer: wgpu::Buffer,
    index: TensorIndex,
    callback: Option<Box<dyn FnOnce(Box<[f32]>) + Send + 'static>>
}

struct RawArrayMemory
{
    device: wgpu::Device,
    queue: wgpu::Queue,
    kernel_layouts: KernelLayouts,
    kernels: [wgpu::ComputePipeline; KERNELS_COUNT],
    tensor_usages: Vec<wgpu::BufferUsages>,
    one_hot_usages: Vec<wgpu::BufferUsages>,
    encoder: Option<wgpu::CommandEncoder>,
    staging_belt: wgpu::util::StagingBelt,
    stack_buffers: HashMap<u64, Vec<wgpu::Buffer>>,
    map_on_submit_buffers: Vec<AsyncBufferReader>,
    current_in_flight_queue: Option<wgpu::SubmissionIndex>,
    uniform_buffers: Vec<wgpu::Buffer>,
    uniform_buffers_locations: Vec<Option<UniformBufferIndex>>,
    scratch_buffers: Vec<wgpu::Buffer>,
    scratch_buffers_locations: Vec<Vec<ScratchBufferIndex>>,
    bind_groups: Vec<Vec<wgpu::BindGroup>>
}

impl RawArrayMemory
{
    fn from_init_info(init_info: WgpuInitInfo) -> Self
    {
        let encoder = init_info.device.create_command_encoder(&wgpu::CommandEncoderDescriptor{label: None});

        let staging_belt = wgpu::util::StagingBelt::new(init_info.device.clone(), 512 * FLOAT_BYTES as wgpu::BufferAddress);

        let uniform_buffers = vec![init_info.device.create_buffer(&wgpu::BufferDescriptor{
            label: Some("optimizer_uniform_uninit"),
            size: 0,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false
        })];

        Self{
            device: init_info.device,
            queue: init_info.queue,
            kernel_layouts: init_info.kernel_layouts,
            kernels: init_info.kernels,
            tensor_usages: Vec::new(),
            one_hot_usages: Vec::new(),
            encoder: Some(encoder),
            staging_belt,
            stack_buffers: HashMap::new(),
            map_on_submit_buffers: Vec::new(),
            current_in_flight_queue: None,
            uniform_buffers,
            uniform_buffers_locations: Vec::new(),
            scratch_buffers: Vec::new(),
            scratch_buffers_locations: Vec::new(),
            bind_groups: Vec::new(),
        }
    }

    fn ensure_encoder_exists(&mut self)
    {
        if self.encoder.is_none()
        {
            self.encoder = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor{label: None}));
        }
    }
}

pub struct OperationsRecorder
{
    raw_array_memory: RawArrayMemory,
    memory: OperationsRecorderMemory,
    optimizer: Option<Rc<RefCell<dyn OptimizerInterface>>>,
    state: RecorderState,
    operations_target: OperationsTarget,
    loops: Vec<LoopInfo>,
    loops_memory: LoopsMemory,
    phi_other_selectors_recording: Vec<PhiOtherSelectorRecording>,
    recording_operations: Vec<Op>,
    gradient_operations: Vec<StandardGradientOp>,
    raw_operations: Vec<RawGradientOp>,
    feedforward_operations_count: usize
}

impl Debug for OperationsRecorder
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result
    {
        let gradient_operations;

        #[cfg(debug_assertions)]
        {
            gradient_operations = self.gradient_operations.iter().map(|op|
            {
                NotationGradientOp::from_nameable(&self.memory, op.clone())
            }).collect::<Vec<_>>();
        }

        #[cfg(not(debug_assertions))]
        {
            gradient_operations = self.gradient_operations.iter().map(ForceNoPretty).collect::<Vec<_>>();
        }

        let raw_operations;
        let loops;

        #[cfg(debug_assertions)]
        {
            raw_operations = self.raw_operations.iter().map(|op|
            {
                NotationGradientOp(op.clone().map(|t|
                {
                    DebugStringRaw(self.memory.format_tensor_raw_ptr(t))
                }, |v|
                {
                    DebugStringRaw(self.memory.format_variable(v))
                }, convert::identity, convert::identity, convert::identity))
            }).collect::<Vec<_>>();

            loops = self.loops.iter().map(|info| LoopInfoDebug{memory: &self.memory, info}).collect::<Vec<_>>();
        }

        #[cfg(not(debug_assertions))]
        {
            raw_operations = self.raw_operations.iter().map(ForceNoPretty).collect::<Vec<_>>();
            loops = self.loops.clone();
        }

        f.debug_struct("OperationsRecorder")
            .field("memory", &self.memory)
            .field("state", &self.state)
            .field("operations_target", &self.operations_target)
            .field("loops", &loops)
            .field("loops_memory", &self.loops_memory)
            .field("phi_other_selectors_recording", &self.phi_other_selectors_recording)
            .field("recording_operations", &self.recording_operations.iter().map(ForceNoPretty).collect::<Vec<_>>())
            .field("gradient_operations", &gradient_operations)
            .field("raw_operations", &raw_operations)
            .field("feedforward_operations_count", &self.feedforward_operations_count)
            .finish()
    }
}

macro_rules! impl_pair_tensor_op
{
    ($this:expr, $a:expr, $b:expr, $name:ident) =>
    {
        {
            let a_shape = $this.tensor_shape($a.as_value());
            let b_shape = $this.tensor_shape($b.as_value());

            debug_assert_eq!(a_shape, b_shape);

            let output = $this.new_tensor_op(a_shape);

            $this.add_recording_operation(Op::$name{lhs: $a, rhs: $b, output});

            output
        }
    }
}

macro_rules! impl_map_tensor_op
{
    ($this:expr, $a:expr, $name:ident) =>
    {
        {
            let shape = $this.tensor_shape($a.as_value());

            let output = $this.new_tensor_op(shape);

            $this.add_recording_operation(Op::$name{value: $a, output});

            output
        }
    }
}

#[allow(dead_code)]
impl OperationsRecorder
{
    pub fn new() -> Self
    {
        Self::from_init_info(WgpuInitInfo::new())
    }

    pub fn from_init_info(init_info: WgpuInitInfo) -> Self
    {
        Self{
            raw_array_memory: RawArrayMemory::from_init_info(init_info),
            memory: OperationsRecorderMemory::new(),
            optimizer: None,
            state: RecorderState::Recording,
            operations_target: OperationsTarget::Normal,
            loops: Vec::new(),
            loops_memory: LoopsMemory::new(),
            phi_other_selectors_recording: Vec::new(),
            recording_operations: Vec::new(),
            gradient_operations: Vec::new(),
            raw_operations: Vec::new(),
            feedforward_operations_count: 0
        }
    }

    pub fn new_tensor(&mut self, rows: usize, columns: usize) -> DiffTensorPtr
    {
        let shape = TensorShape{rows, columns, batch_size: 1};

        self.new_tensor_full_shape(shape.clone(), shape)
    }

    pub fn new_tensor_full_shape(&mut self, shape: TensorShape, gradient_shape: TensorShape) -> DiffTensorPtr
    {
        let input = self.memory.new_tensor_full_shape(true, shape.into(), gradient_shape.into());
        self.memory.live_ranges.inputs.push(input.as_value().into());

        input
    }

    pub fn new_tensor_no_gradient(&mut self, TensorShape{rows, columns, batch_size}: TensorShape) -> DiffTensorPtr
    {
        let input = self.memory.new_tensor(false, TensorMemoryValue::Size{rows, columns, batch_size});
        self.memory.live_ranges.inputs.push(input.as_value().into());

        input
    }

    pub fn new_value(&mut self) -> DiffScalar
    {
        let input = self.memory.new_value(true);
        self.memory.live_ranges.inputs.push(input.as_value().into());

        input
    }

    pub fn new_one_hot(&mut self, count: usize, layer_size: usize, batch_size: usize) -> OneHotIndex
    {
        let id = self.memory.one_hot_layers.len();

        self.memory.one_hot_layers.push(OneHotLayer::new_empty(count, layer_size, batch_size));

        OneHotIndex(id)
    }

    fn new_tensor_op(
        &mut self,
        shape: TensorShape
    ) -> DiffTensorPtr
    {
        self.memory.new_tensor(true, shape.into())
    }

    fn new_value_op(&mut self) -> DiffScalar
    {
        self.memory.new_value(true)
    }

    pub fn set_tensor(&mut self, index: impl Into<TensorIndex>, value: LayerTypeRef)
    {
        let info = self.set_tensor_setup(index.into());

        self.memory.set_tensor_inner(&mut self.raw_array_memory, info, value.bytes_slice());
    }

    pub fn zero_tensor(&mut self, index: impl Into<TensorIndex>)
    {
        let info = self.set_tensor_setup(index.into());

        self.memory.zero_tensor_inner(&mut self.raw_array_memory, info, 0, None);
    }

    pub fn zero_tensor_batch(&mut self, index: ShapedTensorIndex, batch_index: usize)
    {
        debug_assert_eq!(self.state, RecorderState::Ready);

        let info = self.memory.tensors[index.index.0];
        debug_assert_ne!(info, LinearRawDataPointer::undefined(), "{index:?} location is undefined");

        self.raw_array_memory.ensure_encoder_exists();

        let single_size = index.shape.single_size();

        debug_assert!(batch_index < index.shape.batch_size);

        let offset = (single_size * batch_index * FLOAT_BYTES) as wgpu::BufferAddress;

        self.memory.zero_tensor_inner(&mut self.raw_array_memory, info, offset, Some((single_size * FLOAT_BYTES) as wgpu::BufferAddress));
    }

    fn set_tensor_setup(&mut self, index: TensorIndex) -> LinearRawDataPointer
    {
        debug_assert_eq!(self.state, RecorderState::Ready);

        #[cfg(debug_assertions)]
        {
            self.memory.set_tensors_check.push(index.into());

            self.memory.verify_raw_ptr_assign_index(index);
        }

        let info = self.memory.tensors[index.0];
        debug_assert_ne!(info, LinearRawDataPointer::undefined(), "{index:?} location is undefined");

        self.raw_array_memory.ensure_encoder_exists();

        info
    }

    pub fn set_tensor_ptr_zeroed(&mut self, _index: TensorPtr)
    {
        #[cfg(debug_assertions)]
        {
            self.memory.set_tensors_check.push(_index.into());

            self.memory.set_tensor_memory.borrow_mut().set_ptrs.push(_index);
        }
    }

    pub fn allow_discard(&mut self, _index: TensorPtr)
    {
        #[cfg(debug_assertions)]
        {
            self.memory.allow_discard.push(_index);
        }
    }

    pub fn allow_unread(&mut self, _index: TensorPtr)
    {
        #[cfg(debug_assertions)]
        {
            self.memory.set_tensor_memory.borrow_mut().allow_unread.push(StoreCheckKey::PreResolve(DiffValue::Tensor(_index)));
        }
    }

    pub fn allow_reassign(&mut self, _index: TensorPtr)
    {
        #[cfg(debug_assertions)]
        {
            self.memory.set_tensor_memory.borrow_mut().allow_reassign.push(StoreCheckKey::PreResolve(DiffValue::Tensor(_index)));
        }
    }

    pub fn set_value(&mut self, index: ValueIndex, value: f32)
    {
        self.memory.set_value(index, value);
    }

    pub fn get_one_hot_data(&mut self, index: OneHotIndex) -> &OneHotLayer
    {
        debug_assert_eq!(self.state, RecorderState::Recording);

        &self.memory.one_hot_layers[index.0]
    }

    pub fn set_one_hot_data(&mut self, index: OneHotIndex, value: OneHotLayer)
    {
        debug_assert_eq!(self.state, RecorderState::Recording);

        let this_layer = &mut self.memory.one_hot_layers[index.0];

        debug_assert_eq!(this_layer.batch_size, value.batch_size);
        debug_assert_eq!(this_layer.count, value.count);
        debug_assert_eq!(this_layer.layer_size, value.layer_size);

        *this_layer = value;
    }

    pub fn set_one_hot(&mut self, index: OneHotIndex, value: OneHotLayer)
    {
        debug_assert_eq!(self.state, RecorderState::Ready);

        self.raw_array_memory.ensure_encoder_exists();

        self.memory.set_one_hot(&mut self.raw_array_memory, index, value)
    }

    pub fn set_input(&mut self, input: InputType, value: OwnedInputType)
    {
        match input
        {
            InputType::Normal(input) => self.set_tensor(input, value.into_normal().as_ref()),
            InputType::OneHot(input) => self.set_one_hot(input, value.into_one_hot())
        }
    }

    pub fn set_new_tensor_gradientable(&mut self, value: LayerType) -> DiffTensorPtr
    {
        let input = self.memory.new_tensor(true, TensorMemoryValue::Value(value));

        self.set_new_tensor_common(&input);

        input
    }

    pub fn set_new_tensor_gradientable_full_shape(&mut self, value: LayerType, gradient_shape: TensorShape) -> DiffTensorPtr
    {
        let input = self.memory.new_tensor_full_shape(true, TensorMemoryValue::Value(value), gradient_shape.into());

        self.set_new_tensor_common(&input);

        input
    }

    pub fn set_new_tensor(&mut self, value: LayerType) -> DiffTensorPtr
    {
        let input = self.memory.new_tensor(false, TensorMemoryValue::Value(value));

        self.set_new_tensor_common(&input);

        input
    }

    fn set_new_tensor_common(&mut self, input: &DiffTensorPtr)
    {
        #[cfg(debug_assertions)]
        {
            self.memory.set_tensors_check.push(input.as_value().into());
        }

        self.memory.live_ranges.inputs.push(input.as_value().into());
    }

    pub fn set_new_value(&mut self, value: f32) -> DiffScalar
    {
        self.memory.set_new_value(value)
    }

    pub fn phi_other_selector(&mut self, first: impl Into<DiffWrapper>) -> PhiOtherSelectorRecordingIndex
    {
        debug_assert_eq!(self.state, RecorderState::Recording);

        let id = self.phi_other_selectors_recording.len();

        self.phi_other_selectors_recording.push(PhiOtherSelectorRecording{
            first: first.into(),
            other: None,
            value_index: None,
            gradient_index: None
        });

        PhiOtherSelectorRecordingIndex(id)
    }

    pub fn set_phi_other_selector(&mut self, index: PhiOtherSelectorRecordingIndex, value: impl Into<DiffWrapper>)
    {
        debug_assert_eq!(self.state, RecorderState::Recording);

        let selector = &mut self.phi_other_selectors_recording[index.0];

        let new_other = value.into();

        match (&selector.first, &new_other)
        {
            (DiffWrapper::Value(_), DiffWrapper::Value(_)) => (),
            (DiffWrapper::Tensor(first), DiffWrapper::Tensor(other)) =>
            {
                debug_assert_eq!(self.memory.tensor_shape(first.index), self.memory.tensor_shape(other.index));
            },
            x => panic!("phi selector type mismatch: {x:#?}")
        }

        debug_assert!(selector.other.is_none());

        selector.other = Some(new_other);

        self.add_recording_operation(Op::SetOtherSelector(index));
    }

    pub fn select_value(&mut self, index: PhiOtherSelectorRecordingIndex) -> DiffScalar
    {
        debug_assert_eq!(self.state, RecorderState::Recording);

        let this_selector = &self.phi_other_selectors_recording[index.0];

        let output = self.memory.new_value(true);

        if let DiffWrapper::Value(_) = this_selector.first
        {
            self.add_recording_operation(Op::GetOtherSelectorValue{index, output});

            output
        } else
        {
            panic!("called select_value on a tensor selector");
        }
    }

    pub fn select_tensor(&mut self, index: PhiOtherSelectorRecordingIndex) -> DiffTensorPtr
    {
        debug_assert_eq!(self.state, RecorderState::Recording);

        let this_selector = &self.phi_other_selectors_recording[index.0];

        if let DiffWrapper::Tensor(first_tensor) = this_selector.first
        {
            let TensorShape{rows, columns, batch_size} = self.tensor_shape(first_tensor.as_value());
            let output = self.memory.new_tensor(true, TensorMemoryValue::Size{rows, columns, batch_size});

            self.add_recording_operation(Op::GetOtherSelectorTensor{index, output});

            output
        } else
        {
            panic!("called select_tensor on a value selector");
        }
    }

    fn set_ones(&mut self, wrapper: DiffWrapper)
    {
        match wrapper
        {
            DiffWrapper::Tensor(DiffTensorPtr{index, gradient, ..}) =>
            {
                let shape = self.memory.tensor_shape(index);

                let new_value = TensorMemoryValue::Value(LayerType::repeat_full(shape, 1.0));

                let gradient_ptr: TensorPtr = gradient.expect("gradient must exist");

                #[cfg(debug_assertions)]
                {
                    self.memory.set_tensors_check.push(gradient_ptr.into());
                }

                self.store_tensor_until_end(gradient_ptr);

                self.memory.live_ranges.inputs.push(gradient_ptr.into());
                self.memory.tensors_memory[gradient_ptr.0].value = new_value;
            },
            DiffWrapper::Value(DiffScalar{gradient, ..}) =>
            {
                let gradient = gradient.expect("gradient must exist");

                self.memory.live_ranges.inputs.push(gradient.into());

                self.set_value(gradient, 1.0)
            }
        }
    }

    pub fn get_tensor_memory_value(&self, index: TensorPtr) -> LayerTypeRef<'_>
    {
        debug_assert_eq!(self.state, RecorderState::Ready);

        if let TensorMemoryValue::Value(x) = &self.memory.tensors_memory[index.0].value
        {
            LayerTypeRef::from(x)
        } else
        {
            panic!("{index:?} has no memory value");
        }
    }

    pub fn is_undefined_location(&self, index: impl Into<TensorIndex>) -> bool
    {
        self.memory.tensors[index.into().0] == LinearRawDataPointer::undefined()
    }

    pub fn block_until_finished(&self)
    {
        self.raw_array_memory.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    pub fn get_tensor_async(&mut self, index: ShapedTensorIndex, f: impl FnOnce(LayerType) + Send + 'static)
    {
        debug_assert_eq!(self.state, RecorderState::Ready);

        debug_assert_ne!(index, ShapedTensorIndex::undefined());

        self.memory.get_tensor_async(&mut self.raw_array_memory, index, f)
    }

    pub fn get_tensor_blocking(&self, index: ShapedTensorIndex) -> LayerType
    {
        debug_assert_eq!(self.state, RecorderState::Ready);

        debug_assert_ne!(index, ShapedTensorIndex::undefined());

        self.memory.get_tensor_blocking(&self.raw_array_memory, index)
    }

    pub fn host_settable(&mut self, value: impl Into<DiffValue>)
    {
        debug_assert!(self.state.before_or_at(RecorderState::AwaitingResolve));

        self.memory.input_raw_check.push(value.into());
    }

    pub fn get_value(&self, index: ValueIndex) -> f32
    {
        debug_assert_eq!(self.state, RecorderState::Ready);
        debug_assert_ne!(index, ValueIndex::undefined());

        #[cfg(debug_assertions)]
        {
            verify_store_check(&self.memory.store_values_check, index, "value");
        }

        self.memory.values[index.0]
    }

    fn name_diff_value(&mut self, _value: DiffValue, _name: String)
    {
        #[cfg(debug_assertions)]
        {
            if self.memory.variable_names.0.values().any(|x| *x == _name)
            {
                self.name_diff_value(_value, _name + "#");
            } else
            {
                self.memory.variable_names.0.insert(_value, _name);
            }
        }
    }

    pub fn name_tensor(&mut self, tensor: TensorPtr, name: impl Into<String>)
    {
        self.name_diff_value(DiffValue::Tensor(tensor), name.into().to_uppercase());
    }

    pub fn name_value(&mut self, value: ValueIndex, name: impl Into<String>)
    {
        self.name_diff_value(DiffValue::Value(value), name.into().to_lowercase());
    }

    pub fn name_one_hot(&mut self, value: OneHotIndex, name: impl Into<String>)
    {
        self.name_diff_value(value.into(), name.into().to_uppercase());
    }

    pub fn name_suffix_generic(&mut self, _value: DiffValue, _inherit: DiffValue, _suffix: &str)
    {
        #[cfg(debug_assertions)]
        {
            if let Some(inherit_name) = self.memory.variable_names.0.get(&_inherit)
            {
                let new_name = inherit_name.to_owned() + _suffix;

                match _value
                {
                    DiffValue::Value(value) => self.name_value(value, new_name),
                    DiffValue::Tensor(tensor) => self.name_tensor(tensor, new_name),
                    DiffValue::OneHot(one_hot) => self.name_one_hot(one_hot, new_name)
                }
            }
        }
    }

    pub fn name_value_suffix(&mut self, value: ValueIndex, inherit: ValueIndex, suffix: &str)
    {
        self.name_suffix_generic(value.into(), inherit.into(), suffix)
    }

    pub fn name_tensor_suffix(&mut self, tensor: TensorPtr, inherit: TensorPtr, suffix: &str)
    {
        self.name_suffix_generic(tensor.into(), inherit.into(), suffix)
    }

    pub fn name_diff_tensor_suffix(&mut self, tensor: DiffTensorPtr, inherit: DiffTensorPtr, suffix: &str)
    {
        self.name_tensor_suffix(tensor.as_value(), inherit.as_value(), suffix);

        if let (Some(tensor), Some(inherit)) = (tensor.as_gradient(), inherit.as_gradient())
        {
            self.name_tensor_suffix(tensor, inherit, suffix);
        }
    }

    pub fn name_input(&mut self, value: InputTypePtr, name: impl Into<String>)
    {
        self.name_diff_value(value.into(), name.into().to_uppercase());
    }

    pub fn name_diff_tensor(&mut self, tensor: DiffTensorPtr, name: impl Into<String>)
    {
        let name = name.into();

        self.name_tensor(tensor.as_value(), name.clone());

        if let Some(gradient) = tensor.as_gradient()
        {
            self.name_tensor(gradient, "∇".to_owned() + &name);
        }
    }

    pub fn name_diff_scalar(&mut self, scalar: DiffScalar, name: impl Into<String>)
    {
        let name = name.into();

        self.name_value(scalar.as_value(), name.clone());

        if let Some(gradient) = scalar.as_gradient()
        {
            self.name_value(gradient, "∇".to_owned() + &name);
        }
    }

    fn add_recording_operation(&mut self, op: Op)
    {
        debug_assert!(self.state.before_or_at(RecorderState::AwaitingGradient));

        let ops_target = match self.operations_target
        {
            OperationsTarget::Normal => &mut self.recording_operations,
            OperationsTarget::Loop(operation_index) =>
            {
                if let Op::Loop{ops, ..} = &mut self.recording_operations[operation_index.0]
                {
                    ops
                } else
                {
                    unreachable!()
                }
            }
        };

        ops_target.push(op);
    }

    pub fn copy_scalar(&mut self, src: DiffScalar) -> DiffScalar
    {
        let dst = self.new_value_op();

        self.add_recording_operation(Op::CopyScalar{src, dst});

        dst
    }

    pub fn copy(&mut self, src: DiffTensorPtr) -> DiffTensorPtr
    {
        let shape = self.tensor_shape(src.as_value());

        let dst = self.new_tensor_op(shape);

        self.add_recording_operation(Op::Copy{src, dst});

        dst
    }

    pub fn copy_no_diff(&mut self, src: TensorPtr) -> TensorPtr
    {
        let shape = self.tensor_shape(src);

        let dst = self.memory.new_tensor_index(shape.into());

        self.gradient_operations.push(GradientOp::Copy{src, dst});

        dst
    }

    pub fn always_zero_tensor(&mut self, shape: TensorShape) -> DiffTensorPtr
    {
        let dst = self.new_tensor_op(shape);

        self.add_recording_operation(Op::ZeroTensor(dst));

        dst
    }

    pub fn batch_replicate(&mut self, target_batch_size: usize, src: DiffTensorPtr) -> DiffTensorPtr
    {
        let src_shape = self.tensor_shape(src.as_value());

        debug_assert_eq!(src_shape.batch_size, 1);

        let dst = self.new_tensor_op(TensorShape{batch_size: target_batch_size, ..src_shape});

        self.add_recording_operation(Op::BatchReplicate{src, dst});

        dst
    }

    pub fn sum_batch(&mut self, src: TensorPtr) -> TensorPtr
    {
        let src_shape = self.tensor_shape(src);

        let dst = self.memory.new_tensor_index(TensorShape{batch_size: 1, ..src_shape}.into());

        self.gradient_operations.push(GradientOp::SumBatch{value: src, scalar: 1.0, output: dst});

        dst
    }

    pub fn fill_batched(&mut self, shape: TensorShape, src: DiffTensorPtr) -> DiffTensorPtr
    {
        let src_shape = self.tensor_shape(src.as_value());

        debug_assert!(src_shape.is_batched_scalar());
        debug_assert_eq!(shape.batch_size, src_shape.batch_size);

        let dst = self.new_tensor_op(shape);

        self.add_recording_operation(Op::Fill{src, dst});

        dst
    }

    pub fn add_scalars(&mut self, a: DiffScalar, b: DiffScalar) -> DiffScalar
    {
        let output = self.new_value_op();

        self.add_recording_operation(Op::AddScalars{lhs: a, rhs: b, output});

        output
    }

    pub fn add_scalar(&mut self, a: DiffTensorPtr, b: f32) -> DiffTensorPtr
    {
        let shape = self.tensor_shape(a.as_value());

        let output = self.new_tensor_op(shape);

        self.add_recording_operation(Op::AddScalar{lhs: a, rhs: b, output});

        output
    }

    pub fn add(&mut self, a: DiffTensorPtr, b: DiffTensorPtr) -> DiffTensorPtr
    {
        impl_pair_tensor_op!(self, a, b, Add)
    }

    pub fn sub(&mut self, a: DiffTensorPtr, b: DiffTensorPtr) -> DiffTensorPtr
    {
        impl_pair_tensor_op!(self, a, b, Sub)
    }

    pub fn sub_from_scalar(&mut self, a: f32, b: DiffTensorPtr) -> DiffTensorPtr
    {
        let shape = self.tensor_shape(b.as_value());

        let output = self.new_tensor_op(shape);

        self.add_recording_operation(Op::SubFromScalar{lhs: a, rhs: b, output});

        output
    }

    pub fn mul_scalars(&mut self, a: DiffScalar, b: DiffScalar) -> DiffScalar
    {
        let output = self.new_value_op();

        self.add_recording_operation(Op::MulScalars{lhs: a, rhs: b, output});

        output
    }

    pub fn mul_scalar(&mut self, a: DiffTensorPtr, b: f32) -> DiffTensorPtr
    {
        let shape = self.tensor_shape(a.as_value());

        let output = self.new_tensor_op(shape);

        self.add_recording_operation(Op::MulScalar{lhs: a, rhs: b, output});

        output
    }

    pub fn mul_scalar_no_diff(&mut self, a: TensorPtr, b: f32) -> TensorPtr
    {
        let shape = self.tensor_shape(a);

        let output = self.memory.new_tensor_index(shape.into());

        self.gradient_operations.push(GradientOp::MulScalar{lhs: a, rhs: b, output});

        output
    }

    pub fn cap_magnitude(&mut self, value: TensorPtr, magnitude: f32) -> TensorPtr
    {
        let shape = self.tensor_shape(value);

        let output = self.memory.new_tensor_index(shape.into());

        self.gradient_operations.push(GradientOp::CapMagnitude{value, magnitude, output});

        output
    }

    pub fn sgd_optimizer(&mut self, gradient: TensorPtr) -> TensorPtr
    {
        let shape = self.tensor_shape(gradient);

        let output = self.memory.new_tensor_index(shape.into());

        self.gradient_operations.push(GradientOp::OptimizerSgd{gradient, output});

        output
    }

    pub fn powersign_optimizer(
        &mut self,
        gradient: TensorPtr,
        info: PowerSignGradientInfo<TensorPtr>
    ) -> TensorPtr
    {
        let shape = self.tensor_shape(gradient);

        let output = self.memory.new_tensor_index(shape.into());

        self.gradient_operations.push(GradientOp::OptimizerPowerSign{gradient, m: info.m, output});

        output
    }

    pub fn adam_optimizer(
        &mut self,
        gradient: TensorPtr,
        info: AdamGradientInfo<TensorPtr>
    ) -> TensorPtr
    {
        let shape = self.tensor_shape(gradient);

        let output = self.memory.new_tensor_index(shape.into());

        self.gradient_operations.push(GradientOp::OptimizerAdam{gradient, m: info.m, v: info.v, output});

        output
    }

    pub fn adamw_optimizer(
        &mut self,
        gradient: TensorPtr,
        info: AdamGradientInfo<TensorPtr>
    ) -> TensorPtr
    {
        let shape = self.tensor_shape(gradient);

        let output = self.memory.new_tensor_index(shape.into());

        self.gradient_operations.push(GradientOp::OptimizerAdamW{gradient, m: info.m, v: info.v, output});

        output
    }

    pub fn new_dropout_seed(&mut self) -> SeedIndex
    {
        let seed_index = SeedIndex(self.memory.seeds.len());
        self.memory.seeds.push(0);

        seed_index
    }

    pub fn dropout(&mut self, value: DiffTensorPtr, probability: f32) -> DiffTensorPtr
    {
        let seed = self.new_dropout_seed();

        self.dropout_with_seed(value, probability, seed)
    }

    pub fn dropout_with_seed(&mut self, value: DiffTensorPtr, probability: f32, seed: SeedIndex) -> DiffTensorPtr
    {
        if probability == 0.0
        {
            return value;
        }

        let shape = self.tensor_shape(value.as_value());

        let output = self.new_tensor_op(shape.into());

        self.add_recording_operation(Op::Dropout{value, probability, seed_index: seed, output});

        output
    }

    pub fn mul_componentwise(&mut self, a: DiffTensorPtr, b: DiffTensorPtr) -> DiffTensorPtr
    {
        impl_pair_tensor_op!(self, a, b, MulComponentwise)
    }

    pub fn matmulv(&mut self, a: DiffTensorPtr, b: DiffTensorPtr) -> DiffTensorPtr
    {
        let TensorShape{rows: a_rows, columns: a_columns, ..} = self.tensor_shape(a.as_value());
        let TensorShape{rows: b_rows, columns: b_columns, batch_size: b_batch_size} = self.tensor_shape(b.as_value());

        debug_assert_eq!(a_columns, b_rows);

        if let Some(a_gradient) = a.as_gradient()
        {
            debug_assert_eq!(self.tensor_shape(a_gradient).batch_size, b_batch_size);
        }

        let output = self.new_tensor_op(TensorShape{rows: a_rows, columns: b_columns, batch_size: b_batch_size});

        self.add_recording_operation(Op::Matmulv{lhs: a, rhs: b, output});

        output
    }

    pub fn matmulv_add(&mut self, a: DiffTensorPtr, b: DiffTensorPtr, added: DiffTensorPtr) -> DiffTensorPtr
    {
        let TensorShape{rows: a_rows, columns: a_columns, ..} = self.tensor_shape(a.as_value());
        let TensorShape{rows: b_rows, columns: b_columns, batch_size: b_batch_size} = self.tensor_shape(b.as_value());

        let added_shape = self.tensor_shape(added.as_value());

        debug_assert_eq!(a_columns, b_rows);

        debug_assert_eq!(a_rows, added_shape.rows);
        debug_assert_eq!(b_columns, added_shape.columns);

        if let Some(a_gradient) = a.as_gradient()
        {
            debug_assert_eq!(self.tensor_shape(a_gradient).batch_size, b_batch_size);
        }

        if let Some(added_gradient) = added.as_gradient()
        {
            debug_assert_eq!(self.tensor_shape(added_gradient).batch_size, b_batch_size);
        }

        let output = self.new_tensor_op(TensorShape{batch_size: b_batch_size, ..added_shape});

        self.add_recording_operation(Op::MatmulvAdd{lhs: a, rhs: b, added, output});

        output
    }

    pub fn matmul_onehotv(&mut self, a: DiffTensorPtr, b: OneHotIndex) -> DiffTensorPtr
    {
        let TensorShape{rows: a_rows, ..} = self.tensor_shape(a.as_value());
        let b_columns = 1;

        let b_batch_size = self.one_hot_batch_size(b);

        let output = self.new_tensor_op(TensorShape{rows: a_rows, columns: b_columns, batch_size: b_batch_size});

        self.add_recording_operation(Op::MatmulOneHotv{lhs: a, rhs: b, output});

        output
    }

    pub fn matmul_onehotv_add(&mut self, a: DiffTensorPtr, b: OneHotIndex, added: DiffTensorPtr) -> DiffTensorPtr
    {
        let TensorShape{rows: a_rows, batch_size: a_batch_size, ..} = self.tensor_shape(a.as_value());
        let b_columns = 1;

        let b_batch_size = self.one_hot_batch_size(b);

        let added_shape = self.tensor_shape(added.as_value());

        debug_assert_eq!(a_rows, added_shape.rows);
        debug_assert_eq!(b_columns, added_shape.columns);

        debug_assert_eq!(a_batch_size, added_shape.batch_size);

        let output = self.new_tensor_op(TensorShape{batch_size: b_batch_size, ..added_shape});

        self.add_recording_operation(Op::MatmulOneHotvAdd{lhs: a, rhs: b, added, output});

        output
    }

    pub fn outer_product(&mut self, a: DiffTensorPtr, b: DiffTensorPtr) -> DiffTensorPtr
    {
        let TensorShape{rows: a_rows, columns: a_columns, batch_size: a_batch_size} = self.tensor_shape(a.as_value());
        let TensorShape{rows: b_rows, columns: b_columns, batch_size: b_batch_size} = self.tensor_shape(b.as_value());

        debug_assert_eq!(a_columns, 1);
        debug_assert_eq!(b_columns, 1);

        debug_assert_eq!(a_batch_size, b_batch_size);

        let output = self.new_tensor_op(TensorShape{rows: a_rows, columns: b_rows, batch_size: a_batch_size});

        self.add_recording_operation(Op::OuterProduct{lhs: a, rhs: b, output});

        output
    }

    pub fn outer_product_one_hot(&mut self, a: DiffTensorPtr, b: OneHotIndex) -> DiffTensorPtr
    {
        let TensorShape{rows: a_rows, columns: a_columns, batch_size: a_batch_size} = self.tensor_shape(a.as_value());
        let b_rows = self.get_one_hot_data(b).layer_size;

        debug_assert_eq!(a_columns, 1);

        let output = self.new_tensor_op(TensorShape{rows: a_rows, columns: b_rows, batch_size: a_batch_size});

        self.add_recording_operation(Op::OuterProductOneHot{lhs: a, rhs: b, output});

        output
    }

    fn gradient_batch_size_of(&self, x: &DiffTensorPtr) -> Option<usize>
    {
        x.as_gradient().map(|gradient| self.tensor_shape(gradient).batch_size)
    }

    pub fn sum_tensor(&mut self, a: DiffTensorPtr) -> DiffTensorPtr
    {
        let batch_size = self.tensor_shape(a.as_value()).batch_size;

        let output = self.new_tensor_op(TensorShape{rows: 1, columns: 1, batch_size});

        self.add_recording_operation(Op::SumTensor{value: a, output});

        output
    }

    pub fn max_tensor(&mut self, a: DiffTensorPtr) -> DiffTensorPtr
    {
        let batch_size = self.tensor_shape(a.as_value()).batch_size;

        let output = self.new_tensor_op(TensorShape{rows: 1, columns: 1, batch_size});

        self.add_recording_operation(Op::MaxTensor{value: a, output});

        output
    }

    pub fn dot(&mut self, a: DiffTensorPtr, b: DiffTensorPtr) -> DiffTensorPtr
    {
        let shape = self.tensor_shape(a.as_value());

        debug_assert_eq!(shape, self.tensor_shape(b.as_value()));

        let output = self.new_tensor_op(TensorShape{rows: 1, columns: 1, batch_size: shape.batch_size});

        self.add_recording_operation(Op::Dot{lhs: a, rhs: b, output});

        output
    }

    pub fn pow(&mut self, a: DiffTensorPtr, power: i32) -> DiffTensorPtr
    {
        let shape = self.tensor_shape(a.as_value());

        let output = self.new_tensor_op(shape);

        self.add_recording_operation(Op::Pow{lhs: a, power, output});

        output
    }

    pub fn sigmoid(&mut self, a: DiffTensorPtr) -> DiffTensorPtr
    {
        impl_map_tensor_op!(self, a, Sigmoid)
    }

    pub fn tanh(&mut self, a: DiffTensorPtr) -> DiffTensorPtr
    {
        impl_map_tensor_op!(self, a, Tanh)
    }

    pub fn relu(&mut self, a: DiffTensorPtr) -> DiffTensorPtr
    {
        impl_map_tensor_op!(self, a, Relu)
    }

    pub fn leaky_relu(&mut self, a: DiffTensorPtr) -> DiffTensorPtr
    {
        impl_map_tensor_op!(self, a, LeakyRelu)
    }

    pub fn gaussian_relu(&mut self, a: DiffTensorPtr) -> DiffTensorPtr
    {
        impl_map_tensor_op!(self, a, GaussianRelu)
    }

    pub fn softmax_cross_entropy(&mut self, values: DiffTensorPtr, targets: OneHotIndex) -> (DiffTensorPtr, DiffTensorPtr)
    {
        let shape@TensorShape{rows: _, columns, batch_size} = self.tensor_shape(values.as_value());

        debug_assert_eq!(columns, 1);

        let softmaxed_output = self.memory.new_tensor(false, shape.into());

        let output = self.new_tensor_op(TensorShape{rows: 1, columns: 1, batch_size});

        self.add_recording_operation(Op::SoftmaxCrossEntropy{values, targets, softmaxed_output, output});

        (softmaxed_output, output)
    }

    pub fn tensor_shape(&self, tensor: TensorPtr) -> TensorShape
    {
        self.memory.tensor_shape(tensor)
    }

    pub fn one_hot_batch_size(&self, index: OneHotIndex) -> usize
    {
        self.memory.one_hot_batch_size(index)
    }

    pub fn resolve_tensor_ptr(&self, index_ptr: TensorPtr) -> ShapedTensorIndex
    {
        debug_assert_eq!(self.state, RecorderState::Ready);

        let shape = self.memory.tensor_shape(index_ptr);

        let index = self.memory.resolve_tensor_ptr(index_ptr);

        ShapedTensorIndex{index, shape}
    }

    pub fn resolve_diff_tensor_ptr(&self, diff: DiffTensorPtr) -> DiffTensor
    {
        DiffTensor{
            index: self.resolve_tensor_ptr(diff.index),
            gradient: diff.gradient.map(|x| self.resolve_tensor_ptr(x))
        }
    }

    pub fn store_tensor_until_end(&mut self, index_ptr: TensorPtr)
    {
        debug_assert!(self.state.before_or_at(RecorderState::AwaitingResolve));

        self.memory.live_ranges.outputs.push(index_ptr.into());
    }

    pub fn store_tensor_as_output(&mut self, index_ptr: TensorPtr)
    {
        self.store_tensor_until_end(index_ptr);

        let key = StoreCheckKey::PreResolve(index_ptr);

        if !self.memory.store_tensors_check.contains(&key)
        {
            self.memory.store_tensors_check.push(key);
        }
    }

    pub fn store_value_until_end(&mut self, index: ValueIndex)
    {
        debug_assert!(self.state.before_or_at(RecorderState::AwaitingGradient));

        #[cfg(debug_assertions)]
        {
            let key = StoreCheckKey::PreResolve(index);

            if !self.memory.store_values_check.contains(&key)
            {
                self.memory.store_values_check.push(key);
            }
        }

        self.memory.live_ranges.outputs.push(index.into());
    }

    pub fn begin_loop(&mut self, inputs: Vec<InputTypePtr>) -> LoopIndex
    {
        debug_assert_eq!(self.state, RecorderState::Recording);
        debug_assert_matches!(self.operations_target, OperationsTarget::Normal);

        #[cfg(debug_assertions)]
        {
            inputs.iter().for_each(|input|
            {
                if let InputTypePtr::Normal(tensor) = input
                {
                    self.memory.set_tensors_check.push((*tensor).into());
                }
            });
        }

        let id = LoopIndex(self.loops.len());
        let operation_index = LoopOperationIndex(self.recording_operations.len());

        let loops_values_index = LoopValuesIndex(self.loops_memory.loops_values.len());
        self.loops_memory.loops_values.push(LoopValues::default());

        let loops_stack_index = LoopStackIndex(self.loops_memory.loops_stack.len());
        self.loops_memory.loops_stack.push(LoopStack::default());

        self.loops.push(LoopInfo{
            times: 0,
            times_total: 0,
            current_index: 0,
            reversed: false,
            loops_gradient: None,
            gradient_of_loop: None,
            kept_inside: Vec::new(),
            defined_values: Vec::new(),
            used_values: Vec::new(),
            input_values: loops_values_index,
            stack_values: loops_stack_index,
            inputs: Vec::new(),
            expected_pairs: Vec::new()
        });

        self.recording_operations.push(Op::Loop{index: id, inputs, ops: Vec::new()});

        self.operations_target = OperationsTarget::Loop(operation_index);

        id
    }

    pub fn end_loop(&mut self, _index: LoopIndex)
    {
        debug_assert_eq!(self.state, RecorderState::Recording);

        self.operations_target = OperationsTarget::Normal;
    }

    pub fn set_loop_times(&mut self, index: LoopIndex, times: usize)
    {
        let this_loop = &mut self.loops[index.0];

        this_loop.times_total = times;

        if let Some(loops_gradient) = this_loop.loops_gradient
        {
            self.set_loop_times(loops_gradient, times);
        }
    }

    pub fn set_loop_inputs(&mut self, index: LoopIndex, inputs: impl Into<LoopInputs>)
    {
        let inputs = inputs.into();

        self.loops_memory.loops_values[self.loops[index.0].input_values.0].input_values = inputs;
    }

    pub fn calculate_feedforward(&mut self, inputs_in_flight: Option<usize>)
    {
        let count = self.feedforward_operations_count;

        self.calculate_steps(&mut |_| { unimplemented!() }, count, 0, true, inputs_in_flight);
    }

    pub fn calculate_feedforward_with_dependent(
        &mut self,
        dependent_inputs: &mut dyn FnMut(InputsSpecifier) -> OwnedInputType
    )
    {
        let count = self.feedforward_operations_count;

        self.calculate_steps(dependent_inputs, count, 0, true, None);
    }

    pub fn calculate(&mut self, t: u64, is_last_step: bool)
    {
        let total = self.raw_operations.len();

        self.calculate_steps(&mut |_| { unimplemented!() }, total, t, is_last_step, None);
    }

    fn calculate_steps(
        &mut self,
        dependent_inputs: &mut dyn FnMut(InputsSpecifier) -> OwnedInputType,
        end: usize,
        t: u64,
        is_last_step: bool,
        inputs_in_flight: Option<usize>
    )
    {
        debug_assert_eq!(self.state, RecorderState::Ready);

        self.memory.phi_other_selectors_values.iter_mut().for_each(|selector| selector.is_set = false);

        for loop_index in 0..self.loops.len()
        {
            let loop_info = &mut self.loops[loop_index];

            let inputs_count = loop_info.inputs.len();

            debug_assert!(loop_info.times_total > 0, "LoopIndex({loop_index}) was uninitialized or has 0 iterations");

            if inputs_count > 0
            {
                loop_info.current_index = match &self.loops_memory.loops_values[loop_info.input_values.0].input_values
                {
                    LoopInputs::Values(input_values) =>
                    {
                        let input_values_amount = input_values.len();

                        debug_assert_eq!(
                            loop_info.times_total * loop_info.inputs.len(),
                            input_values_amount,
                            "loop with {} iterations, {} inputs each, must have {} input values, got {input_values_amount}",
                            loop_info.times_total,
                            loop_info.inputs.len(),
                            loop_info.times_total * loop_info.inputs.len()
                        );

                        if loop_info.reversed
                        {
                            loop_info.times_total - 1
                        } else
                        {
                            0
                        }
                    },
                    LoopInputs::Dependent(_) =>
                    {
                        debug_assert!(!loop_info.reversed);

                        0
                    }
                };
            }

            loop_info.times = loop_info.times_total;
        }

        self.memory.seeds.iter_mut().for_each(|seed|
        {
            *seed = fastrand::u64(..);
        });

        #[cfg(debug_assertions)]
        {
            self.memory.tensor_inputs.iter().for_each(|input_tensor_ptr|
            {
                let contains_ptr = self.memory.set_tensors_check.iter()
                    .filter_map(|x| if let InputCheckType::Ptr(x) = x { Some(x) } else { None })
                    .any(|x| x == input_tensor_ptr);

                if contains_ptr
                {
                    return;
                }

                if let Some(input_memory_index) = self.memory.tensors_memory[input_tensor_ptr.0].memory
                {
                    let contains_index = self.memory.set_tensors_check.iter()
                        .filter_map(|x| if let InputCheckType::Index(x) = x { Some(x) } else { None })
                        .any(|x| *x == input_memory_index);

                    assert!(contains_index, "{} ({input_memory_index:?}) wasnt set", self.memory.format_variable(*input_tensor_ptr));
                } else
                {
                    panic!("input {input_tensor_ptr:?} wasnt allocated");
                }
            });
        }

        fn get_buffer(memory: &OperationsRecorderMemory, raw_data_pointer: TensorRawDataPointer) -> &wgpu::Buffer
        {
            &get_raw_array(&memory.tensors_raw_data, raw_data_pointer).buffer
        }

        fn copy_equal_buffers(encoder: &mut Option<wgpu::CommandEncoder>, src: &wgpu::Buffer, dst: &wgpu::Buffer)
        {
            encoder.as_mut().unwrap().copy_buffer_to_buffer(src, 0, dst, 0, src.size());
        }

        struct WgpuInfo<'a, 'b, 's>
        {
            encoder: &'a mut Option<wgpu::CommandEncoder>,
            compute_pass: &'b mut Option<wgpu::ComputePass<'static>>,
            device: &'s wgpu::Device
        }

        fn try_end_compute_pass(compute_pass: &mut Option<wgpu::ComputePass<'static>>)
        {
            *compute_pass = None;
        }

        macro_rules! optimizer_uniform_buffer
        {
            () =>
            {
                &self.raw_array_memory.uniform_buffers[OPTIMIZER_UNIFORM_BUFFER_INDEX]
            }
        }

        #[cfg(feature="timedebug")]
        #[derive(Debug, Clone, Copy)]
        struct QueryIndex
        {
            set: usize,
            index: u32,
            operation_index: usize
        }

        #[cfg(feature="timedebug")]
        let mut current_timestamp = QueryIndex{
            set: 0,
            index: 0,
            operation_index: 0
        };

        #[cfg(feature="timedebug")]
        let mut timestamps: HashMap<&'static str, Vec<(QueryIndex, Option<QueryIndex>)>> = HashMap::new();

        #[cfg(feature="timedebug")]
        let max_queries = 4096;

        #[cfg(feature="timedebug")]
        let mut query_sets = vec![self.raw_array_memory.device.create_query_set(&wgpu::QuerySetDescriptor{
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count: max_queries
        })];

        #[cfg(feature="timedebug")]
        let mut record_timestamp = {
            let timestamps = &mut timestamps;
            let current_timestamp = &mut current_timestamp;
            let query_sets = &mut query_sets;
            move |device: &wgpu::Device, encoder: &mut Option<wgpu::CommandEncoder>, name: &'static str, i: usize|
            {
                let this_timestamps = timestamps.entry(name).or_default();

                current_timestamp.operation_index = i;

                if let Some(last_recorded) = this_timestamps.last_mut()
                {
                    if last_recorded.1.is_some()
                    {
                        this_timestamps.push((*current_timestamp, None));
                    } else
                    {
                        last_recorded.1 = Some(*current_timestamp);
                    }
                } else
                {
                    this_timestamps.push((*current_timestamp, None));
                }

                encoder.as_mut().unwrap().write_timestamp(&query_sets[current_timestamp.set], current_timestamp.index);
                current_timestamp.index += 1;

                if current_timestamp.index == max_queries
                {
                    current_timestamp.index = 0;
                    current_timestamp.set += 1;

                    query_sets.push(device.create_query_set(&wgpu::QuerySetDescriptor{
                        label: None,
                        ty: wgpu::QueryType::Timestamp,
                        count: max_queries
                    }));
                }
            }
        };

        let mut stack_buffer_indices: HashMap<u64, usize> = HashMap::new();

        let mut compute_pass: Option<wgpu::ComputePass> = None;

        // to prevent printed stuff from overlapping
        #[cfg(feature="printcalculations")]
        self.block_until_finished();

        self.raw_array_memory.ensure_encoder_exists();

        if let Some(optimizer) = self.optimizer.as_ref()
        {
            let info = RefCell::borrow(&optimizer).as_bytes(t as f32);

            if optimizer_uniform_buffer!().size() == 0
            {
                let buffer = self.raw_array_memory.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{
                    label: Some("optimizer_uniform"),
                    contents: &info,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST
                });

                self.raw_array_memory.uniform_buffers[OPTIMIZER_UNIFORM_BUFFER_INDEX] = buffer;
            } else
            {
                let mut view = self.raw_array_memory.staging_belt.write_buffer(
                    self.raw_array_memory.encoder.as_mut().unwrap(),
                    optimizer_uniform_buffer!(),
                    0,
                    NonZero::new(info.len() as u64).unwrap()
                );

                view.copy_from_slice(&info);
            }
        }

        let mut i = 0;
        while i < end
        {
            let name: &'static str = self.raw_operations[i].debug_name();

            #[cfg(feature="printcalculations")]
            let print_this: bool;

            #[cfg(feature="printcalculations")]
            fn print_this_calculation(name: &'static str) -> bool
            {
                std::env::var("PRINT_CALCULATIONS_FILTER").map(|x| x.contains(name)).unwrap_or(true)
            }

            #[cfg(feature="printcalculations")]
            fn resubmit_encoder(raw_array_memory: &mut RawArrayMemory)
            {
                raw_array_memory.staging_belt.finish_and_recall_on_submit(raw_array_memory.encoder.as_mut().unwrap());

                raw_array_memory.queue.submit([raw_array_memory.encoder.take().unwrap().finish()]);

                let new_encoder = raw_array_memory.device.create_command_encoder(&wgpu::CommandEncoderDescriptor{
                    label: None
                });

                raw_array_memory.encoder = Some(new_encoder);
            }

            #[allow(unused_macros)]
            macro_rules! debug_calculate_common
            {
                ($has_value:expr, ($($t_name:ident),*$(,)?),($($v_name:ident),*$(,)?)) =>
                {
                    #[allow(unused_assignments)]
                    #[cfg(feature="printcalculations")]
                    {
                        #[allow(unused_variables, unused_mut)]
                        let mut is_first = true;

                        $(
                            if !is_first { eprint!(", "); }

                            let var_name = self.memory.format_diff_value_raw(self.memory.raw_ptr_to_diff_value_raw($t_name.to_linear_pointer()));
                            eprint!("{}: {}", stringify!($t_name), var_name);

                            if $has_value
                            {
                                eprint!(" = {:?}", &self.memory.get_tensor_blocking_ptr::<f32>(&self.raw_array_memory, *$t_name).unwrap().0);
                            }

                            is_first = false;
                        )*

                        $(
                            if !is_first { eprint!(", "); }

                            let var_name = self.memory.format_variable(*$v_name);
                            eprint!("{}: {} = {:?}", stringify!($v_name), var_name, &self.memory.values[$v_name.0]);

                            is_first = false;
                        )*
                    }
                }
            }

            macro_rules! debug_calculate_values
            {
                (($($t_name:ident),*),($($v_name:ident),*)) =>
                {
                    #[cfg(feature="timedebug")]
                    {
                        try_end_compute_pass(&mut compute_pass);
                        record_timestamp(&self.raw_array_memory.device, &mut self.raw_array_memory.encoder, name, i);
                    }

                    #[cfg(debug_assertions)]
                    {
                        $(
                            self.memory.verify_raw_ptr_use(*$t_name);
                        )*
                    }

                    #[cfg(feature="printcalculations")]
                    {
                        print_this = print_this_calculation(name);

                        self.raw_array_memory.encoder.as_mut().unwrap().push_debug_group(name);

                        if print_this
                        {
                            let _count: usize = {let _a: [(); _] = [$({ let _ = stringify!($t_name); () },)* $({ let _ = stringify!($v_name); () },)*]; _a}.len();

                            eprint!("{}", name);

                            if _count > 0
                            {
                                eprint!(" (BEFORE ");
                            }

                            debug_calculate_common!(false, ($($t_name,)*),($($v_name,)*));

                            if _count > 0
                            {
                                eprint!(")");
                            }
                        }
                    }
                }
            }

            macro_rules! debug_calculate_values_result
            {
                (($($t_name:ident),*),($($v_name:ident),*)) =>
                {
                    #[cfg(feature="timedebug")]
                    {
                        try_end_compute_pass(&mut compute_pass);
                        record_timestamp(&self.raw_array_memory.device, &mut self.raw_array_memory.encoder, name, i);
                    }

                    #[cfg(feature="printcalculations")]
                    {
                        try_end_compute_pass(&mut compute_pass);

                        self.raw_array_memory.encoder.as_mut().unwrap().pop_debug_group();

                        if print_this
                        {
                            let _count: usize = {let _a: [(); _] = [$({ let _ = stringify!($t_name); () },)* $({ let _ = stringify!($v_name); () },)*]; _a}.len();

                            if _count > 0
                            {
                                eprint!(" (AFTER ");
                            }

                            if cfg!(feature="dumpmemory")
                            {
                                $(
                                {
                                    let raw_array = get_raw_array(&self.memory.tensors_raw_data, *$t_name);
                                    copy_equal_buffers(
                                        &mut self.raw_array_memory.encoder,
                                        &raw_array.buffer,
                                        raw_array.output_buffer.as_ref().expect("must exist")
                                    );
                                }
                                )*
                            }

                            resubmit_encoder(&mut self.raw_array_memory);

                            debug_calculate_common!(cfg!(feature="dumpmemory"), ($($t_name,)*),($($v_name,)*));

                            if _count > 0
                            {
                                eprint!(")");
                            }

                            eprintln!();
                        }
                    }

                    #[cfg(debug_assertions)]
                    {
                        $(
                            self.memory.verify_raw_ptr_assign(*$t_name);
                        )*
                    }
                }
            }

            fn create_bind_group_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_>
            {
                wgpu::BindGroupEntry{
                    binding,
                    resource: buffer.as_entire_binding()
                }
            }

            let bind_group_entry = |binding, raw_data_pointer: TensorRawDataPointer|
            {
                create_bind_group_entry(binding, &get_raw_array(&self.memory.tensors_raw_data, raw_data_pointer).buffer)
            };

            fn create_bind_group(
                bind_groups: &mut [Vec<wgpu::BindGroup>],
                device: &wgpu::Device,
                bind_group_entries: &[wgpu::BindGroupEntry],
                kernel_layout: &KernelLayout,
                name: &'static str,
                operation_index: usize
            )
            {
                bind_groups[operation_index].push(device.create_bind_group(&wgpu::BindGroupDescriptor{
                    label: Some(name),
                    layout: &kernel_layout.bind_group_layout,
                    entries: bind_group_entries
                }));
            }

            macro_rules! try_create_bind_group
            {
                ($kernel_layout:expr, $bind_group_entries:expr, $kernel:expr, $group_index:literal) =>
                {
                    if self.raw_array_memory.bind_groups[i].len() == $group_index
                    {
                        create_bind_group(
                            &mut self.raw_array_memory.bind_groups,
                            &self.raw_array_memory.device,
                            $bind_group_entries,
                            $kernel_layout,
                            $kernel,
                            i
                        );
                    }
                }
            }

            fn do_kernel_operation(
                compute_pass: &mut Option<wgpu::ComputePass>,
                encoder: &mut Option<wgpu::CommandEncoder>,
                kernels: &[wgpu::ComputePipeline],
                bind_groups: &[Vec<wgpu::BindGroup>],
                kernel: OpKernel,
                operation_index: usize,
                group_index: usize
            )
            {
                if compute_pass.is_none()
                {
                    *compute_pass = Some(encoder.as_mut().unwrap().begin_compute_pass(&wgpu::ComputePassDescriptor{
                        label: Some(&(kernel.name().to_owned() + "_compute_pass")),
                        timestamp_writes: None
                    }).forget_lifetime());
                }

                let compute_pass = compute_pass.as_mut().expect("must be inside a compute pass");

                compute_pass.set_pipeline(&kernels[kernel as usize]);

                let bind_group = &bind_groups[operation_index][group_index];

                compute_pass.set_bind_group(0, bind_group, &[]);
            }

            macro_rules! do_kernel_operation
            {
                ($kernel:ident, $operation_index:expr, $group_index:literal) =>
                {
                    {
                        do_kernel_operation(
                            &mut compute_pass,
                            &mut self.raw_array_memory.encoder,
                            &self.raw_array_memory.kernels,
                            &self.raw_array_memory.bind_groups,
                            OpKernel::$kernel,
                            $operation_index,
                            $group_index
                        );
                    }
                }
            }

            const WORK_GROUP_SIZE: usize = 64;

            fn exact_workgroup(compute_pass: &mut Option<wgpu::ComputePass>, size: usize)
            {
                compute_pass.as_mut().expect("must be inside compute pass")
                    .dispatch_workgroups(size as u32, 1, 1);
            }

            fn single_workgroup(compute_pass: &mut Option<wgpu::ComputePass>, size: usize)
            {
                exact_workgroup(compute_pass, size.div_ceil(WORK_GROUP_SIZE))
            }

            fn copy_tensor(
                wgpu_info: WgpuInfo,
                memory: &OperationsRecorderMemory,
                src: TensorRawDataPointer,
                dst: TensorRawDataPointer
            )
            {
                debug_assert_eq!(src.shape, dst.shape);

                try_end_compute_pass(wgpu_info.compute_pass);

                copy_equal_buffers(wgpu_info.encoder, get_buffer(memory, src), get_buffer(memory, dst));
            }

            fn scratch_buffers_iter<'a, 'b, 's, 'w, V: IntoIterator<Item=TensorRawDataPointer>>(
                wgpu_info: WgpuInfo<'a, 'b, 's>,
                tensors_raw_data: &'s [RawArray],
                scratch_buffers: &'w [wgpu::Buffer],
                indices: &'s [ScratchBufferIndex],
                values: V
            ) -> impl Iterator<Item=&'w wgpu::Buffer> + use<'a, 'b, 's, 'w, V>
            {
                try_end_compute_pass(wgpu_info.compute_pass);

                indices.iter().copied().zip(values).map(move |(index, value)|
                {
                    let scratch_buffer = &scratch_buffers[index.0];

                    let input_buffer = &get_raw_array(tensors_raw_data, value).buffer;

                    copy_equal_buffers(wgpu_info.encoder, input_buffer, scratch_buffer);

                    scratch_buffer
                })
            }

            fn copy_scratch_buffer<'a>(
                wgpu_info: WgpuInfo,
                tensors_raw_data: &[RawArray],
                scratch_buffers: &'a [wgpu::Buffer],
                indices: &[ScratchBufferIndex],
                values: TensorRawDataPointer
            ) -> &'a wgpu::Buffer
            {
                debug_assert_eq!(indices.len(), 1, "must have 1 scratch buffer, has {}", indices.len());

                scratch_buffers_iter(wgpu_info, tensors_raw_data, scratch_buffers, indices, [values])
                    .next()
                    .unwrap()
            }

            fn dropout_states<'a>(
                scratch_buffers: &'a [wgpu::Buffer],
                scratch_buffers_locations: &[Vec<ScratchBufferIndex>],
                staging_belt: &mut wgpu::util::StagingBelt,
                encoder: &mut Option<wgpu::CommandEncoder>,
                seed: u64,
                probability: f32,
                i: usize
            ) -> &'a wgpu::Buffer
            {
                let scratch_buffer = {
                    let index: ScratchBufferIndex = scratch_buffers_locations[i][0];

                    &scratch_buffers[index.0]
                };

                let mut generator = fastrand::Rng::with_seed(seed);
                let generate_packed_bools = move || -> u8
                {
                    let mut output: u8 = 0;

                    for i in 0..8
                    {
                        let bit = if generator.f32() < probability { 0 } else { 1 };

                        output |= bit << i;
                    }

                    output
                };

                let size = scratch_buffer.size();
                let mut view = staging_belt.write_buffer(
                    encoder.as_mut().unwrap(),
                    scratch_buffer,
                    0,
                    NonZero::new(size).unwrap()
                );

                view.slice(..).write_iter(iter::repeat_with(generate_packed_bools).take(size as usize));

                scratch_buffer
            }

            macro_rules! wgpu_info
            {
                () =>
                {
                    WgpuInfo{
                        encoder: &mut self.raw_array_memory.encoder,
                        compute_pass: &mut compute_pass,
                        device: &self.raw_array_memory.device
                    }
                }
            }

            macro_rules! current_uniform_buffer
            {
                () =>
                {
                    &self.raw_array_memory.uniform_buffers[self.raw_array_memory.uniform_buffers_locations[i].unwrap().0]
                }
            }

            match &self.raw_operations[i]
            {
                GradientOp::None
                | GradientOp::FeedforwardEndMarker => unreachable!(),
                GradientOp::Copy{src, dst} =>
                {
                    debug_calculate_values!((src),());

                    copy_tensor(wgpu_info!(), &self.memory, *src, *dst);

                    debug_calculate_values_result!((dst),());
                },
                GradientOp::CopyScalar{src, dst} =>
                {
                    debug_calculate_values!((),(src));

                    self.memory.values[dst.0] = self.memory.values[src.0];

                    debug_calculate_values_result!((),(dst));
                },
                GradientOp::ZeroValue(dst) =>
                {
                    debug_calculate_values!((),());

                    self.memory.values[dst.0] = 0.0;

                    debug_calculate_values_result!((),(dst));
                },
                GradientOp::ZeroTensor(dst) =>
                {
                    debug_calculate_values!((),());

                    try_end_compute_pass(&mut compute_pass);

                    let dst_buffer = get_buffer(&self.memory, *dst);
                    self.raw_array_memory.encoder.as_mut().unwrap().clear_buffer(dst_buffer, 0, None);

                    debug_calculate_values_result!((dst),());
                },
                GradientOp::PushStackValue{loop_index, value} =>
                {
                    debug_calculate_values!((),(value));

                    let loop_stack_index = self.loops[loop_index.0].stack_values;

                    #[allow(unused_mut)]
                    let mut stack_value: LoopStackValue<_, _> = self.memory.values[value.0].into();
                    stack_value.set_source(*value);

                    self.loops_memory.loops_stack[loop_stack_index.0].values_stack.push(stack_value);

                    debug_calculate_values_result!((),());
                },
                GradientOp::PushStackTensor{loop_index, tensor} =>
                {
                    debug_calculate_values!((tensor),());

                    let loop_stack_index = self.loops[loop_index.0].stack_values;

                    let buffer_size = (tensor.shape.size() * FLOAT_BYTES) as u64;

                    let this_size_buffers = self.raw_array_memory.stack_buffers.entry(buffer_size).or_default();

                    let this_stack_buffer_index_spot: &mut usize = stack_buffer_indices.entry(buffer_size).or_default();
                    let this_stack_buffer_index = *this_stack_buffer_index_spot;

                    *this_stack_buffer_index_spot += 1;

                    if this_size_buffers.len() == this_stack_buffer_index
                    {
                        let stack_buffer = self.raw_array_memory.device.create_buffer(&wgpu::BufferDescriptor{
                            label: None,
                            size: buffer_size,
                            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false
                        });

                        this_size_buffers.push(stack_buffer);
                    }

                    let stack_tensor_buffer = &this_size_buffers[this_stack_buffer_index];

                    try_end_compute_pass(&mut compute_pass);

                    copy_equal_buffers(&mut self.raw_array_memory.encoder, get_buffer(&self.memory, *tensor), stack_tensor_buffer);

                    #[allow(unused_mut)]
                    let mut stack_value: LoopStackValue<_, _> = this_stack_buffer_index.into();
                    stack_value.set_source(*tensor);

                    self.loops_memory.loops_stack[loop_stack_index.0].tensors_stack.push(stack_value);

                    debug_calculate_values_result!((),());
                },
                GradientOp::PopStackValue{loop_index, output} =>
                {
                    debug_calculate_values!((),());

                    let loop_stack_index = self.loops[loop_index.0].stack_values;

                    let stack_value = self.loops_memory.loops_stack[loop_stack_index.0].values_stack.pop()
                        .expect("stack must not be empty");

                    self.memory.values[output.0] = stack_value.get_stack_value_for(self, *loop_index, *output);

                    debug_calculate_values_result!((),(output));
                },
                GradientOp::PopStackTensor{loop_index, output} =>
                {
                    debug_calculate_values!((),());

                    let loop_stack_index = self.loops[loop_index.0].stack_values;

                    let stack_value = self.loops_memory.loops_stack[loop_stack_index.0].tensors_stack.pop()
                        .expect("stack must not be empty");

                    let stack_buffer_index = stack_value.get_stack_value_for(self, *loop_index, *output);

                    let buffer_size = (output.shape.size() * FLOAT_BYTES) as u64;

                    let tensor = &self.raw_array_memory.stack_buffers[&buffer_size][stack_buffer_index];

                    try_end_compute_pass(&mut compute_pass);

                    copy_equal_buffers(&mut self.raw_array_memory.encoder, &tensor, get_buffer(&self.memory, *output));

                    debug_calculate_values_result!((output),());
                },
                GradientOp::SetInputs(loop_index) =>
                {
                    try_end_compute_pass(&mut compute_pass);

                    let loop_info = &self.loops[loop_index.0];

                    let inputs_count = loop_info.inputs.len();
                    let is_last = loop_info.times <= 1;
                    let is_first = loop_info.is_first();

                    (0..inputs_count).for_each(|input_index|
                    {
                        if let Some(input_ptr) = loop_info.inputs[input_index].clone()
                        {
                            match input_ptr.condition
                            {
                                LoopInputCondition::ExistsNonLast => if is_last { return },
                                LoopInputCondition::ExistsLast => if !is_last { return },
                                LoopInputCondition::ExistsNonFirst => if is_first { return },
                                LoopInputCondition::Always => ()
                            }

                            let values = &mut self.loops_memory.loops_values[loop_info.input_values.0].input_values;

                            let is_dependent = match values
                            {
                                LoopInputs::Values(_) => false,
                                LoopInputs::Dependent(_) => true
                            };

                            let value = match values
                            {
                                LoopInputs::Values(values) =>
                                {
                                    &values[loop_info.current_index * inputs_count + input_index]
                                },
                                LoopInputs::Dependent(_) =>
                                {
                                    compute_pass = None;

                                    let specifier = InputsSpecifier::new(&mut self.raw_array_memory, &self.memory);

                                    &(dependent_inputs)(specifier)
                                }
                            };

                            let is_in_flight_limit = inputs_in_flight
                                .map(|x| (loop_info.times_total - loop_info.times + 1) % x == 0)
                                .unwrap_or(false);

                            if is_in_flight_limit
                            {
                                self.raw_array_memory.staging_belt.finish_and_recall_on_submit(self.raw_array_memory.encoder.as_mut().unwrap());

                                self.raw_array_memory.queue.submit([self.raw_array_memory.encoder.take().unwrap().finish()]);

                                self.raw_array_memory.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                            }

                            if is_dependent || is_in_flight_limit
                            {
                                let new_encoder = self.raw_array_memory.device.create_command_encoder(&wgpu::CommandEncoderDescriptor{
                                    label: None
                                });

                                self.raw_array_memory.encoder = Some(new_encoder);
                            }

                            #[cfg(debug_assertions)]
                            {
                                match input_ptr.input
                                {
                                    InputType::Normal(tensor) => self.memory.verify_raw_ptr_assign_index(tensor.index),
                                    InputType::OneHot(one_hot) => self.memory.verify_raw_ptr_assign_index(one_hot)
                                }
                            }

                            let raw_index = match input_ptr.input
                            {
                                InputType::Normal(tensor) => self.memory.tensors[tensor.index.0],
                                InputType::OneHot(one_hot) => self.memory.one_hot_buffers[one_hot.0].unwrap().to_linear_pointer()
                            };

                            let dst_buffer = &self.memory.tensors_raw_data[raw_index.raw_index.0].buffer;

                            {
                                let tensor_ref;
                                let bytes: &[u8];

                                match value
                                {
                                    OwnedInputType::Normal(tensor) =>
                                    {
                                        tensor_ref = tensor.as_ref();

                                        bytes = tensor_ref.bytes_slice();
                                    },
                                    OwnedInputType::OneHot(one_hot) =>
                                    {
                                        bytes = bytemuck::cast_slice(&one_hot.positions);
                                    }
                                }

                                let mut view = self.raw_array_memory.staging_belt.write_buffer(
                                    self.raw_array_memory.encoder.as_mut().unwrap(),
                                    dst_buffer,
                                    0,
                                    NonZero::new(bytes.len() as u64).unwrap()
                                );

                                view.copy_from_slice(bytes);
                            }
                        }
                    });
                },
                GradientOp::GetOtherSelectorValue{info: index, first, other, output} =>
                {
                    let this_selector = &mut self.memory.phi_other_selectors_values[index.0];

                    debug_assert_ne!(first, output);
                    debug_assert_ne!(other, output);

                    let src = if this_selector.is_set
                    {
                        debug_calculate_values!((),(other));

                        other
                    } else
                    {
                        debug_calculate_values!((),(first));

                        first
                    };

                    self.memory.values[output.0] = self.memory.values[src.0];

                    debug_calculate_values_result!((),(output));
                },
                GradientOp::GetOtherSelectorTensor{info: index, first, other, output} =>
                {
                    let this_selector = &mut self.memory.phi_other_selectors_values[index.0];

                    debug_assert_ne!(first, output);
                    debug_assert_ne!(other, output);

                    let src = if this_selector.is_set
                    {
                        debug_calculate_values!((other),());

                        other
                    } else
                    {
                        debug_calculate_values!((first),());

                        first
                    };

                    copy_tensor(wgpu_info!(), &self.memory, *src, *output);

                    debug_calculate_values_result!((output),());
                },
                GradientOp::OtherSelectorValueGradient{index, first, other, src} =>
                {
                    debug_calculate_values!((),(src));

                    let this_selector = &mut self.memory.phi_other_selectors_values[index.0];

                    let dst = if this_selector.is_set
                    {
                        first
                    } else
                    {
                        other
                    };

                    self.memory.values[dst.0] = self.memory.values[src.0];

                    if this_selector.is_set
                    {
                        debug_calculate_values_result!((),(first));
                    } else
                    {
                        debug_calculate_values_result!((),(other));
                    }
                },
                GradientOp::OtherSelectorTensorGradient{index, first, other, src} =>
                {
                    debug_calculate_values!((src),());

                    let this_selector = &mut self.memory.phi_other_selectors_values[index.0];

                    let is_set = this_selector.is_set;
                    let dst = if is_set
                    {
                        first
                    } else
                    {
                        other
                    };

                    copy_tensor(wgpu_info!(), &self.memory, *src, *dst);

                    if is_set
                    {
                        debug_calculate_values_result!((first),());
                    } else
                    {
                        debug_calculate_values_result!((other),());
                    }
                },
                GradientOp::SetOtherSelector(index) =>
                {
                    self.memory.phi_other_selectors_values[index.0].is_set = true;
                },
                GradientOp::GradientSelectAddValue{index, first, other, src, added} =>
                {
                    let this_selector = &mut self.memory.phi_other_selectors_values[index.0];

                    let src_value = self.memory.values[src.0];

                    let is_set = this_selector.is_set;

                    if is_set
                    {
                        debug_calculate_values!((),(src, added));

                        self.memory.values[other.0] = src_value + self.memory.values[added.0];
                    } else
                    {
                        debug_calculate_values!((),(src));

                        self.memory.values[first.0] = src_value;
                    }

                    if is_set
                    {
                        debug_calculate_values_result!((),(other));
                    } else
                    {
                        debug_calculate_values_result!((),(first));
                    }
                },
                GradientOp::GradientSelectAddTensor{index, first, other, src, added} =>
                {
                    let this_selector = &mut self.memory.phi_other_selectors_values[index.0];

                    let is_set = this_selector.is_set;

                    if is_set
                    {
                        debug_calculate_values!((src, added),());

                        debug_assert_eq!(src.shape, added.shape);
                        debug_assert_eq!(added.shape, other.shape);

                        try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r2_w1, &[
                            bind_group_entry(0, *src),
                            bind_group_entry(1, *added),
                            bind_group_entry(2, *other)
                        ], name, 0);

                        do_kernel_operation!(Add, i, 0);

                        single_workgroup(&mut compute_pass, src.size());
                    } else
                    {
                        debug_calculate_values!((src),());

                        copy_tensor(wgpu_info!(), &self.memory, *src, *first);
                    }

                    if is_set
                    {
                        debug_calculate_values_result!((other),());
                    } else
                    {
                        debug_calculate_values_result!((first),());
                    }
                },
                GradientOp::IfSetTensor{index, dst, src} =>
                {
                    if self.memory.phi_other_selectors_values[index.0].is_set
                    {
                        debug_calculate_values!((src),());

                        copy_tensor(wgpu_info!(), &self.memory, *src, *dst);

                        debug_calculate_values_result!((dst),());
                    }
                },
                GradientOp::IfNotSetTensor{index, dst, src} =>
                {
                    if !self.memory.phi_other_selectors_values[index.0].is_set
                    {
                        debug_calculate_values!((src),());

                        copy_tensor(wgpu_info!(), &self.memory, *src, *dst);

                        debug_calculate_values_result!((dst),());
                    }
                },
                GradientOp::SetOtherSelectorIfLast{loop_index, selector_index} =>
                {
                    if self.loops[loop_index.0].times <= 1
                    {
                        debug_assert!(!self.memory.phi_other_selectors_values[selector_index.0].is_set);

                        self.memory.phi_other_selectors_values[selector_index.0].is_set = true;
                    }
                },
                GradientOp::Jump(RawJumpInfo{loop_index, operation_index}) =>
                {
                    let loop_info = &mut self.loops[loop_index.0];
                    if loop_info.times > 1
                    {
                        i = operation_index.0;

                        loop_info.times -= 1;

                        if loop_info.reversed
                        {
                            loop_info.current_index = loop_info.current_index.saturating_sub(1);
                        } else
                        {
                            loop_info.current_index += 1;
                        }

                        continue;
                    }
                },
                GradientOp::JumpIf(condition, RawJumpInfo{loop_index, operation_index}) =>
                {
                    let needs_jump = match condition
                    {
                        JumpCondition::IfLast => self.loops[loop_index.0].times == 1,
                        JumpCondition::IfNotLast => self.loops[loop_index.0].times != 1,
                        JumpCondition::IfFirst => self.loops[loop_index.0].is_first()
                    };

                    if needs_jump
                    {
                        if cfg!(feature="printcalculations")
                        {
                            eprintln!("jumping to {}", operation_index.0);
                        }

                        i = operation_index.0;
                        continue;
                    }
                },
                GradientOp::MulComponentwiseAdd{lhs, rhs, added, output} =>
                {
                    debug_calculate_values!((lhs, rhs, added),());

                    debug_assert_eq!(lhs.shape, rhs.shape);
                    debug_assert_eq!(rhs.shape, output.shape);

                    copy_tensor(wgpu_info!(), &self.memory, *added, *output);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r2_w1, &[
                        bind_group_entry(0, *lhs),
                        bind_group_entry(1, *rhs),
                        bind_group_entry(2, *output)
                    ], name, 0);

                    do_kernel_operation!(MulComponentwiseAddInplace, i, 0);

                    single_workgroup(&mut compute_pass, lhs.size());

                    debug_calculate_values_result!((output),());
                },
                this_op@GradientOp::MulComponentwise{lhs, rhs, output}
                | this_op@GradientOp::MulComponentwiseAddInplace{lhs, rhs, added: _, output} =>
                {
                    debug_assert_eq!(lhs.shape, rhs.shape);
                    debug_assert_eq!(rhs.shape, output.shape);

                    match this_op
                    {
                        GradientOp::MulComponentwise{lhs, rhs, output} =>
                        {
                            debug_calculate_values!((lhs, rhs),());

                            try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r2_w1, &[
                                bind_group_entry(0, *lhs),
                                bind_group_entry(1, *rhs),
                                bind_group_entry(2, *output)
                            ], name, 0);

                            do_kernel_operation!(MulComponentwise, i, 0);
                        },
                        GradientOp::MulComponentwiseAddInplace{lhs, rhs, added, output} =>
                        {
                            debug_calculate_values!((lhs, rhs, added),());

                            debug_assert_eq!(added, output);

                            try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r2_w1, &[
                                bind_group_entry(0, *lhs),
                                bind_group_entry(1, *rhs),
                                bind_group_entry(2, *output)
                            ], name, 0);

                            do_kernel_operation!(MulComponentwiseAddInplace, i, 0);
                        },
                        _ => unreachable!()
                    }

                    single_workgroup(&mut compute_pass, lhs.size());

                    debug_calculate_values_result!((output),());
                },
                GradientOp::MulScalar{lhs, rhs: _, output} =>
                {
                    debug_calculate_values!((lhs),());

                    debug_assert_eq!(lhs.shape, output.shape);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r1_w1, &[
                        create_bind_group_entry(0, current_uniform_buffer!()),
                        bind_group_entry(1, *lhs),
                        bind_group_entry(2, *output)
                    ], name, 0);

                    do_kernel_operation!(MulScalar, i, 0);

                    single_workgroup(&mut compute_pass, lhs.size());

                    debug_calculate_values_result!((output),());
                },
                GradientOp::MulScalars{lhs, rhs, output} =>
                {
                    debug_calculate_values!((),(lhs, rhs));

                    self.memory.values[output.0] = self.memory.values[lhs.0] * self.memory.values[rhs.0];

                    debug_calculate_values_result!((),(output));
                },
                GradientOp::Add{lhs, rhs, output} =>
                {
                    debug_calculate_values!((lhs, rhs),());

                    debug_assert_eq!(lhs.shape, rhs.shape);
                    debug_assert_eq!(rhs.shape, output.shape);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r2_w1, &[
                        bind_group_entry(0, *lhs),
                        bind_group_entry(1, *rhs),
                        bind_group_entry(2, *output)
                    ], name, 0);

                    do_kernel_operation!(Add, i, 0);

                    single_workgroup(&mut compute_pass, lhs.size());

                    debug_calculate_values_result!((output),());
                },
                GradientOp::AddScalar{lhs, rhs: _, output} =>
                {
                    debug_calculate_values!((lhs),());

                    debug_assert_eq!(lhs.shape, output.shape);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r1_w1, &[
                        create_bind_group_entry(0, current_uniform_buffer!()),
                        bind_group_entry(1, *lhs),
                        bind_group_entry(2, *output)
                    ], name, 0);

                    do_kernel_operation!(AddScalar, i, 0);

                    single_workgroup(&mut compute_pass, lhs.size());

                    debug_calculate_values_result!((output),());
                },
                GradientOp::AddScalars{lhs, rhs, output} =>
                {
                    debug_calculate_values!((),(lhs, rhs));

                    self.memory.values[output.0] = self.memory.values[lhs.0] + self.memory.values[rhs.0];

                    debug_calculate_values_result!((),(output));
                },
                GradientOp::Sub{lhs, rhs, output} =>
                {
                    debug_calculate_values!((lhs, rhs),());

                    debug_assert_eq!(lhs.shape, rhs.shape);
                    debug_assert_eq!(rhs.shape, output.shape);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r2_w1, &[
                        bind_group_entry(0, *lhs),
                        bind_group_entry(1, *rhs),
                        bind_group_entry(2, *output)
                    ], name, 0);

                    do_kernel_operation!(Sub, i, 0);

                    single_workgroup(&mut compute_pass, lhs.size());

                    debug_calculate_values_result!((output),());
                },
                GradientOp::SubFromScalar{lhs: _, rhs, output} =>
                {
                    debug_calculate_values!((rhs),());

                    debug_assert_eq!(rhs.shape, output.shape);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r1_w1, &[
                        create_bind_group_entry(0, current_uniform_buffer!()),
                        bind_group_entry(1, *rhs),
                        bind_group_entry(2, *output)
                    ], name, 0);

                    do_kernel_operation!(SubFromScalar, i, 0);

                    single_workgroup(&mut compute_pass, rhs.size());

                    debug_calculate_values_result!((output),());
                },
                GradientOp::SumTensor{value, output} =>
                {
                    debug_calculate_values!((value),());

                    debug_assert_eq!(value.shape.batch_size, output.shape.batch_size);
                    debug_assert!(output.shape.is_batched_scalar());

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r1_w1, &[
                        bind_group_entry(0, *value),
                        bind_group_entry(1, *output)
                    ], name, 0);

                    do_kernel_operation!(SumTensor, i, 0);

                    exact_workgroup(&mut compute_pass, value.shape.batch_size);

                    debug_calculate_values_result!((output),());
                },
                GradientOp::MaxTensor{value, output} =>
                {
                    debug_calculate_values!((value),());

                    debug_assert_eq!(value.shape.batch_size, output.shape.batch_size);
                    debug_assert!(output.shape.is_batched_scalar());

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r1_w1, &[
                        bind_group_entry(0, *value),
                        bind_group_entry(1, *output)
                    ], name, 0);

                    do_kernel_operation!(MaxTensor, i, 0);

                    exact_workgroup(&mut compute_pass, value.shape.batch_size);

                    debug_calculate_values_result!((output),());
                },
                GradientOp::SumBatch{value, scalar: _, output} =>
                {
                    debug_calculate_values!((value),());

                    debug_assert_eq!(output.shape.batch_size, 1);

                    debug_assert_eq!(value.shape.rows, output.shape.rows);
                    debug_assert_eq!(value.shape.columns, output.shape.columns);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r1_w1, &[
                        create_bind_group_entry(0, current_uniform_buffer!()),
                        bind_group_entry(1, *value),
                        bind_group_entry(2, *output)
                    ], name, 0);

                    do_kernel_operation!(SumBatch, i, 0);

                    single_workgroup(&mut compute_pass, value.shape.single_size());

                    debug_calculate_values_result!((output),());
                },
                GradientOp::Dot{lhs, rhs, output} =>
                {
                    debug_calculate_values!((lhs, rhs),());

                    debug_assert_eq!(lhs.shape, rhs.shape);

                    debug_assert_eq!(lhs.shape.batch_size, output.shape.batch_size);

                    debug_assert!(output.shape.is_batched_scalar());

                    let scratch_buffer = {
                        let index: ScratchBufferIndex = self.raw_array_memory.scratch_buffers_locations[i][0];

                        &self.raw_array_memory.scratch_buffers[index.0]
                    };

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r2_w1, &[
                        bind_group_entry(0, *lhs),
                        bind_group_entry(1, *rhs),
                        create_bind_group_entry(2, scratch_buffer)
                    ], name, 0);

                    do_kernel_operation!(MulComponentwise, i, 0);

                    single_workgroup(&mut compute_pass, lhs.size());

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r1_w1, &[
                        create_bind_group_entry(0, scratch_buffer),
                        bind_group_entry(1, *output)
                    ], name, 1);

                    do_kernel_operation!(SumTensor, i, 1);

                    exact_workgroup(&mut compute_pass, output.shape.batch_size);

                    debug_calculate_values_result!((output),());
                },
                GradientOp::Fill{value, output} =>
                {
                    debug_calculate_values!((value),());

                    debug_assert_eq!(value.shape.batch_size, output.shape.batch_size);
                    debug_assert!(value.shape.is_batched_scalar());

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r1_w1, &[
                        bind_group_entry(0, *value),
                        bind_group_entry(1, *output)
                    ], name, 0);

                    do_kernel_operation!(Fill, i, 0);

                    single_workgroup(&mut compute_pass, output.size());

                    debug_calculate_values_result!((output),());
                },
                GradientOp::BatchReplicate{value, output} =>
                {
                    debug_calculate_values!((value),());

                    debug_assert_eq!(value.shape.batch_size, 1);

                    debug_assert_eq!(value.shape.rows, output.shape.rows);
                    debug_assert_eq!(value.shape.columns, output.shape.columns);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r1_w1, &[
                        bind_group_entry(0, *value),
                        bind_group_entry(1, *output)
                    ], name, 0);

                    do_kernel_operation!(BatchReplicate, i, 0);

                    single_workgroup(&mut compute_pass, output.size());

                    debug_calculate_values_result!((output),());
                },
                GradientOp::Dropout{value, probability, seed_index, output} =>
                {
                    debug_calculate_values!((value),());

                    debug_assert_eq!(value.shape, output.shape);

                    try_end_compute_pass(&mut compute_pass);

                    let states = dropout_states(
                        &self.raw_array_memory.scratch_buffers,
                        &self.raw_array_memory.scratch_buffers_locations,
                        &mut self.raw_array_memory.staging_belt,
                        &mut self.raw_array_memory.encoder,
                        self.memory.seeds[seed_index.0],
                        *probability,
                        i
                    );

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r2_w1, &[
                        bind_group_entry(0, *value),
                        create_bind_group_entry(1, states),
                        bind_group_entry(2, *output)
                    ], name, 0);

                    do_kernel_operation!(Dropout, i, 0);

                    single_workgroup(&mut compute_pass, output.size());

                    debug_calculate_values_result!((output),());
                },
                GradientOp::CapMagnitude{value, magnitude: _, output} =>
                {
                    debug_calculate_values!((value),());

                    debug_assert_eq!(value.shape, output.shape);

                    copy_tensor(wgpu_info!(), &self.memory, *value, *output);

                    let magnitude_buffer = {
                        let index: ScratchBufferIndex = self.raw_array_memory.scratch_buffers_locations[i][0];

                        &self.raw_array_memory.scratch_buffers[index.0]
                    };

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r1_w1, &[
                        bind_group_entry(0, *value),
                        create_bind_group_entry(1, magnitude_buffer)
                    ], name, 0);

                    do_kernel_operation!(Magnitude, i, 0);

                    exact_workgroup(&mut compute_pass, value.shape.batch_size);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r1_w1, &[
                        create_bind_group_entry(0, current_uniform_buffer!()),
                        create_bind_group_entry(1, magnitude_buffer),
                        bind_group_entry(2, *output)
                    ], name, 1);

                    do_kernel_operation!(CapMagnitude, i, 1);

                    single_workgroup(&mut compute_pass, output.size());

                    debug_calculate_values_result!((output),());
                },
                GradientOp::OptimizerSgd{gradient, output} =>
                {
                    debug_calculate_values!((gradient),());

                    debug_assert_eq!(gradient.shape, output.shape);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r1_w1, &[
                        create_bind_group_entry(0, optimizer_uniform_buffer!()),
                        bind_group_entry(1, *gradient),
                        bind_group_entry(2, *output)
                    ], name, 0);

                    do_kernel_operation!(Sgd, i, 0);

                    single_workgroup(&mut compute_pass, output.size());

                    debug_calculate_values_result!((),());
                },
                GradientOp::OptimizerPowerSign{gradient, m, output} =>
                {
                    debug_calculate_values!((gradient, m),());

                    debug_assert_eq!(gradient.shape, output.shape);
                    debug_assert_eq!(m.shape, output.shape);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.powersign, &[
                        create_bind_group_entry(0, optimizer_uniform_buffer!()),
                        bind_group_entry(1, *gradient),
                        bind_group_entry(2, *m),
                        bind_group_entry(3, *output)
                    ], name, 0);

                    do_kernel_operation!(PowerSign, i, 0);

                    single_workgroup(&mut compute_pass, output.size());

                    debug_calculate_values_result!((),());
                },
                GradientOp::OptimizerAdam{gradient, m, v, output} =>
                {
                    debug_calculate_values!((gradient, m, v),());

                    debug_assert!(t > 0);

                    debug_assert_eq!(gradient.shape, output.shape);
                    debug_assert_eq!(m.shape, output.shape);
                    debug_assert_eq!(v.shape, output.shape);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.adam, &[
                        create_bind_group_entry(0, optimizer_uniform_buffer!()),
                        bind_group_entry(1, *gradient),
                        bind_group_entry(2, *m),
                        bind_group_entry(3, *v),
                        bind_group_entry(4, *output)
                    ], name, 0);

                    do_kernel_operation!(Adam, i, 0);

                    single_workgroup(&mut compute_pass, output.size());

                    debug_calculate_values_result!((),());
                },
                GradientOp::OptimizerAdamW{gradient, m, v, output} =>
                {
                    debug_calculate_values!((gradient, m, v),());

                    debug_assert!(t > 0);

                    debug_assert_eq!(gradient.shape, output.shape);
                    debug_assert_eq!(m.shape, output.shape);
                    debug_assert_eq!(v.shape, output.shape);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.adamw, &[
                        create_bind_group_entry(0, optimizer_uniform_buffer!()),
                        bind_group_entry(1, *gradient),
                        bind_group_entry(2, *m),
                        bind_group_entry(3, *v),
                        bind_group_entry(4, *output)
                    ], name, 0);

                    do_kernel_operation!(AdamW, i, 0);

                    single_workgroup(&mut compute_pass, output.size());

                    debug_calculate_values_result!((),());
                },
                GradientOp::Pow{lhs, power: _, output} =>
                {
                    debug_calculate_values!((lhs),());

                    debug_assert_eq!(lhs.shape, output.shape);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r1_w1, &[
                        create_bind_group_entry(0, current_uniform_buffer!()),
                        bind_group_entry(1, *lhs),
                        bind_group_entry(2, *output)
                    ], name, 0);

                    do_kernel_operation!(Pow, i, 0);

                    single_workgroup(&mut compute_pass, lhs.size());

                    debug_calculate_values_result!((output),());
                },
                this_op@GradientOp::Tanh{value, output}
                | this_op@GradientOp::Sigmoid{value, output}
                | this_op@GradientOp::Relu{value, output}
                | this_op@GradientOp::LeakyRelu{value, output}
                | this_op@GradientOp::GaussianRelu{value, output} =>
                {
                    debug_calculate_values!((value),());

                    debug_assert_eq!(value.shape, output.shape);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r1_w1, &[
                        bind_group_entry(0, *value),
                        bind_group_entry(1, *output)
                    ], name, 0);

                    match this_op
                    {
                        GradientOp::Tanh{..} => do_kernel_operation!(Tanh, i, 0),
                        GradientOp::Sigmoid{..} => do_kernel_operation!(Sigmoid, i, 0),
                        GradientOp::Relu{..} => do_kernel_operation!(Relu, i, 0),
                        GradientOp::LeakyRelu{..} => do_kernel_operation!(LeakyRelu, i, 0),
                        GradientOp::GaussianRelu{..} => do_kernel_operation!(GaussianRelu, i, 0),
                        _ => unreachable!()
                    }

                    single_workgroup(&mut compute_pass, value.size());

                    debug_calculate_values_result!((output),());
                },
                this_op@GradientOp::TanhDiff{value, gradient, output}
                | this_op@GradientOp::SigmoidDiff{value, gradient, output}
                | this_op@GradientOp::ReluDiff{value, gradient, output}
                | this_op@GradientOp::LeakyReluDiff{value, gradient, output}
                | this_op@GradientOp::GaussianReluDiff{value, gradient, output} =>
                {
                    debug_calculate_values!((value, gradient),());

                    debug_assert_eq!(value.shape, output.shape);
                    debug_assert_eq!(gradient.shape, output.shape);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r2_w1, &[
                        bind_group_entry(0, *value),
                        bind_group_entry(1, *gradient),
                        bind_group_entry(2, *output)
                    ], name, 0);

                    match this_op
                    {
                        GradientOp::TanhDiff{..} => do_kernel_operation!(TanhDiff, i, 0),
                        GradientOp::SigmoidDiff{..} => do_kernel_operation!(SigmoidDiff, i, 0),
                        GradientOp::ReluDiff{..} => do_kernel_operation!(ReluDiff, i, 0),
                        GradientOp::LeakyReluDiff{..} => do_kernel_operation!(LeakyReluDiff, i, 0),
                        GradientOp::GaussianReluDiff{..} => do_kernel_operation!(GaussianReluDiff, i, 0),
                        _ => unreachable!()
                    }

                    single_workgroup(&mut compute_pass, value.size());

                    debug_calculate_values_result!((output),());
                },
                GradientOp::Softmax{values, softmaxed_output} =>
                {
                    debug_calculate_values!((values),());

                    debug_assert_eq!(values.shape, softmaxed_output.shape);

                    try_end_compute_pass(&mut compute_pass);

                    let max_buffer = {
                        let index: ScratchBufferIndex = self.raw_array_memory.scratch_buffers_locations[i][0];

                        &self.raw_array_memory.scratch_buffers[index.0]
                    };

                    copy_tensor(wgpu_info!(), &self.memory, *values, *softmaxed_output);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r1_w1, &[
                        bind_group_entry(0, *values),
                        create_bind_group_entry(1, max_buffer)
                    ], "SoftmaxMax", 0);

                    do_kernel_operation!(MaxTensor, i, 0);

                    exact_workgroup(&mut compute_pass, values.shape.batch_size);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r1_w1, &[
                        create_bind_group_entry(0, max_buffer),
                        bind_group_entry(1, *softmaxed_output)
                    ], "SoftmaxPartA", 1);

                    do_kernel_operation!(SoftmaxPartA, i, 1);

                    exact_workgroup(&mut compute_pass, values.shape.batch_size);

                    let sum_buffer = max_buffer;
                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r1_w1, &[
                        bind_group_entry(0, *softmaxed_output),
                        create_bind_group_entry(1, sum_buffer)
                    ], "SoftmaxSum", 2);

                    do_kernel_operation!(SumTensor, i, 2);

                    exact_workgroup(&mut compute_pass, values.shape.batch_size);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r1_w1, &[
                        create_bind_group_entry(0, sum_buffer),
                        bind_group_entry(1, *softmaxed_output)
                    ], "SoftmaxPartB", 3);

                    do_kernel_operation!(SoftmaxPartB, i, 3);

                    exact_workgroup(&mut compute_pass, values.shape.batch_size);

                    debug_calculate_values_result!((softmaxed_output),());
                },
                this_op@GradientOp::SoftmaxCrossEntropy{values, targets, softmaxed_output: _, output}
                | this_op@GradientOp::SoftmaxCrossEntropyNoSoftmaxed{values, targets, output} =>
                {
                    #[allow(unused_variables)]
                    match this_op
                    {
                        GradientOp::SoftmaxCrossEntropy{values, targets, softmaxed_output, ..} =>
                        {
                            debug_calculate_values!((values, targets),());

                            debug_assert_eq!(values.shape, softmaxed_output.shape);
                        },
                        GradientOp::SoftmaxCrossEntropyNoSoftmaxed{values, targets, ..} =>
                        {
                            debug_calculate_values!((values, targets),());
                        },
                        _ => unreachable!()
                    }

                    debug_assert_eq!(values.shape.batch_size, targets.shape.batch_size);
                    debug_assert_eq!(values.shape.batch_size, output.shape.batch_size);

                    debug_assert!(output.shape.is_batched_scalar());

                    debug_assert_eq!(targets.shape.rows, 1);

                    try_end_compute_pass(&mut compute_pass);

                    let softmaxed_output_buffer = match this_op
                    {
                        GradientOp::SoftmaxCrossEntropy{softmaxed_output, ..} =>
                        {
                            get_buffer(&self.memory, *softmaxed_output)
                        },
                        GradientOp::SoftmaxCrossEntropyNoSoftmaxed{..} =>
                        {
                            let index: ScratchBufferIndex = self.raw_array_memory.scratch_buffers_locations[i][2];

                            &self.raw_array_memory.scratch_buffers[index.0]
                        },
                        _ => unreachable!()
                    };

                    copy_equal_buffers(&mut self.raw_array_memory.encoder, get_buffer(&self.memory, *values), softmaxed_output_buffer);

                    let (max_buffer, z_buffer) = {
                        let indices = &self.raw_array_memory.scratch_buffers_locations[i];
                        let index_max: ScratchBufferIndex = indices[0];
                        let index_z: ScratchBufferIndex = indices[1];

                        (&self.raw_array_memory.scratch_buffers[index_max.0], &self.raw_array_memory.scratch_buffers[index_z.0])
                    };

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r1_w1, &[
                        bind_group_entry(0, *values),
                        create_bind_group_entry(1, max_buffer)
                    ], "SoftmaxCrossEntropyMax", 0);

                    do_kernel_operation!(MaxTensor, i, 0);

                    exact_workgroup(&mut compute_pass, values.shape.batch_size);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r2_w2, &[
                        bind_group_entry(0, *targets),
                        create_bind_group_entry(1, max_buffer),
                        create_bind_group_entry(2, softmaxed_output_buffer),
                        create_bind_group_entry(3, z_buffer)
                    ], "SoftmaxCrossEntropyPartA", 1);

                    do_kernel_operation!(SoftmaxCrossEntropyPartA, i, 1);

                    exact_workgroup(&mut compute_pass, values.shape.batch_size);

                    let sum_buffer = max_buffer;
                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r1_w1, &[
                        create_bind_group_entry(0, softmaxed_output_buffer),
                        create_bind_group_entry(1, sum_buffer)
                    ], "SoftmaxCrossEntropySum", 2);

                    do_kernel_operation!(SumTensor, i, 2);

                    exact_workgroup(&mut compute_pass, values.shape.batch_size);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r2_w2, &[
                        create_bind_group_entry(0, sum_buffer),
                        create_bind_group_entry(1, z_buffer),
                        create_bind_group_entry(2, softmaxed_output_buffer),
                        bind_group_entry(3, *output)
                    ], "SoftmaxCrossEntropyPartB", 3);

                    do_kernel_operation!(SoftmaxCrossEntropyPartB, i, 3);

                    exact_workgroup(&mut compute_pass, values.shape.batch_size);

                    #[allow(unused_variables)]
                    match this_op
                    {
                        GradientOp::SoftmaxCrossEntropy{softmaxed_output, output, ..} =>
                        {
                            debug_calculate_values_result!((softmaxed_output, output),());
                        },
                        GradientOp::SoftmaxCrossEntropyNoSoftmaxed{output, ..} =>
                        {
                            debug_calculate_values_result!((output),());
                        },
                        _ => unreachable!()
                    }
                },
                GradientOp::SoftmaxCrossEntropyDiff{softmaxed_values, gradient, targets, output} =>
                {
                    debug_calculate_values!((softmaxed_values, gradient, targets),());

                    debug_assert_eq!(softmaxed_values.shape, output.shape);

                    debug_assert_eq!(softmaxed_values.shape.batch_size, targets.shape.batch_size);
                    debug_assert_eq!(softmaxed_values.shape.batch_size, gradient.shape.batch_size);

                    debug_assert!(gradient.shape.is_batched_scalar());

                    debug_assert_eq!(targets.shape.rows, 1);

                    copy_tensor(wgpu_info!(), &self.memory, *softmaxed_values, *output);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.r2_w1, &[
                        bind_group_entry(0, *gradient),
                        bind_group_entry(1, *targets),
                        bind_group_entry(2, *output)
                    ], name, 0);

                    do_kernel_operation!(SoftmaxCrossEntropyDiff, i, 0);

                    exact_workgroup(&mut compute_pass, targets.shape.batch_size);

                    debug_calculate_values_result!((output),());
                },
                GradientOp::MatmulOneHotvAdd{lhs, rhs, added, output} =>
                {
                    debug_calculate_values!((lhs, rhs, added),());

                    debug_assert_eq!(lhs.shape.batch_size, 1);
                    debug_assert_eq!(added.shape.batch_size, 1);

                    debug_assert_eq!(rhs.shape.batch_size, output.shape.batch_size);

                    debug_assert_eq!(lhs.shape.rows, output.shape.rows);

                    debug_assert_eq!(added.shape.columns, 1);
                    debug_assert_eq!(output.shape.columns, 1);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r3_w1, &[
                        create_bind_group_entry(0, current_uniform_buffer!()),
                        bind_group_entry(1, *lhs),
                        bind_group_entry(2, *rhs),
                        bind_group_entry(3, *added),
                        bind_group_entry(4, *output)
                    ], name, 0);

                    do_kernel_operation!(MatmulOneHotvAddBatched, i, 0);

                    exact_workgroup(&mut compute_pass, output.shape.batch_size * lhs.shape.rows);

                    debug_calculate_values_result!((output),());
                },
                this_op@GradientOp::MatmulOneHotv{lhs, rhs, output}
                | this_op@GradientOp::MatmulOneHotvAddInplace{lhs, rhs, added: _, output} =>
                {
                    let is_batched = lhs.shape.batch_size != output.shape.batch_size;

                    if is_batched
                    {
                        debug_calculate_values!((lhs, rhs),());

                        debug_assert_eq!(rhs.shape.batch_size, output.shape.batch_size);

                        debug_assert_eq!(lhs.shape.rows, output.shape.rows);

                        debug_assert_eq!(lhs.shape.batch_size, 1);
                        debug_assert_eq!(output.shape.columns, 1);

                        try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r2_w1, &[
                            create_bind_group_entry(0, current_uniform_buffer!()),
                            bind_group_entry(1, *lhs),
                            bind_group_entry(2, *rhs),
                            bind_group_entry(3, *output)
                        ], name, 0);

                        let GradientOp::MatmulOneHotv{lhs, rhs: _, output: _} = this_op else {
                            unreachable!()
                        };

                        do_kernel_operation!(MatmulOneHotvBatched, i, 0);

                        exact_workgroup(&mut compute_pass, output.shape.batch_size * lhs.shape.rows);
                    } else
                    {
                        debug_assert_eq!(lhs.shape.batch_size, rhs.shape.batch_size);
                        debug_assert_eq!(lhs.shape.batch_size, output.shape.batch_size);

                        debug_assert_eq!(lhs.shape.rows, output.shape.rows);

                        debug_assert_eq!(output.shape.columns, 1);

                        try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r2_w1, &[
                            create_bind_group_entry(0, current_uniform_buffer!()),
                            bind_group_entry(1, *lhs),
                            bind_group_entry(2, *rhs),
                            bind_group_entry(3, *output)
                        ], name, 0);

                        #[allow(unused_variables)]
                        match this_op
                        {
                            GradientOp::MatmulOneHotv{lhs, rhs, output: _} =>
                            {
                                debug_calculate_values!((lhs, rhs),());

                                do_kernel_operation!(MatmulOneHotv, i, 0);
                            },
                            GradientOp::MatmulOneHotvAddInplace{lhs, rhs, added, output} =>
                            {
                                debug_calculate_values!((lhs, rhs, added),());

                                debug_assert_eq!(added, output);

                                do_kernel_operation!(MatmulOneHotvAddInplace, i, 0);
                            },
                            _ => unreachable!()
                        }

                        exact_workgroup(&mut compute_pass, lhs.shape.batch_size * lhs.shape.rows);
                    }

                    debug_calculate_values_result!((output),());
                },
                GradientOp::MatmulvAdd{lhs, rhs, added, output} =>
                {
                    debug_calculate_values!((lhs, rhs, added),());

                    debug_assert_eq!(lhs.shape.batch_size, 1);

                    debug_assert_eq!(rhs.shape.batch_size, output.shape.batch_size);
                    debug_assert_eq!(lhs.shape.rows, output.shape.rows);

                    debug_assert_eq!(added.shape.columns, 1);
                    debug_assert_eq!(output.shape.columns, 1);

                    debug_assert_eq!(added.shape.rows, output.shape.rows);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r3_w1, &[
                        create_bind_group_entry(0, current_uniform_buffer!()),
                        bind_group_entry(1, *lhs),
                        bind_group_entry(2, *rhs),
                        bind_group_entry(3, *added),
                        bind_group_entry(4, *output)
                    ], name, 0);

                    if added.shape.batch_size != 1
                    {
                        do_kernel_operation!(MatmulvBatchedAdd, i, 0);
                    } else
                    {
                        do_kernel_operation!(MatmulvAddBatched, i, 0);
                    }

                    exact_workgroup(&mut compute_pass, output.shape.batch_size * lhs.shape.rows);

                    debug_calculate_values_result!((output),());
                },
                this_op@GradientOp::Matmulv{lhs, rhs, output}
                | this_op@GradientOp::MatmulvAddInplace{lhs, rhs, added: _, output} =>
                {
                    let is_batched = lhs.shape.batch_size != output.shape.batch_size;

                    if is_batched
                    {
                        debug_calculate_values!((lhs, rhs),());

                        debug_assert_eq!(lhs.shape.batch_size, 1);
                        debug_assert_eq!(rhs.shape.batch_size, output.shape.batch_size);

                        debug_assert_eq!(lhs.shape.columns, rhs.shape.rows);
                        debug_assert_eq!(lhs.shape.rows, output.shape.rows);

                        debug_assert_eq!(rhs.shape.columns, 1);
                        debug_assert_eq!(output.shape.columns, 1);

                        let GradientOp::Matmulv{lhs, rhs, output: _} = this_op else {
                            unreachable!()
                        };

                        try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r2_w1, &[
                            create_bind_group_entry(0, current_uniform_buffer!()),
                            bind_group_entry(1, *lhs),
                            bind_group_entry(2, *rhs),
                            bind_group_entry(3, *output)
                        ], name, 0);

                        do_kernel_operation!(MatmulvBatched, i, 0);

                        exact_workgroup(&mut compute_pass, output.shape.batch_size * lhs.shape.rows);
                    } else
                    {
                        debug_assert_eq!(lhs.shape.batch_size, rhs.shape.batch_size);
                        debug_assert_eq!(lhs.shape.batch_size, output.shape.batch_size);

                        debug_assert_eq!(lhs.shape.columns, rhs.shape.rows);
                        debug_assert_eq!(lhs.shape.rows, output.shape.rows);

                        debug_assert_eq!(rhs.shape.columns, 1);
                        debug_assert_eq!(output.shape.columns, 1);

                        try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r2_w1, &[
                            create_bind_group_entry(0, current_uniform_buffer!()),
                            bind_group_entry(1, *lhs),
                            bind_group_entry(2, *rhs),
                            bind_group_entry(3, *output)
                        ], name, 0);

                        #[allow(unused_variables)]
                        match this_op
                        {
                            GradientOp::Matmulv{lhs: _, rhs, output: _} =>
                            {
                                debug_calculate_values!((lhs, rhs),());

                                do_kernel_operation!(Matmulv, i, 0);
                            },
                            GradientOp::MatmulvAddInplace{lhs: _, rhs, added, output} =>
                            {
                                debug_calculate_values!((lhs, rhs, added),());

                                debug_assert_eq!(added, output);

                                do_kernel_operation!(MatmulvAddInplace, i, 0);
                            },
                            _ => unreachable!()
                        }

                        exact_workgroup(&mut compute_pass, lhs.shape.batch_size * lhs.shape.rows);
                    }

                    debug_calculate_values_result!((output),());
                },
                GradientOp::MatmulvTransposedAdd{lhs, rhs, added, output} =>
                {
                    debug_calculate_values!((lhs, rhs, added),());

                    debug_assert_eq!(lhs.shape.batch_size, 1);

                    debug_assert_eq!(lhs.shape.rows, rhs.shape.rows);
                    debug_assert_eq!(lhs.shape.columns, output.shape.rows);

                    debug_assert_eq!(rhs.shape.columns, 1);
                    debug_assert_eq!(added.shape.columns, 1);
                    debug_assert_eq!(output.shape.columns, 1);

                    debug_assert_eq!(output.shape.rows, added.shape.rows);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r3_w1, &[
                        create_bind_group_entry(0, current_uniform_buffer!()),
                        bind_group_entry(1, *lhs),
                        bind_group_entry(2, *rhs),
                        bind_group_entry(3, *added),
                        bind_group_entry(4, *output)
                    ], name, 0);

                    if added.shape.batch_size != 1
                    {
                        do_kernel_operation!(MatmulvTransposedBatchedAdd, i, 0);
                    } else
                    {
                        do_kernel_operation!(MatmulvTransposedAddBatched, i, 0);
                    }

                    exact_workgroup(&mut compute_pass, output.shape.batch_size * lhs.shape.columns);

                    debug_calculate_values_result!((output),());
                },
                this_op@GradientOp::MatmulvTransposed{lhs, rhs, output}
                | this_op@GradientOp::MatmulvTransposedAddInplace{lhs, rhs, added: _, output} =>
                {
                    let is_batched = lhs.shape.batch_size != output.shape.batch_size;

                    if is_batched
                    {
                        debug_calculate_values!((lhs, rhs),());

                        debug_assert_eq!(lhs.shape.batch_size, 1);
                        debug_assert_eq!(rhs.shape.batch_size, output.shape.batch_size);

                        debug_assert_eq!(lhs.shape.rows, rhs.shape.rows);
                        debug_assert_eq!(lhs.shape.columns, output.shape.rows);

                        debug_assert_eq!(rhs.shape.columns, 1);
                        debug_assert_eq!(output.shape.columns, 1);

                        let GradientOp::MatmulvTransposed{lhs, rhs, output: _} = this_op else {
                            unreachable!()
                        };

                        try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r2_w1, &[
                            create_bind_group_entry(0, current_uniform_buffer!()),
                            bind_group_entry(1, *lhs),
                            bind_group_entry(2, *rhs),
                            bind_group_entry(3, *output)
                        ], name, 0);

                        do_kernel_operation!(MatmulvTransposedBatched, i, 0);

                        exact_workgroup(&mut compute_pass, output.shape.batch_size * lhs.shape.columns);
                    } else
                    {
                        debug_assert_eq!(lhs.shape.batch_size, rhs.shape.batch_size);
                        debug_assert_eq!(lhs.shape.batch_size, output.shape.batch_size);

                        debug_assert_eq!(lhs.shape.rows, rhs.shape.rows);
                        debug_assert_eq!(lhs.shape.columns, output.shape.rows);

                        debug_assert_eq!(rhs.shape.columns, 1);
                        debug_assert_eq!(output.shape.columns, 1);

                        try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r2_w1, &[
                            create_bind_group_entry(0, current_uniform_buffer!()),
                            bind_group_entry(1, *lhs),
                            bind_group_entry(2, *rhs),
                            bind_group_entry(3, *output)
                        ], name, 0);

                        #[allow(unused_variables)]
                        match this_op
                        {
                            GradientOp::MatmulvTransposed{lhs: _, rhs, output: _} =>
                            {
                                debug_calculate_values!((lhs, rhs),());

                                do_kernel_operation!(MatmulvTransposed, i, 0);
                            },
                            GradientOp::MatmulvTransposedAddInplace{lhs: _, rhs, added, output} =>
                            {
                                debug_calculate_values!((lhs, rhs, added),());

                                debug_assert_eq!(added, output);

                                do_kernel_operation!(MatmulvTransposedAddInplace, i, 0);
                            },
                            _ => unreachable!()
                        }

                        exact_workgroup(&mut compute_pass, lhs.shape.batch_size * lhs.shape.columns);
                    }

                    debug_calculate_values_result!((output),());
                },
                GradientOp::OuterProductOneHotAdd{lhs, rhs, added, output} =>
                {
                    debug_calculate_values!((lhs, rhs, added),());

                    debug_assert_eq!(lhs.shape.batch_size, rhs.shape.batch_size);
                    debug_assert_eq!(lhs.shape.batch_size, added.shape.batch_size);
                    debug_assert_eq!(lhs.shape.batch_size, output.shape.batch_size);

                    debug_assert_eq!(lhs.shape.columns, 1);
                    debug_assert_eq!(rhs.shape.columns, 1);

                    debug_assert_eq!(lhs.shape.rows, output.shape.rows);

                    debug_assert_eq!(added.shape.rows, output.shape.rows);
                    debug_assert_eq!(added.shape.columns, output.shape.columns);

                    copy_tensor(wgpu_info!(), &self.memory, *added, *output);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r2_w1, &[
                        create_bind_group_entry(0, current_uniform_buffer!()),
                        bind_group_entry(1, *lhs),
                        bind_group_entry(2, *rhs),
                        bind_group_entry(3, *output)
                    ], name, 0);

                    do_kernel_operation!(OuterProductOneHotAddInplace, i, 0);

                    single_workgroup(&mut compute_pass, output.size());

                    debug_calculate_values_result!((output),());
                },
                this_op@GradientOp::OuterProductOneHot{lhs, rhs, output}
                | this_op@GradientOp::OuterProductOneHotAddInplace{lhs, rhs, added: _, output} =>
                {
                    debug_assert_eq!(lhs.shape.batch_size, rhs.shape.batch_size);
                    debug_assert_eq!(lhs.shape.batch_size, output.shape.batch_size);

                    debug_assert_eq!(lhs.shape.columns, 1);

                    debug_assert_eq!(lhs.shape.rows, output.shape.rows);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r2_w1, &[
                        create_bind_group_entry(0, current_uniform_buffer!()),
                        bind_group_entry(1, *lhs),
                        bind_group_entry(2, *rhs),
                        bind_group_entry(3, *output)
                    ], name, 0);

                    #[allow(unused_variables)]
                    match this_op
                    {
                        GradientOp::OuterProductOneHot{lhs, rhs, output: _} =>
                        {
                            debug_calculate_values!((lhs, rhs),());

                            try_end_compute_pass(&mut compute_pass);

                            self.raw_array_memory.encoder.as_mut().unwrap().clear_buffer(get_buffer(&self.memory, *output), 0, None);

                            do_kernel_operation!(OuterProductOneHot, i, 0);
                        },
                        GradientOp::OuterProductOneHotAddInplace{lhs, rhs, added, output} =>
                        {
                            debug_calculate_values!((lhs, rhs, added),());

                            debug_assert_eq!(added, output);

                            do_kernel_operation!(OuterProductOneHotAddInplace, i, 0);
                        },
                        _ => unreachable!()
                    }

                    single_workgroup(&mut compute_pass, lhs.size());

                    debug_calculate_values_result!((output),());
                },
                GradientOp::OuterProductAdd{lhs, rhs, added, output} =>
                {
                    debug_calculate_values!((lhs, rhs, added),());

                    debug_assert_eq!(lhs.shape.batch_size, rhs.shape.batch_size);
                    debug_assert_eq!(lhs.shape.batch_size, added.shape.batch_size);
                    debug_assert_eq!(lhs.shape.batch_size, output.shape.batch_size);

                    debug_assert_eq!(lhs.shape.columns, 1);
                    debug_assert_eq!(rhs.shape.columns, 1);

                    debug_assert_eq!(lhs.shape.rows, output.shape.rows);
                    debug_assert_eq!(rhs.shape.rows, output.shape.columns);

                    debug_assert_eq!(added.shape.rows, output.shape.rows);
                    debug_assert_eq!(added.shape.columns, output.shape.columns);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r3_w1, &[
                        create_bind_group_entry(0, current_uniform_buffer!()),
                        bind_group_entry(1, *lhs),
                        bind_group_entry(2, *rhs),
                        bind_group_entry(3, *added),
                        bind_group_entry(4, *output)
                    ], name, 0);

                    do_kernel_operation!(OuterProductAdd, i, 0);

                    single_workgroup(&mut compute_pass, output.size());

                    debug_calculate_values_result!((output),());
                },
                this_op@GradientOp::OuterProduct{lhs, rhs, output}
                | this_op@GradientOp::OuterProductAddInplace{lhs, rhs, added: _, output} =>
                {
                    debug_assert_eq!(lhs.shape.batch_size, rhs.shape.batch_size);
                    debug_assert_eq!(lhs.shape.batch_size, output.shape.batch_size);

                    debug_assert_eq!(lhs.shape.columns, 1);
                    debug_assert_eq!(rhs.shape.columns, 1);

                    debug_assert_eq!(lhs.shape.rows, output.shape.rows);
                    debug_assert_eq!(rhs.shape.rows, output.shape.columns);

                    try_create_bind_group!(&self.raw_array_memory.kernel_layouts.u_r2_w1, &[
                        create_bind_group_entry(0, current_uniform_buffer!()),
                        bind_group_entry(1, *lhs),
                        bind_group_entry(2, *rhs),
                        bind_group_entry(3, *output)
                    ], name, 0);

                    #[allow(unused_variables)]
                    match this_op
                    {
                        GradientOp::OuterProduct{lhs, rhs, output: _} =>
                        {
                            debug_calculate_values!((lhs, rhs),());

                            do_kernel_operation!(OuterProduct, i, 0);
                        },
                        GradientOp::OuterProductAddInplace{lhs, rhs, added, output} =>
                        {
                            debug_calculate_values!((lhs, rhs, added),());

                            debug_assert_eq!(added, output);

                            do_kernel_operation!(OuterProductAddInplace, i, 0);
                        },
                        _ => unreachable!()
                    }

                    single_workgroup(&mut compute_pass, output.size());

                    debug_calculate_values_result!((output),());
                }
            }

            i += 1;
        }

        drop(compute_pass);

        if cfg!(feature="dumpmemory")
        {
            self.memory.tensors_raw_data.iter().for_each(|raw_array|
            {
                copy_equal_buffers(&mut self.raw_array_memory.encoder, &raw_array.buffer, raw_array.output_buffer.as_ref().expect("must exist"));
            });
        } else
        {
            self.memory.store_tensors_check.iter().map(|store_tensor|
            {
                let StoreCheckKey::Resolved(store_tensor) = store_tensor else {
                    panic!("{store_tensor:?} must be resolved");
                };

                *store_tensor
            }).for_each(|store_tensor: TensorIndex|
            {
                let data_pointer = self.memory.tensors[store_tensor.0];

                let raw_array = &self.memory.tensors_raw_data[data_pointer.raw_index.0];
                copy_equal_buffers(&mut self.raw_array_memory.encoder, &raw_array.buffer, raw_array.output_buffer.as_ref().expect("must exist"));
            });
        }

        self.raw_array_memory.staging_belt.finish_and_recall_on_submit(self.raw_array_memory.encoder.as_mut().unwrap());

        self.raw_array_memory.map_on_submit_buffers.retain_mut(|AsyncBufferReader{buffer, index: _index, callback}|
        {
            if let Some(callback) = callback.take()
            {
                #[cfg(debug_assertions)]
                {
                    self.memory.verify_raw_ptr_use_index(*_index);
                }

                let callback_buffer = SendBuffer(buffer.clone());
                let callback = move |result| callback(get_mapped_data(callback_buffer, result));

                self.raw_array_memory.encoder.as_mut().unwrap().map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., callback);

                true
            } else
            {
                self.raw_array_memory.device.poll(wgpu::PollType::Wait{
                    submission_index: Some(self.raw_array_memory.current_in_flight_queue.clone().unwrap()),
                    timeout: None
                }).unwrap();

                false
            }
        });

        self.raw_array_memory.current_in_flight_queue = Some(self.raw_array_memory.queue.submit(
            [self.raw_array_memory.encoder.take().unwrap().finish()]
        ));

        #[cfg(feature="timedebug")]
        {
            self.raw_array_memory.ensure_encoder_exists();

            let query_buffer = self.raw_array_memory.device.create_buffer(&wgpu::BufferDescriptor{
                label: Some("query_buffer"),
                size: max_queries as u64 * wgpu::QUERY_SIZE as u64,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false
            });

            let query_buffer_output = self.raw_array_memory.device.create_buffer(&wgpu::BufferDescriptor{
                label: Some("query_buffer_output"),
                size: max_queries as u64 * wgpu::QUERY_SIZE as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false
            });

            let timings: Vec<Box<[u64]>> = query_sets.into_iter().map(|query_set|
            {
                self.raw_array_memory.ensure_encoder_exists();

                self.raw_array_memory.encoder.as_mut().unwrap().resolve_query_set(&query_set, 0..max_queries, &query_buffer, 0);
                copy_equal_buffers(&mut self.raw_array_memory.encoder, &query_buffer, &query_buffer_output);

                self.raw_array_memory.staging_belt.finish_and_recall_on_submit(self.raw_array_memory.encoder.as_mut().unwrap());

                self.raw_array_memory.queue.submit([self.raw_array_memory.encoder.take().unwrap().finish()]);

                let device = &self.raw_array_memory.device;

                let buffer = get_buffer_blocking(device, &query_buffer_output);

                buffer
            }).collect();

            let timestamp_period = self.raw_array_memory.queue.get_timestamp_period();

            struct Timing
            {
                operation_index: usize,
                time: f64
            }

            let name_timings: Vec<_> = timestamps.into_iter().map(|(name, timestamps)|
            {
                let elapsed_timings: Vec<Timing> = timestamps.into_iter().map(|(start, end)|
                {
                    let get_query = |query_index: QueryIndex|
                    {
                        timings[query_index.set][query_index.index as usize]
                    };

                    let ticks = get_query(end.unwrap()) - get_query(start);

                    let time = ticks as f64 * timestamp_period as f64;

                    Timing{time, operation_index: start.operation_index}
                }).collect();

                (name, elapsed_timings)
            }).collect();

            {
                let mut total = 0.0;
                let mut times = vec![0.0; self.raw_operations.len()];

                name_timings.iter().for_each(|(_name, ts)|
                {
                    ts.iter().for_each(|x|
                    {
                        total += x.time;
                        times[x.operation_index] += x.time;
                    });
                });

                self.raw_operations.iter().zip(times).for_each(|(op, time)|
                {
                    let percent = (time / total) * 100.0;
                    let op = NotationGradientOp(op.clone().map(|t|
                    {
                        DebugStringRaw(self.memory.format_tensor_raw_ptr(t))
                    }, |v|
                    {
                        DebugStringRaw(self.memory.format_variable(v))
                    }, convert::identity, convert::identity, convert::identity));

                    eprintln!("{percent:.2}% {op:?}");
                });
            }

            let (mut totals, mut averages): (Vec<(&'static str, f64)>, Vec<(&'static str, f64)>) = name_timings.into_iter().map(|(name, times)|
            {
                let times_count = times.len();

                let total_ns = times.into_iter().map(|x| x.time).sum::<f64>();

                let average = (total_ns / times_count as f64) * 0.001;
                let total = total_ns * 0.001;

                ((name, total), (name, average))
            }).unzip();

            eprintln!("\nlongest totals:");

            totals.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Less));
            totals.into_iter().for_each(|(name, total)|
            {
                eprintln!("{name}: {total:.1}μs total");
            });

            eprintln!("\nlongest averages:");

            averages.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Less));
            averages.into_iter().for_each(|(name, average)|
            {
                eprintln!("{name}: {average:.1}μs on average");
            });

            // eprintln!("{:#?}", self.raw_array_memory.device.get_internal_counters());

            // eprintln!("{:#?}", self.raw_array_memory.device.generate_allocator_report());
        }

        if cfg!(feature="dumpmemory")
        {
            self.memory.tensors.iter().enumerate().for_each(|(tensor_index, tensor_raw_ptr)|
            {
                let tensor_index = TensorIndex(tensor_index);

                let shape = if let Some(tensor_ptr) = self.memory.memory_to_ptr(tensor_index)
                {
                    self.memory.tensor_shape(tensor_ptr)
                } else
                {
                    TensorShape{rows: tensor_raw_ptr.size, columns: 1, batch_size: 1}
                };

                let tensor = self.memory.get_tensor_blocking_unchecked(&self.raw_array_memory, ShapedTensorIndex{index: tensor_index, shape});

                eprintln!("{}: {tensor:?}", self.memory.format_tensor_index(tensor_index));
            });

            self.memory.one_hot_buffers.iter().enumerate().for_each(|(one_hot_index, tensor_raw_ptr)|
            {
                let one_hot_index = OneHotIndex(one_hot_index);

                let Some(tensor_raw_ptr) = tensor_raw_ptr else {
                    return;
                };

                let (values, _): (Box<[u32]>, _) = self.memory.get_tensor_blocking_ptr(&self.raw_array_memory, *tensor_raw_ptr).unwrap();

                eprintln!("{}: {values:?}", self.memory.format_variable(one_hot_index));
            });
        }

        if is_last_step || cfg!(any(feature="dumpmemory", feature="printcalculations"))
        {
            self.block_until_finished();
        }
    }

    pub fn finish(&mut self)
    {
        debug_assert_eq!(self.state, RecorderState::Recording);

        self.gradient_operations = Vec::new();

        fn handle_op(
            target: &mut Vec<StandardGradientOp>,
            phi_other_selectors_values: &mut Vec<PhiOtherSelectorValue>,
            phi_other_selectors_recording: &mut [PhiOtherSelectorRecording],
            loops: &mut [LoopInfo],
            op: &Op
        )
        {
            let new_op = match op
            {
                Op::CopyScalar{src, dst} =>
                {
                    GradientOp::CopyScalar{src: src.as_value(), dst: dst.as_value()}
                },
                Op::Copy{src, dst} =>
                {
                    GradientOp::Copy{src: src.as_value(), dst: dst.as_value()}
                },
                Op::ZeroTensor(dst) =>
                {
                    GradientOp::ZeroTensor(dst.as_value())
                },
                Op::Fill{src, dst} =>
                {
                    GradientOp::Fill{value: src.as_value(), output: dst.as_value()}
                },
                Op::BatchReplicate{src, dst} =>
                {
                    GradientOp::BatchReplicate{value: src.as_value(), output: dst.as_value()}
                },
                Op::Dropout{value, probability, seed_index, output} =>
                {
                    GradientOp::Dropout{value: value.as_value(), probability: *probability, seed_index: *seed_index, output: output.as_value()}
                },
                Op::AddScalar{lhs, rhs, output} =>
                {
                    GradientOp::AddScalar{lhs: lhs.as_value(), rhs: *rhs, output: output.as_value()}
                },
                Op::AddScalars{lhs, rhs, output} =>
                {
                    GradientOp::AddScalars{lhs: lhs.as_value(), rhs: rhs.as_value(), output: output.as_value()}
                },
                Op::Add{lhs, rhs, output} =>
                {
                    GradientOp::Add{lhs: lhs.as_value(), rhs: rhs.as_value(), output: output.as_value()}
                },
                Op::Sub{lhs, rhs, output} =>
                {
                    GradientOp::Sub{lhs: lhs.as_value(), rhs: rhs.as_value(), output: output.as_value()}
                },
                Op::SubFromScalar{lhs, rhs, output} =>
                {
                    GradientOp::SubFromScalar{lhs: *lhs, rhs: rhs.as_value(), output: output.as_value()}
                },
                Op::MulScalar{lhs, rhs, output} =>
                {
                    GradientOp::MulScalar{lhs: lhs.as_value(), rhs: *rhs, output: output.as_value()}
                },
                Op::MulScalars{lhs, rhs, output} =>
                {
                    GradientOp::MulScalars{lhs: lhs.as_value(), rhs: rhs.as_value(), output: output.as_value()}
                },
                Op::MulComponentwise{lhs, rhs, output} =>
                {
                    GradientOp::MulComponentwise{lhs: lhs.as_value(), rhs: rhs.as_value(), output: output.as_value()}
                },
                Op::SumTensor{value, output} =>
                {
                    GradientOp::SumTensor{value: value.as_value(), output: output.as_value()}
                },
                Op::MaxTensor{value, output} =>
                {
                    GradientOp::MaxTensor{value: value.as_value(), output: output.as_value()}
                },
                Op::Dot{lhs, rhs, output} =>
                {
                    GradientOp::Dot{lhs: lhs.as_value(), rhs: rhs.as_value(), output: output.as_value()}
                },
                Op::Pow{lhs, power, output} =>
                {
                    GradientOp::Pow{lhs: lhs.as_value(), power: *power as u32, output: output.as_value()}
                },
                Op::Sigmoid{value, output} =>
                {
                    GradientOp::Sigmoid{value: value.as_value(), output: output.as_value()}
                },
                Op::Tanh{value, output} =>
                {
                    GradientOp::Tanh{value: value.as_value(), output: output.as_value()}
                },
                Op::Relu{value, output} =>
                {
                    GradientOp::Relu{value: value.as_value(), output: output.as_value()}
                },
                Op::LeakyRelu{value, output} =>
                {
                    GradientOp::LeakyRelu{value: value.as_value(), output: output.as_value()}
                },
                Op::GaussianRelu{value, output} =>
                {
                    GradientOp::GaussianRelu{value: value.as_value(), output: output.as_value()}
                },
                Op::SoftmaxCrossEntropy{values, targets, softmaxed_output, output} =>
                {
                    GradientOp::SoftmaxCrossEntropy{
                        values: values.as_value(),
                        targets: targets.clone(),
                        softmaxed_output: softmaxed_output.as_value(),
                        output: output.as_value()
                    }
                },
                Op::Matmulv{lhs, rhs, output} =>
                {
                    GradientOp::Matmulv{lhs: lhs.as_value(), rhs: rhs.as_value(), output: output.as_value()}
                },
                Op::MatmulvAdd{lhs, rhs, added, output} =>
                {
                    GradientOp::MatmulvAdd{lhs: lhs.as_value(), rhs: rhs.as_value(), added: added.as_value(), output: output.as_value()}
                },
                Op::MatmulOneHotv{lhs, rhs, output} =>
                {
                    GradientOp::MatmulOneHotv{lhs: lhs.as_value(), rhs: *rhs, output: output.as_value()}
                },
                Op::MatmulOneHotvAdd{lhs, rhs, added, output} =>
                {
                    GradientOp::MatmulOneHotvAdd{lhs: lhs.as_value(), rhs: *rhs, added: added.as_value(), output: output.as_value()}
                },
                Op::OuterProduct{lhs, rhs, output} =>
                {
                    GradientOp::OuterProduct{lhs: lhs.as_value(), rhs: rhs.as_value(), output: output.as_value()}
                },
                Op::OuterProductOneHot{lhs, rhs, output} =>
                {
                    GradientOp::OuterProductOneHot{lhs: lhs.as_value(), rhs: *rhs, output: output.as_value()}
                },
                Op::SetOtherSelector(index) =>
                {
                    GradientOp::SetOtherSelector(phi_other_selectors_recording[index.0].value_index.unwrap())
                },
                Op::GetOtherSelectorValue{index, ..}
                | Op::GetOtherSelectorTensor{index, ..} =>
                {
                    let this_selector = &mut phi_other_selectors_recording[index.0];

                    let value_index = this_selector.value_index.expect("must be initialized");

                    let first = this_selector.first.as_value();
                    let other = this_selector.other.expect("must be initialized").as_value();

                    match op
                    {
                        Op::GetOtherSelectorValue{output, ..} =>
                        {
                            GradientOp::GetOtherSelectorValue{
                                info: value_index,
                                first: first.into_value(),
                                other: other.into_value(),
                                output: output.as_value()
                            }
                        },
                        Op::GetOtherSelectorTensor{output, ..} =>
                        {
                            GradientOp::GetOtherSelectorTensor{
                                info: value_index,
                                first: first.into_tensor(),
                                other: other.into_tensor(),
                                output: output.as_value()
                            }
                        },
                        _ => unreachable!()
                    }
                },
                Op::Loop{index, inputs, ops} =>
                {
                    target.push(GradientOp::Jump(JumpInfo::JumpTo{inputs: inputs.clone(), index: *index}));

                    ops.iter().for_each(|op|
                    {
                        if let Op::SetOtherSelector(phi_selector_index) = op
                        {
                            let this_selector = &mut phi_other_selectors_recording[phi_selector_index.0];

                            let new_index = PhiOtherSelectorIndex(phi_other_selectors_values.len());
                            phi_other_selectors_values.push(PhiOtherSelectorValue{
                                loop_index: *index,
                                is_set: false
                            });

                            this_selector.value_index = Some(new_index);
                        }
                    });

                    ops.iter().for_each(|inner_op|
                    {
                        handle_op(
                            target,
                            phi_other_selectors_values,
                            phi_other_selectors_recording,
                            loops,
                            inner_op
                        );

                        inner_op.for_outputs(|output|
                        {
                            let output = output.as_value();

                            loops[index.0].defined_values.push(output);

                            let stack_op = match output
                            {
                                DiffValue::Value(value) => GradientOp::PushStackValue{loop_index: *index, value},
                                DiffValue::Tensor(tensor) => GradientOp::PushStackTensor{loop_index: *index, tensor},
                                DiffValue::OneHot(_) => unimplemented!()
                            };

                            target.push(stack_op);
                        });
                    });

                    target.push(GradientOp::Jump(JumpInfo::JumpFrom(*index)));

                    return;
                }
            };

            target.push(new_op);
        }

        self.recording_operations.iter().for_each(|op|
        {
            handle_op(
                &mut self.gradient_operations,
                &mut self.memory.phi_other_selectors_values,
                &mut self.phi_other_selectors_recording,
                &mut self.loops,
                op
            )
        });

        self.gradient_operations.push(GradientOp::FeedforwardEndMarker);

        self.state = RecorderState::AwaitingGradient;
    }

    fn is_ptr_output(&self, ptr: TensorPtr) -> bool
    {
        self.memory.live_ranges.outputs.contains(&DiffValue::Tensor(ptr))
    }

    fn skip_last_selectors(&mut self)
    {
        let mut inside_loop: Option<LoopIndex> = None;

        let mut values_of_interest: Vec<(PhiOtherSelectorIndex, DiffValue)> = Vec::new();

        #[derive(Debug, PartialEq, Eq)]
        enum OpAction
        {
            SkipOnLast(LoopIndex, GradientOperationIndex),
            Remove(GradientOperationIndex)
        }

        impl OpAction
        {
            fn operation_index(&self) -> GradientOperationIndex
            {
                match *self
                {
                    OpAction::SkipOnLast(_, op_index) => op_index,
                    OpAction::Remove(op_index) => op_index
                }
            }
        }

        let mut op_actions: Vec<OpAction> = Vec::new();

        let is_index_action = |op_actions: &[OpAction], index: GradientOperationIndex| -> bool
        {
            op_actions.iter().any(|x| x.operation_index() == index)
        };

        loop
        {
            let handled_amount = op_actions.len() + values_of_interest.len();

            let mut selector_other_handled = false;

            let mut i = 0;
            while i < self.gradient_operations.len()
            {
                set_inside_loop_context(&mut inside_loop, &self.gradient_operations[i]);

                let check_info: Option<(PhiOtherSelectorIndex, DiffValue)> = match self.gradient_operations[i]
                {
                    GradientOp::GetOtherSelectorTensor{info: index, other, ..} => Some((index, other.into())),
                    GradientOp::GetOtherSelectorValue{info: index, other, ..} => Some((index, other.into())),
                    _ => None
                };

                let check_info: Option<(PhiOtherSelectorIndex, DiffValue)> = if let (Some(check_info), false) = (check_info, selector_other_handled)
                {
                    selector_other_handled = true;

                    Some(check_info)
                } else
                {
                    let op = &self.gradient_operations[i];

                    selector_other_handled = false;

                    let mut handle_this = None;
                    op.for_outputs(|output|
                    {
                        if let Some(x) = values_of_interest.iter().find(|x| x.1 == output)
                        {
                            handle_this = Some(*x);
                        }
                    });

                    handle_this
                };

                let proceed_index = |i: &mut usize|
                {
                    if !selector_other_handled { *i += 1 }
                };

                let (selector_index, selector_other) = if let Some(x) = check_info
                {
                    x
                } else
                {
                    proceed_index(&mut i);
                    continue;
                };

                let is_selector_set_on_first = self.gradient_operations.iter().any(|gradient_op|
                {
                    if let GradientOp::SetOtherSelector(_) = gradient_op { true } else { false }
                });

                if !is_selector_set_on_first
                {
                    proceed_index(&mut i);
                    continue;
                }

                let mut skip_this = false;

                {
                    let is_already_handled = is_index_action(&op_actions, GradientOperationIndex(i));
                    let is_an_output = self.memory.get_live_range(selector_other).unwrap().end == Some(i32::MAX);

                    if is_already_handled || is_an_output
                    {
                        proceed_index(&mut i);
                        continue;
                    }
                }

                let mut was_used = false;
                let mut was_defined: Option<GradientOperationIndex> = None;

                for j in 0..self.gradient_operations.len()
                {
                    if is_index_action(&op_actions, GradientOperationIndex(j))
                    {
                        continue;
                    }

                    let op = &self.gradient_operations[j];

                    if was_defined.is_none()
                    {
                        match op
                        {
                            GradientOp::OtherSelectorValueGradient{other, ..}
                            | GradientOp::PushStackValue{value: other, ..} if DiffValue::Value(*other) == selector_other =>
                            {
                                skip_this = true
                            },
                            GradientOp::OtherSelectorTensorGradient{other, ..}
                            | GradientOp::IfSetTensor{dst: other, ..}
                            | GradientOp::PushStackTensor{tensor: other, ..} if DiffValue::Tensor(*other) == selector_other =>
                            {
                                skip_this = true
                            },
                            _ => ()
                        }

                        if skip_this { break; }

                        op.for_outputs(|output| if output == selector_other { was_defined = Some(GradientOperationIndex(j)) });
                    }

                    if j < i && was_defined.is_some()
                    {
                        skip_this = true;
                        break;
                    }

                    if was_defined.is_some()
                    {
                        was_used |= self.gradient_operations[j].is_any_arg(|x| x == selector_other);
                    }

                    if was_used { break; }
                }

                if skip_this
                {
                    proceed_index(&mut i);
                    continue;
                }

                let loop_index = self.memory.loop_of_selector(selector_index);

                if !was_used && inside_loop == Some(loop_index)
                {
                    if let Some(defined_index) = was_defined
                    {
                        let mut outputs_count = 0;
                        self.gradient_operations[defined_index.0].for_outputs(|_| outputs_count += 1);

                        if outputs_count == 1
                        {
                            self.gradient_operations[defined_index.0].for_args(|arg|
                            {
                                values_of_interest.push((selector_index, arg));
                            });

                            op_actions.push(OpAction::SkipOnLast(loop_index, defined_index));
                        }
                    }
                }

                proceed_index(&mut i);
            }

            if handled_amount == (op_actions.len() + values_of_interest.len())
            {
                break;
            }

            for i in 0..self.gradient_operations.len()
            {
                let (selector_index, output): (PhiOtherSelectorIndex, DiffValue) = match self.gradient_operations[i]
                {
                    GradientOp::GetOtherSelectorTensor{info: index, output, ..} => (index, output.into()),
                    GradientOp::GetOtherSelectorValue{info: index, output, ..} => (index, output.into()),
                    _ => continue
                };

                let loop_index = self.memory.loop_of_selector(selector_index);

                let this_op_action_index = op_actions.iter().position(|x| *x == OpAction::SkipOnLast(loop_index, GradientOperationIndex(i)));

                let this_op_action_index = if let Some(x) = this_op_action_index
                {
                    x
                } else
                {
                    continue;
                };

                let mut was_used = false;

                for j in 0..self.gradient_operations.len()
                {
                    if op_actions.iter().any(|op_action|
                    {
                        *op_action == OpAction::Remove(GradientOperationIndex(i))
                    })
                    {
                        continue;
                    }

                    was_used = self.gradient_operations[j].is_any_arg(|x| x == output);

                    if was_used
                    {
                        break;
                    }
                }

                if was_used
                {
                    continue;
                }

                op_actions[this_op_action_index] = OpAction::Remove(GradientOperationIndex(i));
            }

            let mut removed_outputs = HashSet::new();

            loop
            {
                let start_removed = removed_outputs.len();

                op_actions.iter().filter_map(|x|
                {
                    if let OpAction::Remove(index) = x
                    {
                        Some(index)
                    } else
                    {
                        None
                    }
                }).for_each(|operation_index|
                {
                    self.gradient_operations[operation_index.0].for_outputs(|output| { removed_outputs.insert(output); });
                });

                if start_removed == removed_outputs.len()
                {
                    break;
                }

                self.gradient_operations.iter().enumerate().for_each(|(operation_index, op)|
                {
                    let operation_index = GradientOperationIndex(operation_index);

                    let any_args_removed = op.is_any_arg(|x| removed_outputs.contains(&x));

                    if any_args_removed
                    {
                        if let Some(action_index) = op_actions.iter().position(|x| x.operation_index() == operation_index)
                        {
                            op_actions.remove(action_index);
                        }

                        op_actions.push(OpAction::Remove(operation_index));
                    }
                });
            }
        }

        op_actions.into_iter().for_each(|op_action|
        {
            match op_action
            {
                OpAction::SkipOnLast(loop_index, defined_index) =>
                {
                    let op = Box::new(self.gradient_operations[defined_index.0].clone());
                    self.gradient_operations[defined_index.0] = GradientOp::JumpIf(JumpCondition::IfLast, JumpInfo::JumpOverNext(loop_index, op));
                },
                OpAction::Remove(defined_index) =>
                {
                    self.gradient_operations[defined_index.0] = GradientOp::None;
                }
            }
        });
    }

    fn recalculate_stack_used_values(&mut self)
    {
        let mut inside_loop: Option<LoopIndex> = None;

        let mut confirmed_used = vec![HashSet::new(); self.loops.len()];

        for i in 0..self.gradient_operations.len()
        {
            let gradient_op = &self.gradient_operations[i];

            set_inside_loop_context(&mut inside_loop, gradient_op);

            if let Some(inside_loop) = inside_loop
            {
                gradient_op.for_args(|arg|
                {
                    confirmed_used[inside_loop.0].insert(arg);
                });
            }
        }

        for loop_index in (0..self.loops.len()).rev()
        {
            let loop_info = &mut self.loops[loop_index];

            if loop_info.gradient_of_loop.is_some()
            {
                loop_info.used_values.retain(|x|
                {
                    let target_value = loop_info.expected_pairs.iter().find(|y|
                    {
                        y.0 == *x
                    }).map(|x| &x.1).unwrap_or(x);

                    confirmed_used[loop_index].contains(target_value)
                });
            } else if let Some(loops_gradient_index) = loop_info.loops_gradient
            {
                let gradient_used_values = self.loops[loops_gradient_index.0].used_values.clone();

                self.loops[loop_index].used_values.retain(|x|
                {
                    gradient_used_values.contains(x)
                });
            }
        }
    }

    fn remove_unused_pushes(&mut self)
    {
        self.recalculate_stack_used_values();

        self.gradient_operations.retain(|op|
        {
            let is_stack_used = |loop_index: LoopIndex, value: DiffValue|
            {
                self.loops[loop_index.0].used_values.contains(&value)
            };

            match op
            {
                GradientOp::PushStackValue{loop_index, value} => is_stack_used(*loop_index, (*value).into()),
                GradientOp::PushStackTensor{loop_index, tensor} => is_stack_used(*loop_index, (*tensor).into()),
                _ => true
            }
        });
    }

    fn copy_coalesce(&mut self)
    {
        let mut i = 0;
        while i < self.gradient_operations.len()
        {
            if let GradientOp::Copy{src, dst} = self.gradient_operations[i]
            {
                let dst_is_output = self.is_ptr_output(dst);

                if !dst_is_output
                {
                    let mut overlaps_args = false;

                    for (_, check_op) in self.gradient_operations.iter().enumerate().filter(|(x_index, _)| *x_index != i)
                    {
                        let mut any_is_src = false;
                        let mut any_is_dst = false;

                        let mut f = |v|
                        {
                            if v == src { any_is_src = true }
                            if v == dst { any_is_dst = true }
                        };

                        check_op.for_args(|arg| if let DiffValue::Tensor(t_arg) = arg { f(t_arg) });
                        check_op.for_outputs(|out| if let DiffValue::Tensor(t_out) = out { f(t_out) });

                        overlaps_args = any_is_src && any_is_dst;

                        if overlaps_args
                        {
                            break;
                        }
                    }

                    if !overlaps_args
                    {
                        for check_index in 0..self.gradient_operations.len()
                        {
                            if check_index != i
                            {
                                self.replace_op_args(check_index, dst.into(), src.into());
                            }
                        }

                        self.gradient_operations.remove(i);

                        continue;
                    }
                }
            }

            i += 1;
        }
    }

    pub fn allow_after_coalesce_use(&mut self, value: TensorPtr)
    {
        self.memory.allow_after_coalesce_use(value)
    }

    pub fn force_same_memory(&mut self, before: TensorPtr, after: TensorPtr)
    {
        self.memory.force_same_memory(before, after)
    }

    fn combine_sequential_operations(&mut self) -> bool
    {
        self.memory.live_ranges.calculate(&self.gradient_operations, &self.loops, &self.memory.variable_names);

        let mut any_replaced = false;

        let used_once: Vec<_> = self.used_once_values().collect();
        used_once.into_iter().for_each(|(start, end, _value)|
        {
            let new_op = match (self.gradient_operations[start].clone(), self.gradient_operations[end].clone())
            {
                (
                    GradientOp::MulComponentwise{lhs: mul_lhs, rhs: mul_rhs, output: mul_output},
                    GradientOp::Add{lhs: add_lhs, rhs: add_rhs, output: add_output}
                ) =>
                {
                    let added = if add_lhs == mul_output { add_rhs } else { add_lhs };
                    GradientOp::MulComponentwiseAdd{lhs: mul_lhs, rhs: mul_rhs, added, output: add_output}
                },
                (
                    GradientOp::Matmulv{lhs: mul_lhs, rhs: mul_rhs, output: mul_output},
                    GradientOp::Add{lhs: add_lhs, rhs: add_rhs, output: add_output}
                ) =>
                {
                    let added = if add_lhs == mul_output { add_rhs } else { add_lhs };
                    GradientOp::MatmulvAdd{lhs: mul_lhs, rhs: mul_rhs, added, output: add_output}
                },
                (
                    GradientOp::MatmulOneHotv{lhs: mul_lhs, rhs: mul_rhs, output: mul_output},
                    GradientOp::Add{lhs: add_lhs, rhs: add_rhs, output: add_output}
                ) =>
                {
                    let added = if add_lhs == mul_output { add_rhs } else { add_lhs };
                    GradientOp::MatmulOneHotvAdd{lhs: mul_lhs, rhs: mul_rhs, added, output: add_output}
                },
                (
                    GradientOp::MatmulvTransposed{lhs: mul_lhs, rhs: mul_rhs, output: mul_output},
                    GradientOp::Add{lhs: add_lhs, rhs: add_rhs, output: add_output}
                ) =>
                {
                    let added = if add_lhs == mul_output { add_rhs } else { add_lhs };
                    GradientOp::MatmulvTransposedAdd{lhs: mul_lhs, rhs: mul_rhs, added, output: add_output}
                },
                (
                    GradientOp::OuterProduct{lhs: mul_lhs, rhs: mul_rhs, output: mul_output},
                    GradientOp::Add{lhs: add_lhs, rhs: add_rhs, output: add_output}
                ) =>
                {
                    let added = if add_lhs == mul_output { add_rhs } else { add_lhs };
                    GradientOp::OuterProductAdd{lhs: mul_lhs, rhs: mul_rhs, added, output: add_output}
                },
                (
                    GradientOp::OuterProductOneHot{lhs: mul_lhs, rhs: mul_rhs, output: mul_output},
                    GradientOp::Add{lhs: add_lhs, rhs: add_rhs, output: add_output}
                ) =>
                {
                    let added = if add_lhs == mul_output { add_rhs } else { add_lhs };
                    GradientOp::OuterProductOneHotAdd{lhs: mul_lhs, rhs: mul_rhs, added, output: add_output}
                },
                (
                    GradientOp::SumBatch{value, scalar, output: _},
                    GradientOp::MulScalar{lhs: _, rhs, output}
                ) =>
                {
                    GradientOp::SumBatch{value, scalar: scalar * rhs, output}
                },
                _ => return
            };

            {
                let mut used_args = Vec::new();
                let mut any_reused = false;

                new_op.for_args(|arg| if used_args.contains(&arg) { any_reused = true } else { used_args.push(arg) });

                if any_reused { return; }
            }

            self.gradient_operations[end] = new_op;
            self.gradient_operations[start] = GradientOp::None;

            any_replaced = true;
        });

        any_replaced
    }

    fn copy_reuse_conflicts(&mut self)
    {
        self.memory.live_ranges.calculate(&self.gradient_operations, &self.loops, &self.memory.variable_names);

        let mut i = self.gradient_operations.len().saturating_sub(1);
        loop
        {
            trait BatchSizeable
            {
                fn batch_size(&self, recorder: &mut OperationsRecorder) -> usize;
            }

            impl BatchSizeable for TensorPtr
            {
                fn batch_size(&self, recorder: &mut OperationsRecorder) -> usize { recorder.tensor_shape(*self).batch_size }
            }

            impl BatchSizeable for OneHotIndex
            {
                fn batch_size(&self, recorder: &mut OperationsRecorder) -> usize { recorder.one_hot_batch_size(*self) }
            }

            fn equal_batch_sizes(this: &mut OperationsRecorder, values: &[&dyn BatchSizeable]) -> bool
            {
                let mut b = |x: &dyn BatchSizeable| -> usize { x.batch_size(this) };

                if values.is_empty() { return true; }

                let first = b(values[0]);

                values.iter().skip(1).all(|x| b(*x) == first)
            }

            fn can_be_inplace(
                this: &mut OperationsRecorder,
                src: TensorPtr,
                dst: TensorPtr,
                i: usize
            ) -> bool
            {
                {
                    let dst_start = this.memory.live_ranges.tensors[dst.0].start.unwrap();

                    if dst_start < i as i32
                    {
                        return false;
                    }
                }

                let check_tensors: Vec<TensorPtr> = if let Some(xs) = this.memory.forced_same_memory.iter().find(|x| x.contains(&src))
                {
                    xs.iter().copied().chain(iter::once(dst)).collect()
                } else if let Some(xs) = this.memory.forced_same_memory.iter().find(|x| x.contains(&dst))
                {
                    xs.iter().copied().chain(iter::once(src)).collect()
                } else
                {
                    vec![src, dst]
                };

                let is_overlapping = this.memory.live_ranges.tensors_overlapping(&check_tensors, true);

                !is_overlapping
            }

            macro_rules! for_added_output
            {
                ($(($name:ident, $inplace_name:ident)),+) =>
                {
                    match self.gradient_operations[i]
                    {
                        $(
                            GradientOp::$name{lhs, rhs, added, output} =>
                            {
                                if equal_batch_sizes(self, &[&lhs, &rhs, &added, &output]) && can_be_inplace(self, added, output, i)
                                {
                                    self.gradient_operations[i] = GradientOp::$inplace_name{lhs, rhs, added, output};

                                    self.memory.force_same_memory(added, output);
                                    self.memory.live_ranges.calculate(&self.gradient_operations, &self.loops, &self.memory.variable_names);
                                }
                            },
                        )+
                        _ => ()
                    }
                }
            }

            for_added_output!{
                (MulComponentwiseAdd, MulComponentwiseAddInplace),
                (MatmulvAdd, MatmulvAddInplace),
                (MatmulOneHotvAdd, MatmulOneHotvAddInplace),
                (MatmulvTransposedAdd, MatmulvTransposedAddInplace),
                (OuterProductAdd, OuterProductAddInplace),
                (OuterProductOneHotAdd, OuterProductOneHotAddInplace)
            }

            if i == 0
            {
                break;
            }

            i -= 1;
        }
    }

    pub fn is_ready(&self) -> bool
    {
        self.state == RecorderState::Ready
    }

    fn graph_color(&mut self, memory_assignments: &mut Vec<TensorMemoryValue>, optional_info: bool)
    {
        let nodes_count = self.memory.live_ranges.tensors.len();

        let verify_range = |range: &LiveRange, index: TensorPtr|
        {
            if let Some(end) = range.end
            {
                if range.start.is_none()
                {
                    panic!(
                        "{} was used at OperationIndex({end}) but never set",
                        self.memory.format_variable(index)
                    );
                }
            }

            if range.start.is_some() && range.end.is_some()
            {
                debug_assert!(range.real_range(), "{} has an invalid range: {range:?}", self.memory.format_variable(index));
            }
        };

        let tensor_shape = |this: &Self, ptr: TensorPtr| -> TensorShape
        {
            this.memory.tensors_memory[ptr.0].value.tensor_shape()
        };

        let tensor_size = |this: &Self, ptr: TensorPtr| -> usize
        {
            tensor_shape(this, ptr).size()
        };

        let mut size_buckets: Vec<(usize, Vec<TensorPtr>)> = Vec::new();

        (0..nodes_count).for_each(|a|
        {
            let a = TensorPtr(a);

            let this_size = tensor_size(self, a);

            if let Some(bucket) = size_buckets.iter_mut().find(|(bucket_shape, _)| *bucket_shape == this_size)
            {
                bucket.1.push(a);
            } else
            {
                size_buckets.push((this_size, vec![a]));
            }
        });

        size_buckets.iter_mut().for_each(|(_shape, bucket)|
        {
            bucket.sort_by_key(|x| self.memory.live_ranges.tensors[x.0].start);
        });

        let mut graph_connections: Vec<Vec<TensorPtr>> = iter::repeat_with(Vec::new)
            .take(nodes_count)
            .collect();

        (0..nodes_count).for_each(|a_index|
        {
            let a = TensorPtr(a_index);
            let a_size = tensor_size(self, a);

            let this_range = &self.memory.live_ranges.tensors[a.0];

            {
                verify_range(&this_range, a);

                if this_range.end.is_none()
                {
                    return;
                }
            }

            ((a_index + 1)..nodes_count).for_each(|b_index|
            {
                let b = TensorPtr(b_index);
                let b_size = tensor_size(self, b);

                if a_size != b_size
                {
                    return;
                }

                let other_range = &self.memory.live_ranges.tensors[b.0];

                {
                    verify_range(&other_range, b);

                    if other_range.end.is_none()
                    {
                        return;
                    }
                }

                if this_range.overlaps(other_range)
                {
                    graph_connections[a_index].push(b);
                    graph_connections[b_index].push(a);
                }
            });
        });

        if optional_info
        {
            size_buckets.iter().enumerate().for_each(|(bucket_index, (bucket_size, bucket))|
            {
                eprintln!("bucket {bucket_index} size {bucket_size}:");

                bucket.iter().for_each(|ptr|
                {
                    eprintln!("  {}", self.memory.format_variable(*ptr));
                });

                eprintln!();
            });

            graph_connections.iter().enumerate().for_each(|(source_ptr_index, connections)|
            {
                let source_ptr = TensorPtr(source_ptr_index);

                eprintln!("{} connections:", self.memory.format_variable(source_ptr));

                connections.iter().for_each(|ptr|
                {
                    eprintln!("  {}", self.memory.format_variable(*ptr));
                });

                eprintln!();
            });
        }

        size_buckets.into_iter().for_each(|(_shape, bucket)|
        {
            let first_color = memory_assignments.len();

            bucket.into_iter().for_each(|ptr|
            {
                if self.memory.live_ranges.tensors[ptr.0].end.is_none()
                {
                    return;
                }

                let this_color = if cfg!(feature="nocoloring")
                {
                    memory_assignments.len()
                } else
                {
                    (first_color..).find(|color|
                    {
                        graph_connections[ptr.0].iter().all(|connected_node|
                        {
                            let connected_node_color: Option<usize> = self.memory.tensors_memory[connected_node.0].memory.map(|x| x.0);

                            #[cfg(debug_assertions)]
                            {
                                let connected_shape = tensor_shape(self, *connected_node);

                                assert_eq!(tensor_shape(self, ptr).size(), connected_shape.size());

                                if let Some(spot_tensor) = memory_assignments.get(*color)
                                {
                                    assert_eq!(spot_tensor.tensor_shape().size(), connected_shape.size());
                                }
                            }

                            connected_node_color != Some(*color)
                        })
                    }).unwrap()
                };

                if this_color == memory_assignments.len()
                {
                    memory_assignments.push(self.memory.tensors_memory[ptr.0].value.clone());
                } else if let TensorMemoryValue::Value(x) = &self.memory.tensors_memory[ptr.0].value
                {
                    memory_assignments[this_color] = TensorMemoryValue::Value(x.clone());
                }

                debug_assert!(
                    self.memory.tensors_memory[ptr.0].memory.is_none(),
                    "tried to replace slot of {}",
                    self.memory.format_variable(ptr)
                );

                self.memory.tensors_memory[ptr.0].memory = Some(TensorIndex(this_color));
            });
        });
    }

    fn resolve_tensor_usages(&mut self, one_hot_buffers_used: &[bool])
    {
        let tensor_usages = &mut self.raw_array_memory.tensor_usages;
        let one_hot_usages = &mut self.raw_array_memory.one_hot_usages;

        *tensor_usages = vec![wgpu::BufferUsages::empty(); self.memory.tensors.len()];
        *one_hot_usages = vec![wgpu::BufferUsages::empty(); self.memory.one_hot_layers.len()];

        let t = |tensor_ptr: TensorPtr| -> TensorIndex
        {
            self.memory.resolve_tensor_ptr(tensor_ptr)
        };

        fn add_usage(usages: &mut [wgpu::BufferUsages], index: usize, usage: wgpu::BufferUsages)
        {
            usages[index] |= usage;
        }

        macro_rules! o_storage
        {
            ($($one_hot_index:ident),+) =>
            {
                { $( add_usage(one_hot_usages, $one_hot_index.0, wgpu::BufferUsages::STORAGE); )+ }
            }
        }

        let t_add = |tensor_usages: &mut [wgpu::BufferUsages], tensor_ptr: TensorPtr, usage: wgpu::BufferUsages|
        {
            add_usage(tensor_usages, t(tensor_ptr).0, usage);
        };

        macro_rules! t_src
        {
            ($($tensor_ptr:ident),+) =>
            {
                { $( t_add(tensor_usages, $tensor_ptr, wgpu::BufferUsages::COPY_SRC); )+ }
            }
        }

        macro_rules! t_dst
        {
            ($($tensor_ptr:ident),+) =>
            {
                { $( t_add(tensor_usages, $tensor_ptr, wgpu::BufferUsages::COPY_DST); )+ }
            }
        }

        macro_rules! t_storage
        {
            ($($tensor_ptr:ident),+) =>
            {
                { $( t_add(tensor_usages, $tensor_ptr, wgpu::BufferUsages::STORAGE); )+ }
            }
        }

        self.memory.input_raw_check.iter().copied().for_each(|value: DiffValue|
        {
            match value
            {
                DiffValue::Tensor(tensor) => t_dst!(tensor),
                DiffValue::OneHot(one_hot) => add_usage(one_hot_usages, one_hot.0, wgpu::BufferUsages::COPY_DST),
                DiffValue::Value(_) => unreachable!()
            }
        });

        self.memory.store_tensors_check.iter().map(|store_tensor|
        {
            let StoreCheckKey::Resolved(store_tensor) = store_tensor else { unreachable!() };

            *store_tensor
        }).for_each(|store_tensor: TensorIndex|
        {
            add_usage(tensor_usages, store_tensor.0, wgpu::BufferUsages::COPY_SRC);
        });

        if cfg!(feature="dumpmemory") || cfg!(feature="printcalculations")
        {
            tensor_usages.iter_mut().for_each(|usages|
            {
                *usages |= wgpu::BufferUsages::COPY_SRC;
            });

            one_hot_usages.iter_mut().for_each(|usages|
            {
                *usages |= wgpu::BufferUsages::COPY_SRC;
            });
        }

        let mut usage_for_op = |op: StandardGradientOp|
        {
            match op
            {
                GradientOp::None
                | GradientOp::FeedforwardEndMarker
                | GradientOp::SetInputs(_)
                | GradientOp::JumpIf(_, _)
                | GradientOp::SetOtherSelector(_)
                | GradientOp::GetOtherSelectorValue{..}
                | GradientOp::OtherSelectorValueGradient{..}
                | GradientOp::GradientSelectAddValue{..}
                | GradientOp::SetOtherSelectorIfLast{..}
                | GradientOp::PushStackValue{..}
                | GradientOp::PopStackValue{..}
                | GradientOp::ZeroValue(_)
                | GradientOp::CopyScalar{..}
                | GradientOp::AddScalars{..}
                | GradientOp::MulScalars{..} => (),
                GradientOp::Jump(JumpInfo::JumpTo{inputs, ..}) =>
                {
                    inputs.iter().copied().for_each(|input_ptr|
                    {
                        match input_ptr
                        {
                            InputTypePtr::Normal(tensor) if self.memory.tensors_memory[tensor.0].memory.is_some() =>
                            {
                                t_dst!(tensor)
                            },
                            InputTypePtr::OneHot(one_hot) if one_hot_buffers_used[one_hot.0] =>
                            {
                                add_usage(one_hot_usages, one_hot.0, wgpu::BufferUsages::COPY_DST)
                            },
                            _ => ()
                        }
                    });
                },
                GradientOp::Jump(_) => (),
                GradientOp::GetOtherSelectorTensor{info: _, first, other, output} => { t_src!(first, other); t_dst!(output) },
                GradientOp::OtherSelectorTensorGradient{index: _, first, other, src} => { t_src!(src); t_dst!(first, other) },
                GradientOp::GradientSelectAddTensor{index: _, first, other, src, added} =>
                {
                    t_src!(src); t_dst!(first); t_storage!(src, added, other)
                },
                GradientOp::IfSetTensor{index: _, dst, src} => { t_src!(src); t_dst!(dst) },
                GradientOp::IfNotSetTensor{index: _, dst, src} => { t_src!(src); t_dst!(dst) },
                GradientOp::PushStackTensor{loop_index: _, tensor} => t_src!(tensor),
                GradientOp::PopStackTensor{loop_index: _, output} => t_dst!(output),
                GradientOp::ZeroTensor(x) => t_dst!(x),
                GradientOp::Copy{src, dst} => { t_src!(src); t_dst!(dst) },
                GradientOp::AddScalar{lhs, rhs: _, output} => t_storage!(lhs, output),
                GradientOp::Add{lhs, rhs, output} => t_storage!(lhs, rhs, output),
                GradientOp::Sub{lhs, rhs, output} => t_storage!(lhs, rhs, output),
                GradientOp::SubFromScalar{lhs: _, rhs, output} => t_storage!(rhs, output),
                GradientOp::MulScalar{lhs, rhs: _, output} => t_storage!(lhs, output),
                GradientOp::MulComponentwiseAdd{lhs, rhs, added, output} => { t_src!(added); t_dst!(output); t_storage!(lhs, rhs, output) },
                GradientOp::MulComponentwise{lhs, rhs, output}
                | GradientOp::MulComponentwiseAddInplace{lhs, rhs, added: _, output} => t_storage!(lhs, rhs, output),
                GradientOp::SumTensor{value, output} => t_storage!(value, output),
                GradientOp::MaxTensor{value, output} => t_storage!(value, output),
                GradientOp::SumBatch{value, scalar: _, output} => t_storage!(value, output),
                GradientOp::CapMagnitude{value, magnitude: _, output} => { t_src!(value); t_dst!(output); t_storage!(value, output) },
                GradientOp::OptimizerSgd{gradient, output} => t_storage!(gradient, output),
                GradientOp::OptimizerPowerSign{gradient, m, output} => t_storage!(gradient, m, output),
                GradientOp::OptimizerAdam{gradient, m, v, output} => t_storage!(gradient, m, v, output),
                GradientOp::OptimizerAdamW{gradient, m, v, output} => t_storage!(gradient, m, v, output),
                GradientOp::Fill{value, output} => t_storage!(value, output),
                GradientOp::BatchReplicate{value, output} => t_storage!(value, output),
                GradientOp::Dropout{value, probability: _, seed_index: _, output} => t_storage!(value, output),
                GradientOp::Pow{lhs, power: _, output} => t_storage!(lhs, output),
                GradientOp::Relu{value, output} => t_storage!(value, output),
                GradientOp::ReluDiff{value, gradient, output} => t_storage!(value, gradient, output),
                GradientOp::LeakyRelu{value, output} => t_storage!(value, output),
                GradientOp::LeakyReluDiff{value, gradient, output} => t_storage!(value, gradient, output),
                GradientOp::GaussianRelu{value, output} => t_storage!(value, output),
                GradientOp::GaussianReluDiff{value, gradient, output} => t_storage!(value, gradient, output),
                GradientOp::Sigmoid{value, output} => t_storage!(value, output),
                GradientOp::SigmoidDiff{value, gradient, output} => t_storage!(value, gradient, output),
                GradientOp::Tanh{value, output} => t_storage!(value, output),
                GradientOp::TanhDiff{value, gradient, output} => t_storage!(value, gradient, output),
                GradientOp::Dot{lhs, rhs, output} => t_storage!(lhs, rhs, output),
                GradientOp::SoftmaxCrossEntropy{values, targets, softmaxed_output, output} =>
                {
                    t_src!(values); t_dst!(softmaxed_output); t_storage!(values, softmaxed_output, output); o_storage!(targets)
                },
                GradientOp::SoftmaxCrossEntropyNoSoftmaxed{values, targets, output} =>
                {
                    t_src!(values); t_storage!(values, output); o_storage!(targets)
                },
                GradientOp::Softmax{values, softmaxed_output} =>
                {
                    t_src!(values); t_dst!(softmaxed_output); t_storage!(values, softmaxed_output)
                },
                GradientOp::SoftmaxCrossEntropyDiff{softmaxed_values, gradient, targets, output} =>
                {
                    t_src!(softmaxed_values); t_dst!(output); t_storage!(softmaxed_values, gradient, output); o_storage!(targets)
                },
                GradientOp::MatmulvAdd{lhs, rhs, added, output} => t_storage!(lhs, rhs, added, output),
                GradientOp::Matmulv{lhs, rhs, output}
                | GradientOp::MatmulvAddInplace{lhs, rhs, added: _, output} => t_storage!(lhs, rhs, output),
                GradientOp::MatmulOneHotvAdd{lhs, rhs, added, output} => { t_storage!(lhs, added, output); o_storage!(rhs) },
                GradientOp::MatmulOneHotv{lhs, rhs, output}
                | GradientOp::MatmulOneHotvAddInplace{lhs, rhs, added: _, output} => { t_storage!(lhs, output); o_storage!(rhs) },
                GradientOp::MatmulvTransposedAdd{lhs, rhs, added, output} => t_storage!(lhs, rhs, added, output),
                GradientOp::MatmulvTransposed{lhs, rhs, output}
                | GradientOp::MatmulvTransposedAddInplace{lhs, rhs, added: _, output} => t_storage!(lhs, rhs, output),
                GradientOp::OuterProductAdd{lhs, rhs, added, output} => t_storage!(lhs, rhs, added, output),
                GradientOp::OuterProduct{lhs, rhs, output}
                | GradientOp::OuterProductAddInplace{lhs, rhs, added: _, output} => t_storage!(lhs, rhs, output),
                GradientOp::OuterProductOneHotAdd{lhs, rhs, added, output} =>
                {
                    t_src!(added); t_dst!(output); t_storage!(lhs, output); o_storage!(rhs)
                },
                GradientOp::OuterProductOneHot{lhs, rhs, output}
                | GradientOp::OuterProductOneHotAddInplace{lhs, rhs, added: _, output} => { t_dst!(output); t_storage!(lhs, output); o_storage!(rhs) }
            }
        };

        self.gradient_operations.iter().for_each(|op|
        {
            if let GradientOp::JumpIf(_, JumpInfo::JumpOverNext(_, op)) = op
            {
                usage_for_op((**op).clone());

                return;
            }

            usage_for_op(op.clone())
        });

        self.memory.forced_same_memory.iter().for_each(|same_memories|
        {
            let mut total_usages = wgpu::BufferUsages::empty();

            same_memories.iter().for_each(|ptr| total_usages |= tensor_usages[t(*ptr).0]);

            same_memories.iter().for_each(|ptr| tensor_usages[t(*ptr).0] = total_usages);
        });
    }

    fn check_one_hot_buffers_used(&self, one_hot_buffers_used: &mut Vec<bool>)
    {
        *one_hot_buffers_used = (0..self.memory.one_hot_layers.len()).map(|one_hot_index|
        {
            let one_hot_index = OneHotIndex(one_hot_index);

            self.gradient_operations.iter().any(|x| x.is_any_arg(|arg| arg == DiffValue::OneHot(one_hot_index)))
        }).collect();
    }

    fn create_one_hot_buffers(&mut self, one_hot_buffers_used: &[bool])
    {
        self.memory.one_hot_buffers = (0..self.memory.one_hot_layers.len()).map(|one_hot_index|
        {
            let one_hot_index = OneHotIndex(one_hot_index);

            let is_used = one_hot_buffers_used[one_hot_index.0];

            if !is_used
            {
                return None;
            }

            let one_hot_layer = &self.memory.one_hot_layers[one_hot_index.0];

            let label = self.memory.format_variable(one_hot_index);
            let label = Some(label.as_ref());

            let shape = TensorShape{rows: one_hot_layer.count, columns: 1, batch_size: one_hot_layer.batch_size};

            let size = shape.size();

            let raw_index = TensorIndexRaw(self.memory.tensors_raw_data.len());
            let this_tensor_raw_ptr = LinearRawDataPointer{
                raw_index,
                size
            }.with_shape(shape);

            let usage = self.raw_array_memory.one_hot_usages[one_hot_index.0];

            let raw_tensor = if one_hot_layer.positions.is_empty()
            {
                RawArray::uninit::<u32>(&self.raw_array_memory, label, usage, size)
            } else
            {
                let raw_tensor = RawArray::from_slice(&self.raw_array_memory, label, usage, &one_hot_layer.positions, shape);

                #[cfg(debug_assertions)]
                {
                    self.memory.verify_raw_ptr_assign_index(one_hot_index);
                }

                raw_tensor
            };

            self.memory.tensors_raw_data.push(raw_tensor);

            Some(this_tensor_raw_ptr)
        }).collect();
    }

    fn operations_to_raw(&mut self, memory_assignments: &mut Vec<TensorMemoryValue>)
    {
        let mut usage_counts: Vec<(TensorIndex, usize, Vec<(TensorIndex, usize)>)> = (0..self.memory.tensors.len())
            .map(|x| (TensorIndex(x), 0, Vec::new()))
            .collect();

        let mut inside_loop: Option<LoopIndex> = None;

        self.gradient_operations.iter().for_each(|op|
        {
            set_inside_loop_context(&mut inside_loop, op);

            let mut local = Vec::new();

            let mut f_local = |ptr: TensorPtr|
            {
                if let Some(this_index) = self.memory.tensors_memory[ptr.0].memory
                {
                    local.push(this_index);
                }
            };

            op.for_args(|arg| if let DiffValue::Tensor(t_arg) = arg { f_local(t_arg) });
            op.for_outputs(|out| if let DiffValue::Tensor(t_out) = out { f_local(t_out) });

            let usage_count = if inside_loop.is_some() { 10 } else { 1 };

            let mut f = |ptr: TensorPtr|
            {
                if let Some(this_index) = self.memory.tensors_memory[ptr.0].memory
                {
                    usage_counts[this_index.0].1 += usage_count;
                    let this_local = &mut usage_counts[this_index.0].2;

                    local.iter().for_each(|local|
                    {
                        if let Some(local_total) = this_local.iter_mut().find(|x| x.0 == *local)
                        {
                            local_total.1 += usage_count;
                        } else
                        {
                            this_local.push((*local, usage_count));
                        }
                    });
                }
            };

            op.for_args(|arg| if let DiffValue::Tensor(t_arg) = arg { f(t_arg) });
            op.for_outputs(|out| if let DiffValue::Tensor(t_out) = out { f(t_out) });
        });

        let mut usage_ordered: Vec<(TensorIndex, usize)> = Vec::new();

        usage_counts.into_iter().rev().for_each(|(this_index, this_count, local)|
        {
            usage_ordered.push((this_index, this_count));

            local.iter().map(|(a, b)| (*a, *b)).filter(|(x, _)| *x != this_index).for_each(|(index, other_count)|
            {
                usage_ordered.push((index, other_count));
            });
        });

        usage_ordered.sort_by_key(|x| x.1);

        let mut create_tensor = |this_index: TensorIndex|
        {
            if self.memory.tensors[this_index.0] != LinearRawDataPointer::undefined()
            {
                return;
            }

            let this_tensor: &TensorMemoryValue = &memory_assignments[this_index.0];

            let shape = this_tensor.tensor_shape();
            let size = shape.size();

            let label = self.memory.format_tensor_index(this_index);
            let label = Some(label.as_ref());

            let id = TensorIndexRaw(self.memory.tensors_raw_data.len());

            let this_tensor_raw_ptr = LinearRawDataPointer{
                raw_index: id,
                size
            };

            debug_assert_eq!(self.memory.tensors[this_index.0], LinearRawDataPointer::undefined());
            self.memory.tensors[this_index.0] = this_tensor_raw_ptr;

            let usage = self.raw_array_memory.tensor_usages[this_index.0];

            if usage.is_empty()
            {
                return;
            }

            let raw_tensor = match this_tensor
            {
                TensorMemoryValue::Value(x) =>
                {
                    #[cfg(debug_assertions)]
                    {
                        self.memory.verify_raw_ptr_assign(this_tensor_raw_ptr.with_shape(shape));
                    }

                    RawArray::from_slice(&self.raw_array_memory, label, usage, x.as_slice(), shape)
                },
                TensorMemoryValue::Size{..} =>
                {
                    RawArray::uninit::<f32>(&self.raw_array_memory, label, usage, size)
                }
            };

            self.memory.tensors_raw_data.push(raw_tensor)
        };

        usage_ordered.into_iter().rev().for_each(|(index, _count)| create_tensor(index));

        let access_tensor = |ptr: TensorPtr| -> TensorRawDataPointer
        {
            let this_index: TensorIndex = self.memory.tensors_memory[ptr.0].memory.unwrap_or_else(||
            {
                panic!("{} was used but not resolved", self.memory.variable_names.format_variable(ptr))
            });

            let shape = self.memory.tensor_shape(ptr);
            let current_value = self.memory.tensors[this_index.0];

            debug_assert_ne!(current_value, LinearRawDataPointer::undefined());

            current_value.with_shape(shape)
        };

        let access_onehot = |one_hot_index: OneHotIndex|
        {
            self.memory.one_hot_buffers[one_hot_index.0].unwrap_or_else(||
            {
                panic!("{} was marked unused and then got used", self.memory.format_variable(one_hot_index));
            })
        };

        let mut loops_labels: Vec<(LoopIndex, GradientOperationIndex)> = Vec::new();

        self.raw_operations.reserve_exact(self.gradient_operations.len());

        for gradient_operation_index in 0..self.gradient_operations.len()
        {
            let operation_index = GradientOperationIndex(self.raw_operations.len());

            let map_push_stack = |loop_index: LoopIndex, value: DiffValue, gradient_op: StandardGradientOp|
            {
                debug_assert!(
                    &self.loops[loop_index.0].used_values.contains(&value),
                    "{} is an unused push",
                    self.memory.format_variable(value)
                );

                gradient_op.map(&access_tensor, convert::identity, |_| unreachable!(), |_| unreachable!(), convert::identity)
            };

            let gradient_op = self.gradient_operations[gradient_operation_index].clone();

            {
                let raw_operation_index = self.raw_operations.len();
                self.memory.setup_for_operation(&mut self.raw_array_memory, &gradient_op, raw_operation_index);
            }

            let mut push_after = None;
            let new_op = match gradient_op
            {
                GradientOp::None => None,
                GradientOp::FeedforwardEndMarker =>
                {
                    self.feedforward_operations_count = self.raw_operations.len();

                    None
                },
                GradientOp::GetOtherSelectorTensor{info, first, other, output} if access_tensor(other) == access_tensor(output) =>
                {
                    Some(GradientOp::IfNotSetTensor{index: info, src: access_tensor(first), dst: access_tensor(output)})
                },
                GradientOp::GetOtherSelectorTensor{info, first, other, output} if access_tensor(first) == access_tensor(output) =>
                {
                    Some(GradientOp::IfSetTensor{index: info, src: access_tensor(other), dst: access_tensor(output)})
                },
                GradientOp::Copy{src, dst} if access_tensor(src) == access_tensor(dst) => None,
                GradientOp::PushStackValue{loop_index, value} => Some(map_push_stack(loop_index, value.into(), gradient_op)),
                GradientOp::PushStackTensor{loop_index, tensor} => Some(map_push_stack(loop_index, tensor.into(), gradient_op)),
                x =>
                {
                    let mut ignore_output = false;

                    let loops = &mut self.loops;
                    let output = x.map(&access_tensor, convert::identity, |jump_info|
                    {
                        let new_info = match jump_info
                        {
                            JumpInfo::JumpTo{inputs, index} =>
                            {
                                loops[index.0].inputs = inputs.into_iter().map(|x|
                                {
                                    let input_mapped = match x
                                    {
                                        InputTypePtr::Normal(x) =>
                                        {
                                            let shape = self.memory.tensor_shape(x);

                                            self.memory.tensors_memory[x.0].memory.map(|index|
                                            {
                                                InputType::Normal(ShapedTensorIndex{index, shape})
                                            })
                                        },
                                        InputTypePtr::OneHot(x) =>
                                        {
                                            self.memory.one_hot_buffers[x.0].is_some().then_some(InputType::OneHot(x))
                                        }
                                    };

                                    let input = DiffValue::from(x);

                                    let condition = self.gradient_operations.iter().fold(None, |condition, op|
                                    {
                                        if let GradientOp::JumpIf(jump_condition, JumpInfo::JumpOverNext(_, jump_op)) = op
                                        {
                                            if jump_op.is_any_arg(|arg| arg == input)
                                            {
                                                return Some(condition
                                                    .map(|x: LoopInputCondition| x.combine_with_loop_condition(*jump_condition))
                                                    .unwrap_or((*jump_condition).into()));
                                            }
                                        }

                                        if op.is_any_arg(|arg| arg == input)
                                        {
                                            return Some(LoopInputCondition::Always);
                                        }

                                        condition
                                    });

                                    input_mapped.map(|input|
                                    {
                                        let condition = condition.unwrap();

                                        LoopInputInfo{condition, input}
                                    })
                                }).collect();

                                debug_assert!(!loops_labels.iter().any(|x| x.0 == index));

                                loops_labels.push((index, GradientOperationIndex(operation_index.0)));

                                self.raw_operations.push(GradientOp::SetInputs(index));

                                None
                            },
                            JumpInfo::JumpFrom(index) =>
                            {
                                let target_index: GradientOperationIndex = loops_labels.iter().find(|(loop_index, _)| index == *loop_index)
                                    .expect("loop must be defined before being used")
                                    .1;

                                Some(RawJumpInfo{loop_index: index, operation_index: target_index})
                            },
                            JumpInfo::JumpOverNext(index, op) =>
                            {
                                {
                                    let raw_operation_index = self.raw_operations.len();
                                    self.memory.setup_for_operation(&mut self.raw_array_memory, &op, raw_operation_index + 1);
                                }

                                push_after = Some(op.map(
                                    &access_tensor,
                                    convert::identity,
                                    |_| unreachable!(),
                                    &access_onehot,
                                    convert::identity
                                ));

                                Some(RawJumpInfo{loop_index: index, operation_index: GradientOperationIndex(self.raw_operations.len() + 2)})
                            }
                        };

                        new_info.unwrap_or_else(||
                        {
                            ignore_output = true;

                            RawJumpInfo{loop_index: LoopIndex(usize::MAX), operation_index: GradientOperationIndex(usize::MAX)}
                        })
                    }, &access_onehot, convert::identity);

                    (!ignore_output).then_some(output)
                }
            };

            if let Some(raw_op) = new_op
            {
                self.raw_operations.push(raw_op);

                if let Some(after_op) = push_after
                {
                    self.raw_operations.push(after_op);
                }
            }
        }

        self.gradient_operations = Vec::new();
    }

    fn replace_op_args(&mut self, i: usize, src: DiffValue, dst: DiffValue) -> bool
    {
        let op = &mut self.gradient_operations[i];

        let mut replaced = false;
        *op = op.clone().map_args(|arg|
        {
            if arg == src
            {
                replaced = true;

                dst
            } else
            {
                arg
            }
        });

        if !replaced { return false; }

        self.loops.iter_mut().for_each(|loop_info|
        {
            loop_info.expected_pairs.iter_mut().for_each(|(source, destination)|
            {
                if *source == src
                {
                    *source = dst;
                }

                if *destination == src
                {
                    *destination = dst;
                }
            });
        });

        self.loops.iter_mut().for_each(|loop_info|
        {
            let update_list = |lst: &mut Vec<DiffValue>|
            {
                if let Some(used_value) = lst.iter_mut().find(|x| **x == src)
                {
                    *used_value = dst;

                    lst.dedup();
                }
            };

            update_list(&mut loop_info.kept_inside);
            update_list(&mut loop_info.used_values);
            update_list(&mut loop_info.defined_values);
        });

        true
    }

    fn swap_assignment(&mut self, before: usize, src: DiffValue, dst: DiffValue)
    {
        for i in 0..before
        {
            self.replace_op_args(i, src, dst);

            let op = &mut self.gradient_operations[i];

            *op = op.clone().map_outputs(|output|
            {
                if output == src
                {
                    dst
                } else
                {
                    output
                }
            });
        }
    }

    fn combine_inplace_assignments(&mut self, input_remaps: &mut Vec<(TensorPtr, TensorPtr)>)
    {
        self.memory.live_ranges.calculate(&self.gradient_operations, &self.loops, &self.memory.variable_names);

        self.memory.forced_same_memory.iter_mut().for_each(|same_memories|
        {
            same_memories.retain(|x| self.memory.live_ranges.tensors[x.0].start.is_some());

            if !same_memories.iter().all(|x| self.memory.allow_after_coalesce_use.contains(x))
            {
                debug_assert!(!self.memory.live_ranges.tensors_overlapping(&same_memories, true), "{same_memories:?} has overlap");
            }
        });

        for i in (0..self.gradient_operations.len()).rev()
        {
            if self.gradient_operations[i].is_any_arg_or_output(|x|
            {
                if let DiffValue::Tensor(x) = x { self.memory.forced_same_memory.iter().any(|xs| xs.contains(&x)) } else { false }
            })
            {
                let old_arg = self.gradient_operations[i].clone();

                self.gradient_operations[i] = old_arg.map_args_and_outputs(|x|
                {
                    if let DiffValue::Tensor(x) = x
                    {
                        if let Some(same_memories) = self.memory.forced_same_memory.iter().find(|xs| xs.contains(&x))
                        {
                            let same_memories = same_memories.clone();

                            let output = *same_memories.iter().max_by_key(|v| self.memory.live_ranges.tensors[v.0].end).unwrap();

                            same_memories.into_iter().filter(|arg| *arg != output).for_each(|arg|
                            {
                                {
                                    let arg_range = self.memory.live_ranges.tensors[arg.0].clone();

                                    if arg_range.start == Some(-1)
                                    {
                                        input_remaps.push((arg, output));
                                    }

                                    let combined_range = &mut self.memory.live_ranges.tensors[output.0];

                                    combined_range.start = if let Some(x) = combined_range.start
                                    {
                                        Some(arg_range.start.map(|y| x.min(y)).unwrap_or(x))
                                    } else
                                    {
                                        arg_range.start
                                    };

                                    combined_range.end = if let Some(x) = combined_range.end
                                    {
                                        Some(arg_range.end.map(|y| x.max(y)).unwrap_or(x))
                                    } else
                                    {
                                        arg_range.end
                                    };
                                }

                                self.swap_assignment(i, arg.into(), output.into());
                            });

                            return DiffValue::Tensor(output);
                        }
                    }

                    x
                });
            }

            match self.gradient_operations[i]
            {
                GradientOp::GetOtherSelectorTensor{info, first, other, output} if other == output =>
                {
                    self.gradient_operations[i] = GradientOp::IfNotSetTensor{index: info, src: first, dst: output};
                },
                GradientOp::GetOtherSelectorTensor{info, first, other, output} if first == output =>
                {
                    self.gradient_operations[i] = GradientOp::IfSetTensor{index: info, src: other, dst: output};
                },
                _ => ()
            }
        }
    }

    fn initialize_output_buffers(&mut self)
    {
        if cfg!(feature="dumpmemory") || cfg!(feature="printcalculations")
        {
            self.memory.tensors_raw_data.iter_mut().for_each(|this_raw_array|
            {
                this_raw_array.create_output(&self.raw_array_memory);
            });

            return;
        }

        self.memory.store_tensors_check.iter().map(|store_tensor|
        {
            let StoreCheckKey::Resolved(store_tensor) = store_tensor else {
                panic!("{store_tensor:?} must be resolved");
            };

            *store_tensor
        }).for_each(|store_tensor: TensorIndex|
        {
            let data_pointer = self.memory.tensors[store_tensor.0];

            self.memory.tensors_raw_data[data_pointer.raw_index.0].create_output(&self.raw_array_memory);
        });
    }

    fn resolve_store_tensors(&mut self)
    {
        let variable_names = self.memory.variable_names.clone();

        trait MaybeFrom<T>
        {
            fn maybe_from(value: T) -> Self;
        }

        impl MaybeFrom<OneHotIndex> for DiffValueRaw
        {
            fn maybe_from(value: OneHotIndex) -> Self { DiffValueRaw::OneHot(value) }
        }

        impl MaybeFrom<OneHotIndex> for TensorIndex
        {
            fn maybe_from(_value: OneHotIndex) -> Self { unreachable!() }
        }

        fn resolve_check_tensors<R: Into<DiffValue> + PartialEq + Clone, T: From<TensorIndex> + MaybeFrom<OneHotIndex> + PartialEq + Clone>(
            variable_names: &VariableNames,
            tensors_memory: &[TensorMemorySlot],
            tensors_list: &mut Vec<StoreCheckKey<R, T>>,
            must_resolve: bool
        )
        {
            struct ResolveError(TensorPtr);

            let mut new_store_check = Vec::new();

            fn resolve_tensor_key<R: Into<DiffValue> + PartialEq, T: From<TensorIndex> + MaybeFrom<OneHotIndex> + PartialEq>(
                tensors_memory: &[TensorMemorySlot],
                new_store_check: &[StoreCheckKey<R, T>],
                k: StoreCheckKey<R, T>
            ) -> Result<Option<StoreCheckKey<R, T>>, ResolveError>
            {
                let this_index: T = match k
                {
                    StoreCheckKey::PreResolve(ptr) =>
                    {
                        match ptr.into()
                        {
                            DiffValue::Tensor(ptr) => tensors_memory[ptr.0].memory.ok_or(ResolveError(ptr))?.into(),
                            DiffValue::OneHot(one_hot) => T::maybe_from(one_hot),
                            DiffValue::Value(_) => unimplemented!()
                        }
                    },
                    StoreCheckKey::Resolved(_) => unreachable!()
                };

                let new_k = StoreCheckKey::Resolved(this_index);

                // new_k has overlap with other ptrs so this check will give some false negatives
                // disable graph coloring for an exact check

                Ok((!new_store_check.contains(&new_k)).then_some(new_k))
            }

            tensors_list.iter().for_each(|x|
            {
                let new_k = match resolve_tensor_key(tensors_memory, &new_store_check, x.clone())
                {
                    Ok(x) => x,
                    Err(ResolveError(ptr)) =>
                    {
                        if must_resolve
                        {
                            panic!("{} must be resolved", variable_names.format_variable(ptr));
                        } else
                        {
                            return;
                        }
                    }
                };

                new_store_check.extend(new_k);
            });

            *tensors_list = new_store_check;
        }

        resolve_check_tensors(&variable_names, &self.memory.tensors_memory, &mut self.memory.store_tensors_check, true);

        #[cfg(debug_assertions)]
        {
            {
                let mut set_tensor_memory = self.memory.set_tensor_memory.borrow_mut();

                resolve_check_tensors(&variable_names, &self.memory.tensors_memory, &mut set_tensor_memory.allow_unread, false);
                resolve_check_tensors(&variable_names, &self.memory.tensors_memory, &mut set_tensor_memory.allow_reassign, true);
            }

            self.memory.store_values_check = self.memory.store_values_check.iter().map(|k|
            {
                match *k
                {
                    StoreCheckKey::PreResolve(x) => StoreCheckKey::Resolved(x),
                    StoreCheckKey::Resolved(_) => unreachable!()
                }
            }).collect();

            if self.raw_operations.len() > 0
            {
                self.memory.live_ranges.tensors.iter().enumerate().for_each(|(tensor_ptr_index, live_range)|
                {
                    let tensor_ptr = TensorPtr(tensor_ptr_index);

                    if live_range.start == Some(-1) && live_range.end != Some(i32::MAX)
                    {
                        debug_assert!(
                            self.memory.allow_discard.contains(&tensor_ptr),
                            "{} will be discarded after running calculate once, either store the tensor or call allow_discard on it",
                            self.memory.format_variable(tensor_ptr)
                        );
                    }
                });
            }

            {
                let resolved_set_ptrs: Vec<_> = {
                    self.memory.set_tensor_memory.borrow().set_ptrs.iter().map(|x| self.resolve_tensor_ptr(*x)).collect()
                };

                let mut set_tensor_memory = self.memory.set_tensor_memory.borrow_mut();

                set_tensor_memory.set_memory.extend(resolved_set_ptrs.into_iter().map(TensorIndex::from).map(DiffValueRaw::from));
            }
        }
    }

    pub fn calculate_live_ranges(&mut self)
    {
        loop
        {
            self.memory.live_ranges.calculate(
                &self.gradient_operations,
                &self.loops,
                &self.memory.variable_names
            );

            let any_unused = self.memory.live_ranges.remove_unused_ops(&mut self.gradient_operations);

            if !any_unused
            {
                break;
            }

            self.remove_unused_pushes();
        }
    }

    fn allow_unused_for_conditionals(&self)
    {
        // i wouldnt need this if i perfectly optimized out every unused operation but im not doing that
        self.gradient_operations.iter().for_each(|op|
        {
            let add_unused = |_arg: DiffValue|
            {
                #[cfg(debug_assertions)]
                {
                    self.memory.set_tensor_memory.borrow_mut().allow_reassign.push(StoreCheckKey::PreResolve(_arg));
                }
            };

            match op
            {
                GradientOp::IfNotSetTensor{src, ..} => add_unused((*src).into()),
                GradientOp::GradientSelectAddTensor{added, ..} => add_unused((*added).into()),
                GradientOp::JumpIf(_, JumpInfo::JumpOverNext(_, op)) =>
                {
                    op.for_args(|arg| add_unused(arg));
                },
                _ => ()
            }
        });
    }

    fn used_once_values(&self) -> impl Iterator<Item=(usize, usize, DiffValue)> + use<'_>
    {
        let mut used_many = Vec::new();
        let mut used_once = Vec::new();

        self.gradient_operations.iter().enumerate().for_each(|(index, op)|
        {
            op.for_args(|arg|
            {
                if used_many.contains(&arg)
                {
                    return;
                }

                if !used_once.iter().any(|(_, x)| *x == arg)
                {
                    used_once.push((index, arg));
                } else
                {
                    used_many.push(used_once.remove(used_once.iter().position(|(_, x)| *x == arg).unwrap()).1);
                }
            });
        });

        used_once.into_iter().filter_map(|(use_index, arg)|
        {
            if let DiffValue::Tensor(arg) = arg
            {
                if self.memory.forced_same_memory.iter().any(|x| x.contains(&arg)) { return None; }
            }

            let start_index = self.gradient_operations.iter().enumerate().find(|(_index, op)|
            {
                op.is_any_output(|output| output == arg)
            })?.0;

            Some((start_index, use_index, arg))
        })
    }

    fn print_possible_combinable(&self)
    {
        self.used_once_values().for_each(|(store_index, use_index, _value)|
        {
            let f = |i: usize| NotationGradientOp::from_nameable(&self.memory, self.gradient_operations[i].clone());

            eprintln!("{:?} AND {:?} can be combined", f(store_index), f(use_index));
        });
    }

    pub fn resolve_memory(&mut self, optional_info: bool)
    {
        debug_assert_eq!(self.state, RecorderState::AwaitingResolve);
        self.state = RecorderState::Ready;

        self.optimize_operations();

        self.calculate_live_ranges();

        self.skip_last_selectors();

        self.calculate_live_ranges();

        if optional_info
        {
            self.print_possible_combinable();
        }

        let mut input_remaps = Vec::new();
        self.combine_inplace_assignments(&mut input_remaps);

        let mut memory_assignments = Vec::new();
        self.graph_color(&mut memory_assignments, false);

        self.memory.tensors.resize(memory_assignments.len(), LinearRawDataPointer::undefined());

        input_remaps.into_iter().for_each(|(input, parent)|
        {
            self.memory.tensors_memory[parent.0].memory = self.memory.tensors_memory[input.0].memory;

            self.allow_discard(parent);

            #[cfg(debug_assertions)]
            {
                self.memory.set_tensors_check.push(parent.into());
            }
        });

        self.allow_unused_for_conditionals();

        if optional_info
        {
            self.memory.live_ranges.print_info(self);

            (0..self.memory.tensors.len()).for_each(|tensor_index|
            {
                let used_ptrs: Vec<_> = self.memory.tensors_memory.iter().enumerate().filter_map(|(tensor_ptr, slot)|
                {
                    (slot.memory == Some(TensorIndex(tensor_index))).then(||
                    {
                        DebugStringRaw(self.memory.format_variable(TensorPtr(tensor_ptr)))
                    })
                }).collect();

                eprintln!("memory spot {tensor_index} used by: {used_ptrs:?}");
            });

            eprintln!("using {} memory spots", self.memory.tensors.len());
        }

        let mut one_hot_buffers_used: Vec<bool> = Vec::new();
        self.check_one_hot_buffers_used(&mut one_hot_buffers_used);

        self.resolve_store_tensors();

        self.resolve_tensor_usages(&one_hot_buffers_used);

        self.create_one_hot_buffers(&one_hot_buffers_used);

        self.operations_to_raw(&mut memory_assignments);

        self.raw_array_memory.bind_groups = vec![const{ Vec::new() }; self.raw_operations.len()];

        self.initialize_output_buffers();

        #[cfg(debug_assertions)]
        {
            self.raw_operations.iter().for_each(|op|
            {
                let allow_overlap = matches!(
                    op,
                    GradientOp::GetOtherSelectorValue{..}
                    | GradientOp::GetOtherSelectorTensor{..}
                    | GradientOp::GradientSelectAddValue{..}
                    | GradientOp::GradientSelectAddTensor{..}
                    | GradientOp::MulComponentwiseAddInplace{..}
                    | GradientOp::MatmulvAddInplace{..}
                    | GradientOp::MatmulOneHotvAddInplace{..}
                    | GradientOp::MatmulvTransposedAddInplace{..}
                    | GradientOp::OuterProductAddInplace{..}
                    | GradientOp::OuterProductOneHotAddInplace{..}
                );

                if allow_overlap
                {
                    return;
                }

                let mut tensor_args = Vec::new();
                let mut value_args = Vec::new();

                op.clone().map_args_nonjump_with_state((), |_s, t_arg|
                {
                    tensor_args.push(t_arg);
                    t_arg
                }, |_s, v_arg|
                {
                    value_args.push(v_arg);
                    v_arg
                }, |_s, o_arg| o_arg);

                fn any_duplicates<T: Eq>(values: &[T]) -> bool
                {
                    values.iter().enumerate().any(|(index_x, x)|
                    {
                        values.iter().enumerate()
                            .filter(|(index_y, _y)| *index_y != index_x)
                            .any(|(_, y)| x == y)
                    })
                }

                debug_assert!(!any_duplicates(&tensor_args), "{op:?} has duplicate arguments");
                debug_assert!(!any_duplicates(&value_args), "{op:?} has duplicate arguments");

                op.clone().map_outputs_nonjump_with_state((), |_s, t_out|
                {
                    let t_out_index = self.memory.raw_ptr_to_memory(t_out.to_linear_pointer());

                    debug_assert!(
                        !tensor_args.contains(&t_out),
                        "{op:?} has overlap between args and outputs ({t_out:?} which is {})",
                        self.memory.format_tensor_index(t_out_index)
                    );

                    t_out
                }, |_s, v_out|
                {
                    debug_assert!(
                        !value_args.contains(&v_out),
                        "{op:?} has overlap between args and outputs ({v_out:?} which is {})",
                        self.memory.format_variable(v_out)
                    );

                    v_out
                });
            });

            self.memory.tensor_inputs = self.memory.live_ranges.tensors.iter().enumerate()
                .filter(|(_, x)| x.start == Some(-1))
                .map(|(index, _)| TensorPtr(index))
                .collect();
        }

        self.memory.live_ranges = LiveRanges::default();
    }

    pub fn no_gradient(&mut self)
    {
        debug_assert_eq!(self.state, RecorderState::AwaitingGradient);

        self.calculate_kept_inside();

        self.recording_operations = Vec::new();

        self.state = RecorderState::AwaitingResolve;
    }

    fn calculate_kept_inside(&mut self)
    {
        self.recording_operations.iter().for_each(|op|
        {
            if let Op::Loop{ops, index: loop_index, inputs: _} = op
            {
                let mut defined_values = Vec::new();

                ops.iter().for_each(|op|
                {
                    op.for_outputs(|output|
                    {
                        defined_values.push(output.as_value());
                    });
                });

                ops.iter().for_each(|op|
                {
                    op.for_args(|arg|
                    {
                        let arg = arg.as_value();

                        if !defined_values.contains(&arg)
                        {
                            let this_loop = &mut self.loops[loop_index.0];

                            if !this_loop.kept_inside.contains(&arg)
                            {
                                this_loop.kept_inside.push(arg);
                            }
                        }
                    });
                });
            }
        });
    }

    fn combine_zero_outs(&mut self)
    {
        let mut zero_outs_tensor = Vec::new();
        let mut zero_outs_value = Vec::new();

        self.gradient_operations.iter().for_each(|op|
        {
            match op
            {
                GradientOp::ZeroTensor(x) => zero_outs_tensor.push(*x),
                GradientOp::ZeroValue(x) => zero_outs_value.push(*x),
                _ => ()
            }
        });

        fn replace_zero_outs<T: Copy + Eq + Into<DiffValue>>(
            this: &mut OperationsRecorder,
            zero_outs: Vec<T>,
            is_same_size: impl Fn(&OperationsRecorder, T, T) -> bool
        )
        {
            let replace_value_for: Vec<_> = zero_outs.iter().map(|x|
            {
                zero_outs.iter().find(|y| is_same_size(this, *x, **y)).expect("self must always be the same size")
            }).copied().collect();

            for i in 0..this.gradient_operations.len()
            {
                zero_outs.iter().zip(replace_value_for.iter()).for_each(|(zero_out, replace_value)|
                {
                    if *zero_out != *replace_value
                    {
                        this.replace_op_args(i, (*zero_out).into(), (*replace_value).into());
                    }
                });
            }
        }

        replace_zero_outs(self, zero_outs_tensor, |this, a, b| this.tensor_shape(a) == this.tensor_shape(b));
        replace_zero_outs(self, zero_outs_value, |_, _, _| true);
    }

    fn scan_out_loop_gradients(
        &mut self,
        assigned_gradients: &mut Vec<AssignedInfo>,
        selectors: &mut Vec<LoopSelectorInfo>
    )
    {
        let mut new_names: Vec<(DiffValue, DiffValue, &str)> = Vec::new();

        self.recording_operations.iter().for_each(|op|
        {
            if let Op::Loop{ops, index: loop_index, ..} = op
            {
                let mut reachable_next_loop: HashSet<DiffValue> = HashSet::new();

                loop
                {
                    let reachable_count = reachable_next_loop.len();

                    ops.iter().for_each(|op|
                    {
                        match op
                        {
                            Op::GetOtherSelectorValue{output, ..} =>
                            {
                                reachable_next_loop.insert(output.as_value().into());
                            }
                            Op::GetOtherSelectorTensor{output, ..} =>
                            {
                                reachable_next_loop.insert(output.as_value().into());
                            },
                            x =>
                            {
                                let mut influenced = Vec::new();
                                x.for_args(|arg| influenced.push(arg.as_value()));
                                x.for_outputs(|output| influenced.push(output.as_value()));

                                if reachable_next_loop.iter().any(|reachable| influenced.contains(reachable))
                                {
                                    reachable_next_loop.extend(influenced);
                                }
                            }
                        }
                    });

                    if reachable_count == reachable_next_loop.len()
                    {
                        break;
                    }
                }

                let mut zero_out = |gradient_operations: &mut Vec<_>, output: DiffValue|
                {
                    if assigned_gradients.iter().any(|x| x.value == output)
                    {
                        return;
                    }

                    let id = GradientOperationIndex(gradient_operations.len());

                    let op = match output
                    {
                        DiffValue::Tensor(t_output) => GradientOp::ZeroTensor(t_output),
                        DiffValue::Value(v_output) => GradientOp::ZeroValue(v_output),
                        DiffValue::OneHot(_) => unreachable!()
                    };

                    gradient_operations.push(op);

                    assigned_gradients.push(AssignedInfo{
                        value: output,
                        operation_index: id,
                        extra_operation_index: None,
                        loop_selected: Some(*loop_index)
                    });
                };

                let mut defined_inside = Vec::new();

                ops.iter().for_each(|op|
                {
                    if let Op::GetOtherSelectorValue{index, ..} | Op::GetOtherSelectorTensor{index, ..} = op
                    {
                        let other = self.phi_other_selectors_recording[index.0].other.expect("must be initialized");
                        let other = other.as_gradient().expect("must have a gradient");

                        let next = self.memory.new_diff_intermediate(other, |(a, b)| new_names.push((a, b, "_next")));

                        selectors.push(LoopSelectorInfo{
                            other,
                            next_total: next,
                            next_previous: next
                        });
                    }

                    op.for_outputs(|output|
                    {
                        if let Some(output) = output.as_gradient()
                        {
                            defined_inside.push(output);
                        }
                    });
                });

                ops.iter().for_each(|op|
                {
                    op.for_args(|arg_diff|
                    {
                        if let Some(arg) = arg_diff.as_gradient()
                        {
                            if !defined_inside.contains(&arg)
                            {
                                debug_assert!(
                                    reachable_next_loop.contains(&arg_diff.as_value()),
                                    "{} is not reachable: {:#?}",
                                    self.memory.format_variable(arg_diff.as_value()),
                                    reachable_next_loop.iter().map(|x| DebugStringRaw(self.memory.format_variable(*x))).collect::<Vec<_>>()
                                );

                                zero_out(&mut self.gradient_operations, arg);
                            }
                        }
                    });
                });
            }
        });

        new_names.into_iter().for_each(|(value, inherit, suffix)|
        {
            match value
            {
                DiffValue::Value(value) => self.name_value_suffix(value, inherit.into_value(), suffix),
                DiffValue::Tensor(value) => self.name_tensor_suffix(value, inherit.into_tensor(), suffix),
                DiffValue::OneHot(_) => unreachable!()
            }
        });
    }

    fn resolve_stack_values(&mut self, used_stack_values_unsorted: Vec<UsedStackValueInfo>)
    {
        fn position_of_target(gradient_operations: &[StandardGradientOp], target: DiffValue) -> GradientOperationIndex
        {
            GradientOperationIndex(gradient_operations.iter().position(|op|
            {
                op.is_any_arg(|x| x == target)
            }).expect("pop argument must exist"))
        }

        let used_stack_values = {
            let mut used_stack_values = used_stack_values_unsorted;
            used_stack_values.sort_by_key(|x| position_of_target(&self.gradient_operations, x.target).0);

            used_stack_values
        };

        used_stack_values.iter().cloned().for_each(|UsedStackValueInfo{loop_index, source, ..}|
        {
            let loop_info = &mut self.loops[loop_index.0];
            loop_info.used_values.push(source);

            if let Some(source_loop) = loop_info.gradient_of_loop
            {
                self.loops[source_loop.0].used_values.push(source);
            }
        });

        let pushed_ordered: Vec<Vec<_>> = {
            (0..self.loops.len()).map(|current_loop_index| -> Vec<_>
            {
                self.loops[current_loop_index].defined_values.iter().filter(|defined_value|
                {
                    used_stack_values.iter().any(|info|
                    {
                        info.loop_index == LoopIndex(current_loop_index) && info.source == **defined_value
                    })
                }).cloned().collect()
            }).collect()
        };

        let mut popped = Vec::new();

        fn pop_stack_value(
            this: &mut OperationsRecorder,
            popped: &mut Vec<DiffValue>,
            used_stack_values: &[UsedStackValueInfo],
            selected_stack_value: usize,
            pop_op_index: GradientOperationIndex
        )
        {
            let UsedStackValueInfo{loop_index, source, target} = used_stack_values[selected_stack_value];

            let pop_op: StandardGradientOp = match target
            {
                DiffValue::Value(output) =>
                {
                    this.name_value_suffix(output, source.into_value(), "_loop");

                    GradientOp::PopStackValue{loop_index, output}
                },
                DiffValue::Tensor(output) =>
                {
                    this.name_tensor_suffix(output, source.into_tensor(), "_loop");

                    GradientOp::PopStackTensor{loop_index, output}
                },
                DiffValue::OneHot(_) => unimplemented!()
            };

            this.gradient_operations.insert(pop_op_index.0, pop_op);

            popped.push(source);

            let this_pair = (source, target);

            this.loops[loop_index.0].expected_pairs.push(this_pair);
        }

        let mut current_used_index = 0;
        pushed_ordered.iter().enumerate().rev().for_each(|(current_loop_index, pushes)|
        {
            pushes.iter().rev().for_each(|defined_value|
            {
                debug_assert!(!popped.contains(defined_value));

                let index = used_stack_values.iter().position(|info|
                {
                    info.loop_index == LoopIndex(current_loop_index) && info.source == *defined_value
                }).expect("must be a defined value");

                let pop_op_index = position_of_target(&self.gradient_operations, used_stack_values[current_used_index].target);

                pop_stack_value(self, &mut popped, &used_stack_values, index, pop_op_index);

                if index == current_used_index
                {
                    while popped.contains(&used_stack_values[current_used_index].source)
                    {
                        current_used_index += 1;

                        if current_used_index == used_stack_values.len()
                        {
                            return;
                        }
                    }
                } else
                {
                    debug_assert!(index > current_used_index)
                }
            });
        });

        debug_assert_eq!(popped.len(), popped.iter().cloned().collect::<HashSet<_>>().len());

        debug_assert_eq!(popped.len(), used_stack_values.len());
    }

    pub fn gradient(&mut self, respect: DiffWrapper)
    {
        self.gradient_with::<()>(respect, None);
    }

    pub fn gradient_with<O: Optimizer>(
        &mut self,
        respect: DiffWrapper,
        optimizer: Option<Rc<RefCell<OptimizerInfo<O, O::WeightParam<OptimizerInfoPtr>>>>>
    )
    where
        OptimizerInfo<O, O::WeightParam<OptimizerInfoPtr>>: OptimizerInterface
    {
        debug_assert_eq!(self.state, RecorderState::AwaitingGradient);

        self.set_ones(respect);

        {
            let mut assigned_gradients = Vec::new();
            let mut selectors = Vec::new();

            self.scan_out_loop_gradients(&mut assigned_gradients, &mut selectors);
            self.calculate_kept_inside();

            let mut used_stack_values = Vec::new();

            for op_index in (0..self.recording_operations.len()).rev()
            {
                let op = self.recording_operations[op_index].clone();

                self.calculate_gradient(
                    &mut assigned_gradients,
                    &mut selectors,
                    &mut None,
                    &mut used_stack_values,
                    &[],
                    op,
                    None
                );
            }

            self.resolve_stack_values(used_stack_values);
        }

        self.combine_zero_outs();

        if let Some(optimizer) = optimizer
        {
            RefCell::borrow(&optimizer).add_operations(self);

            self.optimizer = Some(optimizer);
        }

        self.recording_operations = Vec::new();

        self.state = RecorderState::AwaitingResolve;
    }

    fn optimize_operations(&mut self)
    {
        self.remove_unused_pushes();

        self.copy_coalesce();

        while self.combine_sequential_operations() {}

        self.copy_reuse_conflicts();
    }

    fn calculate_gradient(
        &mut self,
        mut assigned_gradients: &mut Vec<AssignedInfo>,
        selectors: &mut Vec<LoopSelectorInfo>,
        intermediate_selector: &mut Option<PhiOtherSelectorIndex>,
        used_stack_values: &mut Vec<UsedStackValueInfo>,
        loop_inputs: &[(InputTypePtr, InputTypePtr)],
        op: Op,
        inside_loop: Option<LoopIndex>
    )
    {
        let mut add_gradient_operation = |this: &mut Self, selectors: &mut Vec<LoopSelectorInfo>, gradient_op: StandardGradientOp|
        {
            let make_new = |this: &mut Self, x: DiffValue| -> DiffValue
            {
                if let DiffValue::Tensor(x) = x
                {
                    let shape = this.memory.tensor_shape_value(x);

                    DiffValue::Tensor(this.memory.new_tensor_index(shape))
                } else
                {
                    DiffValue::Value(this.memory.new_value_index())
                }
            };

            let gradient_op = if let Some(inside_loop) = inside_loop
            {
                gradient_op.map_args(|arg|
                {
                    if let Some((_source_input, gradient_input)) = loop_inputs.iter().find(|(source_input, _)|
                    {
                        DiffValue::from(*source_input) == arg
                    })
                    {
                        return DiffValue::from(*gradient_input);
                    }

                    if this.loops[inside_loop.0].defined_values.contains(&arg)
                    {
                        if let Some(info) = used_stack_values.iter().find(|x| x.source == arg && x.loop_index == inside_loop)
                        {
                            info.target
                        } else
                        {
                            let loop_intermediate = make_new(this, arg);

                            used_stack_values.push(UsedStackValueInfo{
                                loop_index: inside_loop,
                                source: arg,
                                target: loop_intermediate
                            });

                            loop_intermediate
                        }
                    } else
                    {
                        arg
                    }
                })
            } else
            {
                gradient_op
            };

            let handle_output = |this: &mut Self, new_out: &mut Option<DiffValue>, x: DiffValue| -> DiffValue
            {
                let new_value = make_new(this, x);

                *new_out = Some(new_value);

                new_value
            };

            let assigned_insert = |
                assigned_gradients: &mut Vec<AssignedInfo>,
                operation_index: GradientOperationIndex,
                value: DiffValue
            |
            {
                assigned_gradients.push(AssignedInfo{
                    value,
                    operation_index,
                    extra_operation_index: None,
                    loop_selected: None
                });
            };

            let simple_insert = |this: &mut Self, assigned_gradients: &mut Vec<AssignedInfo>, op: StandardGradientOp|
            {
                let this_op_index = GradientOperationIndex(this.gradient_operations.len());
                this.gradient_operations.push(op.clone());

                op.for_outputs(|output|
                {
                    assigned_insert(assigned_gradients, this_op_index, output);
                });
            };

            let mut add_selector = |this: &mut Self| -> PhiOtherSelectorIndex
            {
                intermediate_selector.unwrap_or_else(||
                {
                    let selector_index = PhiOtherSelectorIndex(this.memory.phi_other_selectors_values.len());
                    this.memory.phi_other_selectors_values.push(PhiOtherSelectorValue{
                        loop_index: inside_loop.expect("must only be called inside a loop"),
                        is_set: false
                    });

                    *intermediate_selector = Some(selector_index);

                    selector_index
                })
            };

            let gradient_op = if let Some(this_selector) = selectors.iter().find(|info|
            {
                gradient_op.is_any_arg(|x| x == info.other)
            })
            {
                let selector_index = add_selector(this);

                let new_gradient_op = match gradient_op
                {
                    GradientOp::Copy{src, dst} =>
                    {
                        GradientOp::GetOtherSelectorTensor{
                            info: selector_index,
                            first: src,
                            other: this_selector.next_total.into_tensor(),
                            output: dst
                        }
                    },
                    GradientOp::CopyScalar{src, dst} =>
                    {
                        GradientOp::GetOtherSelectorValue{
                            info: selector_index,
                            first: src,
                            other: this_selector.next_total.into_value(),
                            output: dst
                        }
                    },
                    x => unimplemented!("only add selectors work rn: {x:?}")
                };

                let mut outputs_count = 0;
                gradient_op.for_outputs(|_output| outputs_count += 1);

                debug_assert_eq!(outputs_count, 1);

                new_gradient_op
            } else
            {
                gradient_op
            };

            let mut sum_gradients = |
                info: &mut AssignedInfo,
                gradient_op: StandardGradientOp,
                output: DiffValue
            |
            {
                let previous_op = this.gradient_operations[info.operation_index.0].clone();

                let mut old_previous_op_output = None;

                let mut lhs = None;

                let new_previous_op = previous_op.clone().map_outputs(|x|
                {
                    if x == output
                    {
                        debug_assert!(lhs.is_none());

                        old_previous_op_output = Some(x);

                        handle_output(this, &mut lhs, x)
                    } else
                    {
                        x
                    }
                });

                debug_assert!(
                    lhs.is_some(),
                    "{:?} must have an output {}",
                    NotationGradientOp::from_nameable(&this.memory, this.gradient_operations[info.operation_index.0].clone()),
                    this.memory.format_variable(output)
                );

                let mut rhs = None;
                let mut selector_rhs = None;

                let mut new_extra_operation_index = None;

                let is_inside_selected_loop = inside_loop.map(|inside_loop|
                {
                    info.loop_selected == this.loops[inside_loop.0].gradient_of_loop
                }).unwrap_or(false);

                let needs_to_add_selector = is_inside_selected_loop && info.extra_operation_index.is_none();

                let new_op = gradient_op.map_outputs(|x|
                {
                    if x != output
                    {
                        return x;
                    }

                    debug_assert!(rhs.is_none());

                    let new_output = handle_output(this, &mut rhs, x);

                    if needs_to_add_selector
                    {
                        let selector_index = add_selector(this);

                        let state = make_new(this, x);

                        let op = if matches!(x, DiffValue::Tensor(_))
                        {
                            GradientOp::GetOtherSelectorTensor{
                                info: selector_index,
                                first: lhs.unwrap().into_tensor(),
                                other: output.into_tensor(),
                                output: state.into_tensor()
                            }
                        } else
                        {
                            GradientOp::GetOtherSelectorValue{
                                info: selector_index,
                                first: lhs.unwrap().into_value(),
                                other: output.into_value(),
                                output: state.into_value()
                            }
                        };

                        let selector_operation_index = GradientOperationIndex(this.gradient_operations.len());
                        this.gradient_operations.push(op);

                        new_extra_operation_index = Some(selector_operation_index);

                        selector_rhs = Some(state);
                    }

                    new_output
                });

                let add_lhs = if needs_to_add_selector
                {
                    selector_rhs.unwrap()
                } else
                {
                    lhs.unwrap()
                };

                let add_rhs = rhs.unwrap();

                if let Some(extra_operation_index) = info.extra_operation_index
                {
                    if !is_inside_selected_loop
                    {
                        // for selector args
                        let new_extra = this.gradient_operations[extra_operation_index.0].clone().map_args(|arg|
                        {
                            if arg == old_previous_op_output.unwrap()
                            {
                                lhs.unwrap()
                            } else
                            {
                                arg
                            }
                        });

                        this.gradient_operations[extra_operation_index.0] = new_extra;
                    }
                }

                this.gradient_operations[info.operation_index.0] = new_previous_op;

                match new_op
                {
                    GradientOp::OtherSelectorTensorGradient{index, first, other, src} if DiffValue::Tensor(first) == add_rhs =>
                    {
                        let add_output = make_new(this, output).into_tensor();

                        let jump_info = JumpInfo::JumpOverNext(inside_loop.unwrap(), Box::new(GradientOp::Add{
                            lhs: add_lhs.into_tensor(),
                            rhs: src,
                            output: add_output
                        }));

                        this.gradient_operations.push(GradientOp::JumpIf(JumpCondition::IfNotLast, jump_info));

                        this.gradient_operations.push(GradientOp::Copy{
                            dst: other,
                            src
                        });

                        let new_id = this.gradient_operations.len();

                        this.gradient_operations.push(GradientOp::GetOtherSelectorTensor{
                            info: index,
                            output: output.into_tensor(),
                            first: add_lhs.into_tensor(),
                            other: add_output
                        });

                        info.operation_index = GradientOperationIndex(new_id);
                        info.extra_operation_index = new_extra_operation_index;

                        return;
                    },
                    _ => ()
                }

                let new_id = {
                    let skip_conditional = match previous_op
                    {
                        GradientOp::GradientSelectAddTensor{index, other, ..} if DiffValue::Tensor(other) == output => Some(index),
                        _ => None
                    };

                    this.gradient_operations.push(new_op);

                    let add_op = |output: DiffValue| -> StandardGradientOp
                    {
                        match output
                        {
                            DiffValue::Tensor(output) =>
                            {
                                GradientOp::Add{lhs: add_lhs.into_tensor(), rhs: add_rhs.into_tensor(), output}
                            },
                            DiffValue::Value(output) =>
                            {
                                GradientOp::AddScalars{lhs: add_lhs.into_value(), rhs: add_rhs.into_value(), output}
                            },
                            DiffValue::OneHot(_) => unimplemented!()
                        }
                    };

                    if let Some(skip_conditional) = skip_conditional
                    {
                        let add_output = make_new(this, output);

                        let jump_info = JumpInfo::JumpOverNext(inside_loop.unwrap(), Box::new(add_op(add_output)));
                        this.gradient_operations.push(GradientOp::JumpIf(JumpCondition::IfNotLast, jump_info));

                        let new_id = this.gradient_operations.len();

                        this.gradient_operations.push(GradientOp::GetOtherSelectorTensor{
                            info: skip_conditional,
                            other: add_output.into_tensor(),
                            first: add_rhs.into_tensor(),
                            output: output.into_tensor()
                        });

                        new_id
                    } else
                    {
                        let new_id = this.gradient_operations.len();

                        this.gradient_operations.push(add_op(output));

                        new_id
                    }
                };

                info.operation_index = GradientOperationIndex(new_id);
                info.extra_operation_index = new_extra_operation_index;
            };

            let last_op_index = |this: &mut Self|
            {
                GradientOperationIndex(this.gradient_operations.len() - 1)
            };

            let mut overlaps = false;

            fn this_assigned<'a>(
                assigned_gradients: &'a mut Vec<AssignedInfo>,
                gradient_op: &StandardGradientOp
            ) -> (Option<(&'a mut AssignedInfo, DiffValue)>, usize)
            {
                let mut outputs_count = 0;

                (assigned_gradients.iter_mut().find_map(|info|
                {
                    outputs_count = 0;

                    let mut is_assigned = None;
                    gradient_op.for_outputs(|output|
                    {
                        outputs_count += 1;

                        if info.value == output
                        {
                            debug_assert!(is_assigned.is_none());

                            is_assigned = Some(output);
                        }
                    });

                    is_assigned.map(|output| (info, output))
                }), outputs_count)
            }

            if let (Some((info, output)), outputs_count) = this_assigned(&mut assigned_gradients, &gradient_op)
            {
                overlaps = true;

                sum_gradients(info, gradient_op.clone(), output);

                if outputs_count > 1
                {
                    let operation_index = last_op_index(this);

                    gradient_op.for_outputs(|this_output|
                    {
                        if this_output != output
                        {
                            assigned_insert(assigned_gradients, operation_index, this_output);
                        }
                    });
                }
            } else
            {
                simple_insert(this, assigned_gradients, gradient_op.clone());
            }

            if inside_loop.is_some()
            {
                if let Some(this_selector) = selectors.iter_mut().find(|info|
                {
                    let mut any_outputs_match = false;
                    gradient_op.for_outputs(|output| if output == info.other { any_outputs_match = true; });

                    any_outputs_match
                })
                {
                    debug_assert!(!overlaps);

                    let last_operation_index = last_op_index(this);

                    let selector_index = add_selector(this);

                    let mut new_names = Vec::new();

                    let other = this_selector.other;
                    let total = this.memory.new_diff_intermediate(other, |(a, b)| new_names.push((a, b, "_total")));

                    let next = this_selector.next_previous;
                    this_selector.next_total = total;

                    let temp = this.memory.new_diff_intermediate(other, |(a, b)| new_names.push((a, b, "_temp")));

                    let add_op = match other
                    {
                        DiffValue::Value(_) =>
                        {
                            GradientOp::GradientSelectAddValue{
                                index: selector_index,
                                first: other.into_value(),
                                other: total.into_value(),
                                src: temp.into_value(),
                                added: next.into_value()
                            }
                        },
                        DiffValue::Tensor(_) =>
                        {
                            GradientOp::GradientSelectAddTensor{
                                index: selector_index,
                                first: other.into_tensor(),
                                other: total.into_tensor(),
                                src: temp.into_tensor(),
                                added: next.into_tensor()
                            }
                        },
                        DiffValue::OneHot(_) => unimplemented!()
                    };

                    this.gradient_operations[last_operation_index.0] = gradient_op.clone().map_outputs(|output|
                    {
                        if output == other
                        {
                            temp
                        } else
                        {
                            output
                        }
                    });

                    let this_operation_index = this.gradient_operations.len();
                    this.gradient_operations.push(add_op);

                    new_names.into_iter().for_each(|(value, inherit, suffix): (DiffValue, DiffValue, &str)|
                    {
                        match value
                        {
                            DiffValue::Value(value) => this.name_value_suffix(value, inherit.into_value(), suffix),
                            DiffValue::Tensor(value) => this.name_tensor_suffix(value, inherit.into_tensor(), suffix),
                            DiffValue::OneHot(_) => unimplemented!()
                        }
                    });

                    if let (Some((assigned_info, _)), _) = this_assigned(&mut assigned_gradients, &gradient_op)
                    {
                        assigned_info.operation_index = GradientOperationIndex(this_operation_index);
                    }
                }
            }
        };

        macro_rules! gradient_or_return
        {
            ($value:expr) =>
            {
                if let Some(gradient) = $value.gradient { gradient } else { return; }
            }
        }

        match op
        {
            Op::CopyScalar{src, dst} =>
            {
                let gradient = gradient_or_return!(dst);

                if let Some(src_gradient) = src.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::CopyScalar{src: gradient, dst: src_gradient});
                }
            },
            Op::Copy{src, dst} =>
            {
                let gradient = gradient_or_return!(dst);

                if let Some(src_gradient) = src.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::Copy{src: gradient, dst: src_gradient});
                }
            },
            Op::ZeroTensor(_) => (),
            Op::Fill{..} => unimplemented!(),
            Op::BatchReplicate{src, dst} =>
            {
                let gradient = gradient_or_return!(dst);

                if let Some(src_gradient) = src.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::SumBatch{value: gradient, scalar: 1.0, output: src_gradient});
                }
            },
            Op::Dropout{value, probability, seed_index, output} =>
            {
                let gradient = gradient_or_return!(output);

                if let Some(value_gradient) = value.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::Dropout{value: gradient, probability, seed_index, output: value_gradient});
                }
            },
            Op::Add{lhs, output, ..}
            | Op::AddScalar{lhs, output, ..} =>
            {
                let gradient = gradient_or_return!(output);

                if let Some(lhs_gradient) = lhs.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::Copy{src: gradient, dst: lhs_gradient});
                }

                if let Op::Add{rhs, ..} = op
                {
                    if let Some(rhs_gradient) = rhs.as_gradient()
                    {
                        if self.memory.tensor_shape(rhs_gradient).is_batched_scalar()
                        {
                            if self.memory.tensor_shape(gradient).is_batched_scalar()
                            {
                                add_gradient_operation(self, selectors, GradientOp::Copy{src: gradient, dst: rhs_gradient});
                            } else
                            {
                                add_gradient_operation(self, selectors, GradientOp::SumTensor{value: gradient, output: rhs_gradient});
                            }
                        } else
                        {
                            add_gradient_operation(self, selectors, GradientOp::Copy{src: gradient, dst: rhs_gradient});
                        }
                    }
                } else if let Op::AddScalar{..} = op
                {
                    ()
                } else
                {
                    unreachable!()
                }
            },
            Op::AddScalars{lhs, rhs, output} =>
            {
                let gradient = gradient_or_return!(output);

                if let Some(lhs_gradient) = lhs.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::CopyScalar{src: gradient, dst: lhs_gradient});
                }

                if let Some(rhs_gradient) = rhs.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::CopyScalar{src: gradient, dst: rhs_gradient});
                }
            },
            Op::Sub{rhs, output, ..}
            | Op::SubFromScalar{rhs, output, ..} =>
            {
                let gradient = gradient_or_return!(output);

                if let Op::Sub{lhs, ..} = op
                {
                    if let Some(lhs_gradient) = lhs.as_gradient()
                    {
                        if self.memory.tensor_shape(lhs_gradient).is_batched_scalar()
                        {
                            if self.memory.tensor_shape(gradient).is_batched_scalar()
                            {
                                add_gradient_operation(self, selectors, GradientOp::Copy{src: gradient, dst: lhs_gradient});
                            } else
                            {
                                add_gradient_operation(self, selectors, GradientOp::SumTensor{value: gradient, output: lhs_gradient});
                            }
                        } else
                        {
                            add_gradient_operation(self, selectors, GradientOp::Copy{src: gradient, dst: lhs_gradient});
                        }
                    }
                } else if let Op::SubFromScalar{..} = op
                {
                    ()
                } else
                {
                    unreachable!()
                }

                if let Some(rhs_gradient) = rhs.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::MulScalar{lhs: gradient, rhs: -1.0, output: rhs_gradient});
                }
            },
            Op::MulScalars{lhs, rhs, output} =>
            {
                let gradient = gradient_or_return!(output);

                if let Some(lhs_gradient) = lhs.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::MulScalars{lhs: rhs.as_value(), rhs: gradient, output: lhs_gradient});
                }

                if let Some(rhs_gradient) = rhs.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::MulScalars{lhs: lhs.as_value(), rhs: gradient, output: rhs_gradient});
                }
            },
            Op::MulComponentwise{lhs, output, ..}
            | Op::MulScalar{lhs, output, ..} =>
            {
                let gradient = gradient_or_return!(output);

                if let Some(lhs_gradient) = lhs.as_gradient()
                {
                    if let Op::MulComponentwise{rhs, ..} = op
                    {
                        add_gradient_operation(self, selectors, GradientOp::MulComponentwise{lhs: rhs.as_value(), rhs: gradient, output: lhs_gradient});
                    } else if let Op::MulScalar{rhs, ..} = op
                    {
                        add_gradient_operation(self, selectors, GradientOp::MulScalar{lhs: gradient, rhs, output: lhs_gradient});
                    } else
                    {
                        unreachable!()
                    }
                }

                if let Op::MulComponentwise{rhs, ..} = op
                {
                    if let Some(rhs_gradient) = rhs.as_gradient()
                    {
                        if self.memory.tensor_shape(rhs_gradient).is_batched_scalar()
                        {
                            add_gradient_operation(self, selectors, GradientOp::Dot{lhs: lhs.as_value(), rhs: gradient, output: rhs_gradient});
                        } else
                        {
                            add_gradient_operation(
                                self,
                                selectors,
                                GradientOp::MulComponentwise{lhs: lhs.as_value(), rhs: gradient, output: rhs_gradient}
                            );
                        }
                    }
                }
            },
            Op::SumTensor{..} => unimplemented!(),
            Op::MaxTensor{..} => unimplemented!(),
            Op::Dot{..} => unimplemented!(),
            Op::Pow{lhs, power, output} =>
            {
                let gradient = gradient_or_return!(output);

                let shape = self.memory.tensor_shape_value(lhs.as_value());

                if let Some(lhs_gradient) = lhs.as_gradient()
                {
                    let pow_d_lhs = self.memory.new_tensor_index(shape.clone());
                    self.gradient_operations.push(GradientOp::Pow{lhs: lhs.as_value(), power: (power - 1) as u32, output: pow_d_lhs});

                    let pow_d = self.memory.new_tensor_index(shape);
                    self.gradient_operations.push(GradientOp::MulScalar{lhs: pow_d_lhs, rhs: power as f32, output: pow_d});

                    add_gradient_operation(self, selectors, GradientOp::MulComponentwise{lhs: pow_d, rhs: gradient, output: lhs_gradient});
                }
            },
            Op::Sigmoid{value, output} =>
            {
                // sigmoid(x) * (1.0 - sigmoid(x))
                let gradient = gradient_or_return!(output);

                if let Some(value_gradient) = value.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::SigmoidDiff{value: output.as_value(), gradient, output: value_gradient});
                }
            },
            Op::Tanh{value, output} =>
            {
                // 1 - tanh^2(x)
                let gradient = gradient_or_return!(output);

                if let Some(value_gradient) = value.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::TanhDiff{value: output.as_value(), gradient, output: value_gradient});
                }
            },
            Op::Relu{value, output} =>
            {
                let gradient = gradient_or_return!(output);

                if let Some(value_gradient) = value.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::ReluDiff{value: value.as_value(), gradient, output: value_gradient});
                }
            },
            Op::LeakyRelu{value, output} =>
            {
                let gradient = gradient_or_return!(output);

                if let Some(value_gradient) = value.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::LeakyReluDiff{value: value.as_value(), gradient, output: value_gradient});
                }
            },
            Op::GaussianRelu{value, output} =>
            {
                let gradient = gradient_or_return!(output);

                if let Some(value_gradient) = value.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::GaussianReluDiff{value: value.as_value(), gradient, output: value_gradient});
                }
            },
            Op::SoftmaxCrossEntropy{values, targets, softmaxed_output, output} =>
            {
                let gradient = gradient_or_return!(output);

                if let Some(values_gradient) = values.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::SoftmaxCrossEntropyDiff{
                        softmaxed_values: softmaxed_output.as_value(),
                        gradient,
                        targets: targets.clone(),
                        output: values_gradient
                    });
                }
            },
            Op::Matmulv{lhs, rhs, output} =>
            {
                let gradient = gradient_or_return!(output);

                if let Some(lhs_gradient) = lhs.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::OuterProduct{lhs: gradient, rhs: rhs.as_value(), output: lhs_gradient});
                }

                if let Some(rhs_gradient) = rhs.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::MatmulvTransposed{lhs: lhs.as_value(), rhs: gradient, output: rhs_gradient});
                }
            },
            Op::MatmulvAdd{lhs, rhs, added, output} =>
            {
                let gradient = gradient_or_return!(output);

                if let Some(lhs_gradient) = lhs.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::OuterProduct{lhs: gradient, rhs: rhs.as_value(), output: lhs_gradient});
                }

                if let Some(rhs_gradient) = rhs.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::MatmulvTransposed{lhs: lhs.as_value(), rhs: gradient, output: rhs_gradient});
                }

                if let Some(added_gradient) = added.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::Copy{src: gradient, dst: added_gradient});
                }
            },
            Op::MatmulOneHotv{lhs, rhs, output} =>
            {
                let gradient = gradient_or_return!(output);

                if let Some(lhs_gradient) = lhs.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::OuterProductOneHot{lhs: gradient, rhs: rhs, output: lhs_gradient});
                }
            },
            Op::MatmulOneHotvAdd{lhs, rhs, added, output} =>
            {
                let gradient = gradient_or_return!(output);

                if let Some(lhs_gradient) = lhs.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::OuterProductOneHot{lhs: gradient, rhs: rhs, output: lhs_gradient});
                }

                if let Some(added_gradient) = added.as_gradient()
                {
                    add_gradient_operation(self, selectors, GradientOp::Copy{src: gradient, dst: added_gradient});
                }
            },
            Op::OuterProduct{..} => unimplemented!(),
            Op::OuterProductOneHot{..} => unimplemented!(),
            Op::SetOtherSelector(index) =>
            {
                let gradient_index = self.phi_other_selectors_recording[index.0].gradient_index.expect("must be initialized");

                self.gradient_operations.push(GradientOp::SetOtherSelectorIfLast{
                    loop_index: self.memory.phi_other_selectors_values[gradient_index.0].loop_index,
                    selector_index: gradient_index
                });
            },
            Op::GetOtherSelectorValue{index, ..}
            | Op::GetOtherSelectorTensor{index, ..} =>
            {
                let this_selector = &self.phi_other_selectors_recording[index.0];
                let gradient_index = this_selector.gradient_index.expect("must be initialized");

                let output: DiffWrapper = match op
                {
                    Op::GetOtherSelectorValue{output, ..} => output.into(),
                    Op::GetOtherSelectorTensor{output, ..} => output.into(),
                    _ => unreachable!()
                };

                if let Some(output_gradient) = output.as_gradient()
                {
                    let first = {
                        let first = this_selector.first;

                        first.as_gradient().unwrap_or_else(||
                        {
                            panic!("selector first ({}) must have a gradient", self.memory.format_variable(first.as_value()))
                        })
                    };

                    let other = this_selector.other.expect("must be initialized").as_gradient().expect("selectors must have a gradient");

                    let next_output = selectors.iter()
                        .find(|x| x.other == other)
                        .expect("must be a registered selector")
                        .next_previous.clone();

                    let gradient_op = match op
                    {
                        Op::GetOtherSelectorValue{..} =>
                        {
                            GradientOp::OtherSelectorValueGradient{
                                index: gradient_index,
                                first: first.into_value(),
                                other: next_output.into_value(),
                                src: output_gradient.into_value()
                            }
                        },
                        Op::GetOtherSelectorTensor{..} =>
                        {
                            GradientOp::OtherSelectorTensorGradient{
                                index: gradient_index,
                                first: first.into_tensor(),
                                other: next_output.into_tensor(),
                                src: output_gradient.into_tensor()
                            }
                        },
                        _ => unreachable!()
                    };

                    add_gradient_operation(self, selectors, gradient_op);
                }
            },
            Op::Loop{index, inputs, ops} =>
            {
                let gradient_loop_index = LoopIndex(self.loops.len());

                self.loops.push(LoopInfo{
                    reversed: true,
                    gradient_of_loop: Some(index),
                    kept_inside: Vec::new(),
                    ..self.loops[index.0].clone()
                });

                self.loops[index.0].loops_gradient = Some(gradient_loop_index);

                ops.iter().for_each(|op|
                {
                    if let Op::SetOtherSelector(phi_selector_index) = op
                    {
                        let this_selector = &mut self.phi_other_selectors_recording[phi_selector_index.0];

                        let new_index = PhiOtherSelectorIndex(self.memory.phi_other_selectors_values.len());
                        self.memory.phi_other_selectors_values.push(PhiOtherSelectorValue{
                            loop_index: gradient_loop_index,
                            is_set: false
                        });

                        this_selector.gradient_index = Some(new_index);
                    }
                });

                let gradient_inputs: Vec<_> = inputs.iter().map(|x|
                {
                    match x
                    {
                        InputTypePtr::Normal(tensor) =>
                        {
                            let shape = self.memory.tensor_shape(*tensor);

                            let gradient_input = self.new_tensor_no_gradient(shape).as_value();
                            self.name_tensor_suffix(gradient_input, *tensor, "_grad");

                            #[cfg(debug_assertions)]
                            {
                                self.memory.set_tensors_check.push(gradient_input.into());
                            }

                            InputTypePtr::Normal(gradient_input)
                        },
                        InputTypePtr::OneHot(one_hot) =>
                        {
                            let one_hot = &self.memory.one_hot_layers[one_hot.0];
                            InputTypePtr::OneHot(self.new_one_hot(one_hot.count, one_hot.layer_size, one_hot.batch_size))
                        }
                    }
                }).collect();

                let input_replacements: Vec<(_, _)> = inputs.iter().cloned().zip(gradient_inputs.iter().cloned()).collect();

                self.gradient_operations.push(GradientOp::Jump(JumpInfo::JumpTo{inputs: gradient_inputs.clone(), index: gradient_loop_index}));

                let gradient_operations_start = self.gradient_operations.len();
                ops.into_iter().rev().for_each(|op|
                {
                    self.calculate_gradient(
                        assigned_gradients,
                        selectors,
                        intermediate_selector,
                        used_stack_values,
                        &input_replacements,
                        op,
                        Some(gradient_loop_index)
                    );
                });

                {
                    let mut defined_values: Vec<_> = used_stack_values.iter().map(|x| x.target).collect();

                    let gradient_ops = &self.gradient_operations[gradient_operations_start..];
                    gradient_ops.iter().for_each(|op|
                    {
                        op.for_outputs(|out| defined_values.push(out));
                    });

                    gradient_ops.iter().for_each(|op|
                    {
                        let mut handle_arg = |arg: DiffValue|
                        {
                            if !defined_values.contains(&arg)
                            {
                                let kept_inside = &mut self.loops[gradient_loop_index.0].kept_inside;

                                if !kept_inside.contains(&arg)
                                {
                                    kept_inside.push(arg);
                                }
                            }
                        };

                        match op
                        {
                            GradientOp::GetOtherSelectorTensor{other, ..} => handle_arg((*other).into()),
                            GradientOp::GetOtherSelectorValue{other, ..} => handle_arg((*other).into()),
                            op => op.for_args(handle_arg)
                        }
                    });
                }

                if let Some(intermediate_selector_index) = intermediate_selector.take()
                {
                    self.gradient_operations.push(GradientOp::SetOtherSelector(intermediate_selector_index));
                }

                self.gradient_operations.push(GradientOp::Jump(JumpInfo::JumpFrom(gradient_loop_index)));
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OneHotIndex(usize);

#[allow(dead_code)]
impl OneHotIndex
{
    pub fn undefined() -> Self { Self(usize::MAX) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorPtr(usize);

#[allow(dead_code)]
impl TensorPtr
{
    pub fn from_raw(x: usize) -> Self { Self(x) }

    pub fn undefined() -> Self { Self(usize::MAX) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShapedTensorIndex
{
    index: TensorIndex,
    shape: TensorShape
}

impl ShapedTensorIndex
{
    pub fn undefined() -> Self
    {
        Self{
            index: TensorIndex::undefined(),
            shape: TensorShape{rows: 0, columns: 0, batch_size: 0}
        }
    }

    pub fn shape(&self) -> TensorShape
    {
        self.shape
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorIndex(usize);

impl From<ShapedTensorIndex> for TensorIndex
{
    fn from(index: ShapedTensorIndex) -> Self
    {
        index.index
    }
}

#[allow(dead_code)]
impl TensorIndex
{
    pub fn from_raw(x: usize) -> Self { Self(x) }

    pub fn undefined() -> Self { Self(usize::MAX) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct TensorIndexRaw(usize);

impl TensorIndexRaw
{
    fn undefined() -> Self { TensorIndexRaw(usize::MAX) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ValueIndex(usize);

#[allow(dead_code)]
impl ValueIndex
{
    pub fn undefined() -> Self { Self(usize::MAX) }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffValueRaw
{
    Tensor(TensorIndex),
    Value(ValueIndex),
    OneHot(OneHotIndex)
}

impl From<TensorIndex> for DiffValueRaw
{
    fn from(index: TensorIndex) -> Self
    {
        Self::Tensor(index)
    }
}

impl From<ValueIndex> for DiffValueRaw
{
    fn from(index: ValueIndex) -> Self
    {
        Self::Value(index)
    }
}

impl From<OneHotIndex> for DiffValueRaw
{
    fn from(index: OneHotIndex) -> Self
    {
        Self::OneHot(index)
    }
}

impl From<InputType> for DiffValueRaw
{
    fn from(index: InputType) -> Self
    {
        match index
        {
            InputType::Normal(tensor) => Self::Tensor(tensor.into()),
            InputType::OneHot(one_hot) => Self::OneHot(one_hot)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DiffValue
{
    Tensor(TensorPtr),
    Value(ValueIndex),
    OneHot(OneHotIndex)
}

impl From<TensorPtr> for DiffValue
{
    fn from(index: TensorPtr) -> Self
    {
        Self::Tensor(index)
    }
}

impl From<ValueIndex> for DiffValue
{
    fn from(index: ValueIndex) -> Self
    {
        Self::Value(index)
    }
}

impl From<OneHotIndex> for DiffValue
{
    fn from(index: OneHotIndex) -> Self
    {
        Self::OneHot(index)
    }
}

impl From<InputTypePtr> for DiffValue
{
    fn from(input: InputTypePtr) -> Self
    {
        match input
        {
            InputTypePtr::Normal(x) => x.into(),
            InputTypePtr::OneHot(x) => x.into()
        }
    }
}

impl From<DiffWrapper> for DiffValue
{
    fn from(value: DiffWrapper) -> Self
    {
        match value
        {
            DiffWrapper::Tensor(DiffTensorPtr{index, ..}) => Self::Tensor(index),
            DiffWrapper::Value(DiffScalar{index, ..}) => Self::Value(index)
        }
    }
}

#[allow(dead_code)]
impl DiffValue
{
    fn into_tensor(self) -> TensorPtr
    {
        if let Self::Tensor(x) = self { x } else { panic!("into_tensor must be called on a tensor") }
    }

    fn into_value(self) -> ValueIndex
    {
        if let Self::Value(x) = self { x } else { panic!("into_value must be called on a value") }
    }

    fn into_one_hot(self) -> OneHotIndex
    {
        if let Self::OneHot(x) = self { x } else { panic!("into_one_hot must be called on a onehot") }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct LoopOperationIndex(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct GradientOperationIndex(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhiOtherSelectorIndex(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhiOtherSelectorRecordingIndex(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffTensorPtr
{
    index: TensorPtr,
    gradient: Option<TensorPtr>
}

#[allow(dead_code)]
impl DiffTensorPtr
{
    pub fn no_gradient(index: TensorPtr) -> Self
    {
        Self{
            index,
            gradient: None
        }
    }

    pub fn undefined() -> Self
    {
        Self{
            index: TensorPtr::undefined(),
            gradient: None
        }
    }

    pub fn is_undefined(&self) -> bool
    {
        *self == Self::undefined()
    }

    pub fn clear_gradient(&mut self)
    {
        self.gradient = None;
    }

    pub fn as_value(&self) -> TensorPtr
    {
        debug_assert_ne!(self.index, TensorPtr::undefined());

        self.index
    }

    pub fn as_gradient(&self) -> Option<TensorPtr>
    {
        self.gradient
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffTensor
{
    index: ShapedTensorIndex,
    gradient: Option<ShapedTensorIndex>
}

#[allow(dead_code)]
impl DiffTensor
{
    pub fn no_gradient(index: ShapedTensorIndex) -> Self
    {
        Self{
            index,
            gradient: None
        }
    }

    pub fn undefined() -> Self
    {
        Self{
            index: ShapedTensorIndex::undefined(),
            gradient: None
        }
    }

    pub fn as_value(&self) -> ShapedTensorIndex
    {
        debug_assert_ne!(self.index, ShapedTensorIndex::undefined());

        self.index
    }

    pub fn as_gradient(&self) -> Option<ShapedTensorIndex>
    {
        self.gradient
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffScalar
{
    index: ValueIndex,
    gradient: Option<ValueIndex>
}

#[allow(dead_code)]
impl DiffScalar
{
    pub fn undefined() -> Self
    {
        Self{
            index: ValueIndex(usize::MAX),
            gradient: None
        }
    }

    pub fn as_value(&self) -> ValueIndex
    {
        debug_assert_ne!(self.index, ValueIndex::undefined());

        self.index
    }

    pub fn as_gradient(&self) -> Option<ValueIndex>
    {
        self.gradient
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum DiffWrapper
{
    Tensor(DiffTensorPtr),
    Value(DiffScalar)
}

impl From<DiffTensorPtr> for DiffWrapper
{
    fn from(value: DiffTensorPtr) -> Self
    {
        Self::Tensor(value)
    }
}

impl From<DiffScalar> for DiffWrapper
{
    fn from(value: DiffScalar) -> Self
    {
        Self::Value(value)
    }
}

#[allow(dead_code)]
impl DiffWrapper
{
    fn into_value(self) -> DiffScalar
    {
        if let Self::Value(x) = self { x } else { panic!("called into_value on a non-value DiffWrapper") }
    }

    fn into_tensor(self) -> DiffTensorPtr
    {
        if let Self::Tensor(x) = self { x } else { panic!("called into_tensor on a non-tensor DiffWrapper") }
    }

    fn as_value(self) -> DiffValue
    {
        match self
        {
            Self::Value(x) => DiffValue::Value(x.as_value()),
            Self::Tensor(x) => DiffValue::Tensor(x.as_value())
        }
    }

    fn as_gradient(self) -> Option<DiffValue>
    {
        match self
        {
            Self::Value(x) => x.as_gradient().map(DiffValue::Value),
            Self::Tensor(x) => x.as_gradient().map(DiffValue::Tensor)
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum OwnedDiffValue
{
    Tensor(LayerType),
    Value(f32)
}

impl From<LayerType> for OwnedDiffValue
{
    fn from(x: LayerType) -> Self
    {
        Self::Tensor(x)
    }
}

impl From<f32> for OwnedDiffValue
{
    fn from(x: f32) -> Self
    {
        Self::Value(x)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JumpCondition
{
    IfLast,
    IfNotLast,
    IfFirst
}

#[derive(Clone)]
enum JumpInfo<I=InputTypePtr>
{
    JumpTo{inputs: Vec<I>, index: LoopIndex},
    JumpFrom(LoopIndex),
    JumpOverNext(LoopIndex, Box<StandardGradientOp>)
}

impl<I: Debug> Debug for JumpInfo<I>
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result
    {
        match self
        {
            Self::JumpTo{inputs, index} => write!(f, "id {}: {inputs:?}", index.0),
            Self::JumpFrom(index) => write!(f, "jump to id {}", index.0),
            Self::JumpOverNext(_, op) => write!(f, "jump over {op:?}")
        }
    }
}

impl<I> JumpInfo<I>
{
    fn map_inputs<F: FnMut(I) -> U, U>(self, f: F) -> JumpInfo<U>
    {
        match self
        {
            Self::JumpTo{inputs, index} => JumpInfo::JumpTo{inputs: inputs.into_iter().map(f).collect(), index},
            Self::JumpFrom(x) => JumpInfo::JumpFrom(x),
            Self::JumpOverNext(x, op) => JumpInfo::JumpOverNext(x, op)
        }
    }
}

struct NotationGradientOp<T, V, J, O, S>(GradientOp<T, V, J, O, S>);

impl<S> NotationGradientOp<DebugStringRaw, DebugStringRaw, JumpInfo<DebugStringRaw>, DebugStringRaw, S>
{
    #[allow(dead_code)]
    fn from_nameable(memory: &OperationsRecorderMemory, op: GradientOp<TensorPtr, ValueIndex, JumpInfo, OneHotIndex, S>) -> Self
    {
        Self(op.map(|t|
        {
            DebugStringRaw(memory.format_variable(t))
        }, |v|
        {
            DebugStringRaw(memory.format_variable(v))
        }, |jump_info|
        {
            jump_info.map_inputs(|input| DebugStringRaw(memory.format_variable(input)))
        }, |o|
        {
            DebugStringRaw(memory.format_variable(o))
        }, convert::identity))
    }
}

impl<T: Debug, V: Debug, J: Debug, O: Debug> Debug for NotationGradientOp<T, V, J, O, PhiOtherSelectorIndex>
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result
    {
        match &self.0
        {
            GradientOp::ZeroValue(dst) => write!(f, "{dst:?} ← 0"),
            GradientOp::ZeroTensor(dst) => write!(f, "{dst:?} ← 0"),
            GradientOp::Copy{src, dst} => write!(f, "{dst:?} ← {src:?}"),
            GradientOp::CopyScalar{src, dst} => write!(f, "{dst:?} ← {src:?}"),
            GradientOp::Add{lhs, rhs, output} => write!(f, "{output:?} ← {lhs:?} + {rhs:?}"),
            GradientOp::AddScalar{lhs, rhs, output} => write!(f, "{output:?} ← {lhs:?} + {rhs}"),
            GradientOp::AddScalars{lhs, rhs, output} => write!(f, "{output:?} ← {lhs:?} + {rhs:?}"),
            GradientOp::MulComponentwise{lhs, rhs, output} => write!(f, "{output:?} ← {lhs:?} ⊙ {rhs:?}"),
            GradientOp::MulComponentwiseAddInplace{lhs, rhs, added, output} => write!(f, "{output:?} ← {lhs:?} ⊙ {rhs:?} + {added:?}"),
            GradientOp::Tanh{value, output} => write!(f, "{output:?} ← tanh({value:?})"),
            GradientOp::TanhDiff{value, gradient, output} => write!(f, "{output:?} ← tanh'({value:?}) ⊙ {gradient:?}"),
            GradientOp::Sigmoid{value, output} => write!(f, "{output:?} ← σ({value:?})"),
            GradientOp::SigmoidDiff{value, gradient, output} => write!(f, "{output:?} ← σ'({value:?}) ⊙ {gradient:?}"),
            GradientOp::MulScalar{lhs, rhs, output} => write!(f, "{output:?} ← {lhs:?} ⋅ {rhs}"),
            GradientOp::Matmulv{lhs, rhs, output} => write!(f, "{output:?} ← {lhs:?} ⋅ {rhs:?}"),
            GradientOp::MatmulvTransposed{lhs, rhs, output} => write!(f, "{output:?} ← {lhs:?}ᵀ ⋅ {rhs:?}"),
            GradientOp::MatmulvTransposedAddInplace{lhs, rhs, added, output} => write!(f, "{output:?} ← {lhs:?}ᵀ ⋅ {rhs:?} + {added:?}"),
            GradientOp::MatmulvAddInplace{lhs, rhs, added, output} => write!(f, "{output:?} ← {lhs:?} ⋅ {rhs:?} + {added:?}"),
            GradientOp::MatmulOneHotv{lhs, rhs, output} => write!(f, "{output:?} ← {lhs:?} ⋅ {rhs:?} (one hot)"),
            GradientOp::MatmulOneHotvAddInplace{lhs, rhs, added, output} => write!(f, "{output:?} ← {lhs:?} ⋅ {rhs:?} (one hot) + {added:?}"),
            GradientOp::OuterProduct{lhs, rhs, output} => write!(f, "{output:?} ← {lhs:?} ⊗ {rhs:?}"),
            GradientOp::OuterProductAddInplace{lhs, rhs, added, output} => write!(f, "{output:?} ← {lhs:?} ⊗ {rhs:?} + {added:?}"),
            GradientOp::OuterProductOneHot{lhs, rhs, output} => write!(f, "{output:?} ← {lhs:?} ⊗ {rhs:?} (one hot)"),
            GradientOp::OuterProductOneHotAddInplace{lhs, rhs, added, output} => write!(f, "{output:?} ← {lhs:?} ⊗ {rhs:?} (one hot) + {added:?}"),
            GradientOp::SumTensor{value, output} => write!(f, "{output:?} ← ∑{value:?}"),
            GradientOp::GetOtherSelectorValue{info, first, other, output} => write!(f, "{output:?} ← {first:?} | {other:?} (id {})", info.0),
            GradientOp::GetOtherSelectorTensor{info, first, other, output} => write!(f, "{output:?} ← {first:?} | {other:?} (id {})", info.0),
            GradientOp::SetOtherSelector(info) => write!(f, "SetOtherSelector(id {})", info.0),
            GradientOp::OtherSelectorValueGradient{index, first, other, src} => write!(f, "{first:?} | {other:?} ← {src:?} (id {})", index.0),
            GradientOp::OtherSelectorTensorGradient{index, first, other, src} => write!(f, "{first:?} | {other:?} ← {src:?} (id {})", index.0),
            x => write!(f, "{x:?}")
        }
    }
}

type RawGradientOp = GradientOp<TensorRawDataPointer, ValueIndex, RawJumpInfo, TensorRawDataPointer, PhiOtherSelectorIndex>;
type StandardGradientOp = GradientOp<TensorPtr, ValueIndex, JumpInfo, OneHotIndex, PhiOtherSelectorIndex>;

#[derive(Debug, Clone)]
pub enum GradientOp<T, V, J, O, S>
{
    None,
    FeedforwardEndMarker,
    SetInputs(LoopIndex),
    Jump(J),
    JumpIf(JumpCondition, J),
    SetOtherSelector(S),
    GetOtherSelectorValue{info: S, first: V, other: V, output: V},
    GetOtherSelectorTensor{info: S, first: T, other: T, output: T},
    OtherSelectorValueGradient{index: PhiOtherSelectorIndex, first: V, other: V, src: V},
    OtherSelectorTensorGradient{index: PhiOtherSelectorIndex, first: T, other: T, src: T},
    GradientSelectAddValue{index: PhiOtherSelectorIndex, first: V, other: V, src: V, added: V},
    GradientSelectAddTensor{index: PhiOtherSelectorIndex, first: T, other: T, src: T, added: T},
    IfSetTensor{index: PhiOtherSelectorIndex, dst: T, src: T},
    IfNotSetTensor{index: PhiOtherSelectorIndex, dst: T, src: T},
    SetOtherSelectorIfLast{loop_index: LoopIndex, selector_index: PhiOtherSelectorIndex},
    PushStackValue{loop_index: LoopIndex, value: V},
    PushStackTensor{loop_index: LoopIndex, tensor: T},
    PopStackValue{loop_index: LoopIndex, output: V},
    PopStackTensor{loop_index: LoopIndex, output: T},
    ZeroValue(V),
    ZeroTensor(T),
    Copy{src: T, dst: T},
    CopyScalar{src: V, dst: V},
    AddScalar{lhs: T, rhs: f32, output: T},
    AddScalars{lhs: V, rhs: V, output: V},
    Add{lhs: T, rhs: T, output: T},
    Sub{lhs: T, rhs: T, output: T},
    SubFromScalar{lhs: f32, rhs: T, output: T},
    MulScalar{lhs: T, rhs: f32, output: T},
    MulScalars{lhs: V, rhs: V, output: V},
    MulComponentwise{lhs: T, rhs: T, output: T},
    MulComponentwiseAdd{lhs: T, rhs: T, added: T, output: T},
    MulComponentwiseAddInplace{lhs: T, rhs: T, added: T, output: T},
    SumTensor{value: T, output: T},
    MaxTensor{value: T, output: T},
    SumBatch{value: T, scalar: f32, output: T},
    Fill{value: T, output: T},
    BatchReplicate{value: T, output: T},
    Dropout{value: T, probability: f32, seed_index: SeedIndex, output: T},
    CapMagnitude{value: T, magnitude: f32, output: T},
    OptimizerSgd{gradient: T, output: T},
    OptimizerPowerSign{gradient: T, m: T, output: T},
    OptimizerAdam{gradient: T, m: T, v: T, output: T},
    OptimizerAdamW{gradient: T, m: T, v: T, output: T},
    Pow{lhs: T, power: u32, output: T},
    Relu{value: T, output: T},
    ReluDiff{value: T, gradient: T, output: T},
    LeakyRelu{value: T, output: T},
    LeakyReluDiff{value: T, gradient: T, output: T},
    GaussianRelu{value: T, output: T},
    GaussianReluDiff{value: T, gradient: T, output: T},
    Sigmoid{value: T, output: T},
    SigmoidDiff{value: T, gradient: T, output: T},
    Tanh{value: T, output: T},
    TanhDiff{value: T, gradient: T, output: T},
    Dot{lhs: T, rhs: T, output: T},
    SoftmaxCrossEntropy{values: T, targets: O, softmaxed_output: T, output: T},
    SoftmaxCrossEntropyNoSoftmaxed{values: T, targets: O, output: T},
    Softmax{values: T, softmaxed_output: T},
    SoftmaxCrossEntropyDiff{softmaxed_values: T, gradient: T, targets: O, output: T},
    Matmulv{lhs: T, rhs: T, output: T},
    MatmulvAddInplace{lhs: T, rhs: T, added: T, output: T},
    MatmulvAdd{lhs: T, rhs: T, added: T, output: T},
    MatmulOneHotv{lhs: T, rhs: O, output: T},
    MatmulOneHotvAddInplace{lhs: T, rhs: O, added: T, output: T},
    MatmulOneHotvAdd{lhs: T, rhs: O, added: T, output: T},
    MatmulvTransposed{lhs: T, rhs: T, output: T},
    MatmulvTransposedAdd{lhs: T, rhs: T, added: T, output: T},
    MatmulvTransposedAddInplace{lhs: T, rhs: T, added: T, output: T},
    OuterProduct{lhs: T, rhs: T, output: T},
    OuterProductAdd{lhs: T, rhs: T, added: T, output: T},
    OuterProductAddInplace{lhs: T, rhs: T, added: T, output: T},
    OuterProductOneHot{lhs: T, rhs: O, output: T},
    OuterProductOneHotAdd{lhs: T, rhs: O, added: T, output: T},
    OuterProductOneHotAddInplace{lhs: T, rhs: O, added: T, output: T}
}

impl<T, V, J, O, S> GradientOp<T, V, J, O, S>
{
    fn debug_name(&self) -> &'static str
    {
        if cfg!(debug_assertions)
        {
            self.name()
        } else
        {
            ""
        }
    }

    fn name(&self) -> &'static str
    {
        macro_rules! names
        {
            ($($name:ident),+) =>
            {
                match self
                {
                    $(
                    GradientOp::$name{..} => stringify!($name),
                    )+
                }
            }
        }

        names!{
            None,
            FeedforwardEndMarker,
            SetInputs,
            Jump,
            JumpIf,
            SetOtherSelector,
            GetOtherSelectorValue,
            GetOtherSelectorTensor,
            OtherSelectorValueGradient,
            OtherSelectorTensorGradient,
            GradientSelectAddValue,
            GradientSelectAddTensor,
            IfSetTensor,
            IfNotSetTensor,
            SetOtherSelectorIfLast,
            PushStackValue,
            PushStackTensor,
            PopStackValue,
            PopStackTensor,
            ZeroValue,
            ZeroTensor,
            Copy,
            CopyScalar,
            AddScalar,
            AddScalars,
            Add,
            Sub,
            SubFromScalar,
            MulScalar,
            MulScalars,
            MulComponentwise,
            MulComponentwiseAdd,
            MulComponentwiseAddInplace,
            SumTensor,
            MaxTensor,
            SumBatch,
            Fill,
            BatchReplicate,
            Dropout,
            CapMagnitude,
            OptimizerSgd,
            OptimizerPowerSign,
            OptimizerAdam,
            OptimizerAdamW,
            Pow,
            Relu,
            ReluDiff,
            LeakyRelu,
            LeakyReluDiff,
            GaussianRelu,
            GaussianReluDiff,
            Sigmoid,
            SigmoidDiff,
            Tanh,
            TanhDiff,
            Dot,
            SoftmaxCrossEntropy,
            SoftmaxCrossEntropyNoSoftmaxed,
            Softmax,
            SoftmaxCrossEntropyDiff,
            Matmulv,
            MatmulvAddInplace,
            MatmulvAdd,
            MatmulOneHotv,
            MatmulOneHotvAddInplace,
            MatmulOneHotvAdd,
            MatmulvTransposed,
            MatmulvTransposedAdd,
            MatmulvTransposedAddInplace,
            OuterProduct,
            OuterProductAdd,
            OuterProductAddInplace,
            OuterProductOneHot,
            OuterProductOneHotAdd,
            OuterProductOneHotAddInplace
        }
    }

    fn map<U, W, K, OU, SU>(
        self,
        mut tf: impl FnMut(T) -> U,
        mut vf: impl FnMut(V) -> W,
        jump_f: impl FnOnce(J) -> K,
        onehot_f: impl FnOnce(O) -> OU,
        select_f: impl FnOnce(S) -> SU
    ) -> GradientOp<U, W, K, OU, SU>
    {
        match self
        {
            Self::None => GradientOp::None,
            Self::FeedforwardEndMarker => GradientOp::FeedforwardEndMarker,
            Self::SetOtherSelector(info) => GradientOp::SetOtherSelector(select_f(info)),
            Self::GetOtherSelectorValue{info, first, other, output}  =>
            {
                GradientOp::GetOtherSelectorValue{info: select_f(info), first: vf(first), other: vf(other), output: vf(output)}
            },
            Self::GetOtherSelectorTensor{info, first, other, output}  =>
            {
                GradientOp::GetOtherSelectorTensor{info: select_f(info), first: tf(first), other: tf(other), output: tf(output)}
            },
            Self::OtherSelectorValueGradient{index, first, other, src} =>
            {
                GradientOp::OtherSelectorValueGradient{index, first: vf(first), other: vf(other), src: vf(src)}
            },
            Self::OtherSelectorTensorGradient{index, first, other, src} =>
            {
                GradientOp::OtherSelectorTensorGradient{index, first: tf(first), other: tf(other), src: tf(src)}
            },
            Self::GradientSelectAddValue{index, first, other, src, added} =>
            {
                GradientOp::GradientSelectAddValue{index, first: vf(first), other: vf(other), src: vf(src), added: vf(added)}
            },
            Self::GradientSelectAddTensor{index, first, other, src, added} =>
            {
                GradientOp::GradientSelectAddTensor{index, first: tf(first), other: tf(other), src: tf(src), added: tf(added)}
            },
            Self::IfSetTensor{index, dst, src} => GradientOp::IfSetTensor{index, dst: tf(dst), src: tf(src)},
            Self::IfNotSetTensor{index, dst, src} => GradientOp::IfNotSetTensor{index, dst: tf(dst), src: tf(src)},
            Self::SetOtherSelectorIfLast{loop_index, selector_index} => GradientOp::SetOtherSelectorIfLast{loop_index, selector_index},
            Self::PushStackValue{loop_index, value} => GradientOp::PushStackValue{loop_index, value: vf(value)},
            Self::PushStackTensor{loop_index, tensor} => GradientOp::PushStackTensor{loop_index, tensor: tf(tensor)},
            Self::PopStackValue{loop_index, output} => GradientOp::PopStackValue{loop_index, output: vf(output)},
            Self::PopStackTensor{loop_index, output} => GradientOp::PopStackTensor{loop_index, output: tf(output)},
            Self::ZeroValue(dst) => GradientOp::ZeroValue(vf(dst)),
            Self::ZeroTensor(dst) => GradientOp::ZeroTensor(tf(dst)),
            Self::Copy{src, dst} => GradientOp::Copy{src: tf(src), dst: tf(dst)},
            Self::CopyScalar{src, dst} => GradientOp::CopyScalar{src: vf(src), dst: vf(dst)},
            Self::AddScalar{lhs, rhs, output} => GradientOp::AddScalar{lhs: tf(lhs), rhs, output: tf(output)},
            Self::AddScalars{lhs, rhs, output} => GradientOp::AddScalars{lhs: vf(lhs), rhs: vf(rhs), output: vf(output)},
            Self::Add{lhs, rhs, output} => GradientOp::Add{lhs: tf(lhs), rhs: tf(rhs), output: tf(output)},
            Self::Sub{lhs, rhs, output} => GradientOp::Sub{lhs: tf(lhs), rhs: tf(rhs), output: tf(output)},
            Self::SubFromScalar{lhs, rhs, output} => GradientOp::SubFromScalar{lhs, rhs: tf(rhs), output: tf(output)},
            Self::MulScalar{lhs, rhs, output} => GradientOp::MulScalar{lhs: tf(lhs), rhs, output: tf(output)},
            Self::MulScalars{lhs, rhs, output} => GradientOp::MulScalars{lhs: vf(lhs), rhs: vf(rhs), output: vf(output)},
            Self::MulComponentwise{lhs, rhs, output} => GradientOp::MulComponentwise{lhs: tf(lhs), rhs: tf(rhs), output: tf(output)},
            Self::MulComponentwiseAdd{lhs, rhs, added, output} =>
            {
                GradientOp::MulComponentwiseAdd{lhs: tf(lhs), rhs: tf(rhs), added: tf(added), output: tf(output)}
            },
            Self::MulComponentwiseAddInplace{lhs, rhs, added, output} =>
            {
                GradientOp::MulComponentwiseAddInplace{lhs: tf(lhs), rhs: tf(rhs), added: tf(added), output: tf(output)}
            },
            Self::SumTensor{value, output} => GradientOp::SumTensor{value: tf(value), output: tf(output)},
            Self::MaxTensor{value, output} => GradientOp::MaxTensor{value: tf(value), output: tf(output)},
            Self::SumBatch{value, scalar, output} => GradientOp::SumBatch{value: tf(value), scalar, output: tf(output)},
            Self::Fill{value, output} => GradientOp::Fill{value: tf(value), output: tf(output)},
            Self::BatchReplicate{value, output} => GradientOp::BatchReplicate{value: tf(value), output: tf(output)},
            Self::Dropout{value, probability, seed_index, output} =>
            {
                GradientOp::Dropout{value: tf(value), probability, seed_index, output: tf(output)}
            },
            Self::CapMagnitude{value, magnitude, output} => GradientOp::CapMagnitude{value: tf(value), magnitude, output: tf(output)},
            Self::OptimizerSgd{gradient, output} => GradientOp::OptimizerSgd{gradient: tf(gradient), output: tf(output)},
            Self::OptimizerPowerSign{gradient, m, output} =>
            {
                GradientOp::OptimizerPowerSign{gradient: tf(gradient), m: tf(m), output: tf(output)}
            },
            Self::OptimizerAdam{gradient, m, v, output} =>
            {
                GradientOp::OptimizerAdam{gradient: tf(gradient), m: tf(m), v: tf(v), output: tf(output)}
            },
            Self::OptimizerAdamW{gradient, m, v, output} =>
            {
                GradientOp::OptimizerAdamW{gradient: tf(gradient), m: tf(m), v: tf(v), output: tf(output)}
            },
            Self::Pow{lhs, power, output} => GradientOp::Pow{lhs: tf(lhs), power, output: tf(output)},
            Self::Relu{value, output} => GradientOp::Relu{value: tf(value), output: tf(output)},
            Self::ReluDiff{value, gradient, output} => GradientOp::ReluDiff{value: tf(value), gradient: tf(gradient), output: tf(output)},
            Self::LeakyRelu{value, output} => GradientOp::LeakyRelu{value: tf(value), output: tf(output)},
            Self::LeakyReluDiff{value, gradient, output} => GradientOp::LeakyReluDiff{value: tf(value), gradient: tf(gradient), output: tf(output)},
            Self::GaussianRelu{value, output} => GradientOp::GaussianRelu{value: tf(value), output: tf(output)},
            Self::GaussianReluDiff{value, gradient, output} =>
            {
                GradientOp::GaussianReluDiff{value: tf(value), gradient: tf(gradient), output: tf(output)}
            },
            Self::Sigmoid{value, output} => GradientOp::Sigmoid{value: tf(value), output: tf(output)},
            Self::SigmoidDiff{value, gradient, output} => GradientOp::SigmoidDiff{value: tf(value), gradient: tf(gradient), output: tf(output)},
            Self::Tanh{value, output} => GradientOp::Tanh{value: tf(value), output: tf(output)},
            Self::TanhDiff{value, gradient, output} => GradientOp::TanhDiff{value: tf(value), gradient: tf(gradient), output: tf(output)},
            Self::Dot{lhs, rhs, output} => GradientOp::Dot{lhs: tf(lhs), rhs: tf(rhs), output: tf(output)},
            Self::SoftmaxCrossEntropy{values, targets, softmaxed_output, output} =>
            {
                GradientOp::SoftmaxCrossEntropy{
                    values: tf(values),
                    targets: onehot_f(targets),
                    softmaxed_output: tf(softmaxed_output),
                    output: tf(output)
                }
            },
            Self::SoftmaxCrossEntropyDiff{softmaxed_values, gradient, targets, output} =>
            {
                GradientOp::SoftmaxCrossEntropyDiff{
                    softmaxed_values: tf(softmaxed_values),
                    gradient: tf(gradient),
                    targets: onehot_f(targets),
                    output: tf(output)
                }
            },
            Self::Matmulv{lhs, rhs, output} => GradientOp::Matmulv{lhs: tf(lhs), rhs: tf(rhs), output: tf(output)},
            Self::MatmulvAddInplace{lhs, rhs, added, output} =>
            {
                GradientOp::MatmulvAddInplace{lhs: tf(lhs), rhs: tf(rhs), added: tf(added), output: tf(output)}
            },
            Self::MatmulvAdd{lhs, rhs, added, output} =>
            {
                GradientOp::MatmulvAdd{lhs: tf(lhs), rhs: tf(rhs), added: tf(added), output: tf(output)}
            },
            Self::MatmulOneHotv{lhs, rhs, output} =>
            {
                GradientOp::MatmulOneHotv{lhs: tf(lhs), rhs: onehot_f(rhs), output: tf(output)}
            },
            Self::MatmulOneHotvAddInplace{lhs, rhs, added, output} =>
            {
                GradientOp::MatmulOneHotvAddInplace{lhs: tf(lhs), rhs: onehot_f(rhs), added: tf(added), output: tf(output)}
            },
            Self::MatmulOneHotvAdd{lhs, rhs, added, output} =>
            {
                GradientOp::MatmulOneHotvAdd{lhs: tf(lhs), rhs: onehot_f(rhs), added: tf(added), output: tf(output)}
            },
            Self::MatmulvTransposed{lhs, rhs, output} => GradientOp::MatmulvTransposed{lhs: tf(lhs), rhs: tf(rhs), output: tf(output)},
            Self::MatmulvTransposedAdd{lhs, rhs, added, output} =>
            {
                GradientOp::MatmulvTransposedAdd{lhs: tf(lhs), rhs: tf(rhs), added: tf(added), output: tf(output)}
            },
            Self::MatmulvTransposedAddInplace{lhs, rhs, added, output} =>
            {
                GradientOp::MatmulvTransposedAddInplace{lhs: tf(lhs), rhs: tf(rhs), added: tf(added), output: tf(output)}
            },
            Self::OuterProduct{lhs, rhs, output} => GradientOp::OuterProduct{lhs: tf(lhs), rhs: tf(rhs), output: tf(output)},
            Self::OuterProductAdd{lhs, rhs, added, output} =>
            {
                GradientOp::OuterProductAdd{lhs: tf(lhs), rhs: tf(rhs), added: tf(added), output: tf(output)}
            },
            Self::OuterProductAddInplace{lhs, rhs, added, output} =>
            {
                GradientOp::OuterProductAddInplace{lhs: tf(lhs), rhs: tf(rhs), added: tf(added), output: tf(output)}
            },
            Self::OuterProductOneHot{lhs, rhs, output} => GradientOp::OuterProductOneHot{lhs: tf(lhs), rhs: onehot_f(rhs), output: tf(output)},
            Self::OuterProductOneHotAdd{lhs, rhs, added, output} =>
            {
                GradientOp::OuterProductOneHotAdd{lhs: tf(lhs), rhs: onehot_f(rhs), added: tf(added), output: tf(output)}
            },
            Self::OuterProductOneHotAddInplace{lhs, rhs, added, output} =>
            {
                GradientOp::OuterProductOneHotAddInplace{lhs: tf(lhs), rhs: onehot_f(rhs), added: tf(added), output: tf(output)}
            },
            Self::Jump(x) => GradientOp::Jump(jump_f(x)),
            Self::JumpIf(condition, x) => GradientOp::JumpIf(condition, jump_f(x)),
            Self::SetInputs(x) => GradientOp::SetInputs(x),
            Self::SoftmaxCrossEntropyNoSoftmaxed{values, targets, output} =>
            {
                GradientOp::SoftmaxCrossEntropyNoSoftmaxed{values: tf(values), targets: onehot_f(targets), output: tf(output)}
            },
            Self::Softmax{values, softmaxed_output} =>
            {
                GradientOp::Softmax{values: tf(values), softmaxed_output: tf(softmaxed_output)}
            }
        }
    }
}

impl StandardGradientOp
{
    fn map_outputs(self, f: impl FnMut(DiffValue) -> DiffValue) -> Self
    {
        self.map_outputs_with_state(f, |inner_f, t_output|
        {
            inner_f(DiffValue::Tensor(t_output)).into_tensor()
        }, |inner_f, v_output|
        {
            inner_f(DiffValue::Value(v_output)).into_value()
        })
    }

    fn map_args(self, f: impl FnMut(DiffValue) -> DiffValue) -> Self
    {
        self.map_args_with_state(f, |inner_f, t_arg|
        {
            inner_f(DiffValue::Tensor(t_arg)).into_tensor()
        }, |inner_f, v_arg|
        {
            inner_f(DiffValue::Value(v_arg)).into_value()
        }, |inner_f, o_arg|
        {
            inner_f(DiffValue::OneHot(o_arg)).into_one_hot()
        })
    }

    fn map_args_and_outputs(self, mut f: impl FnMut(DiffValue) -> DiffValue) -> Self
    {
        self.map_args(&mut f).map_outputs(f)
    }

    fn is_any_arg(&self, mut f: impl FnMut(DiffValue) -> bool) -> bool
    {
        let mut is_any = false;

        self.for_args(|x| if f(x) { is_any = true; });

        is_any
    }

    fn is_any_output(&self, mut f: impl FnMut(DiffValue) -> bool) -> bool
    {
        let mut is_any = false;

        self.for_outputs(|x| if f(x) { is_any = true; });

        is_any
    }

    fn is_any_arg_or_output(&self, mut f: impl FnMut(DiffValue) -> bool) -> bool
    {
        let mut is_any = false;

        self.for_args(|x| if f(x) { is_any = true; });

        if is_any
        {
            return true;
        }

        self.for_outputs(|x| if f(x) { is_any = true; });

        is_any
    }

    fn for_args(&self, f: impl FnMut(DiffValue))
    {
        self.clone().map_args_with_state(f, |inner_f, x|
        {
            inner_f(DiffValue::Tensor(x));
            x
        }, |inner_f, x|
        {
            inner_f(DiffValue::Value(x));
            x
        }, |inner_f, x|
        {
            inner_f(DiffValue::OneHot(x));
            x
        });
    }

    fn for_outputs(&self, f: impl FnMut(DiffValue))
    {
        self.clone().map_outputs_with_state(f, |inner_f, x|
        {
            inner_f(DiffValue::Tensor(x));
            x
        }, |inner_f, x|
        {
            inner_f(DiffValue::Value(x));
            x
        });
    }
}

impl StandardGradientOp
{
    fn map_outputs_with_state<State>(
        self,
        state: State,
        tf: impl FnMut(&mut State, TensorPtr) -> TensorPtr,
        vf: impl FnMut(&mut State, ValueIndex) -> ValueIndex
    ) -> Self
    {
        if let Self::JumpIf(condition, JumpInfo::JumpOverNext(index, op)) = self
        {
            return Self::JumpIf(condition, JumpInfo::JumpOverNext(index, Box::new(op.map_outputs_nonjump_with_state(state, tf, vf))));
        }

        self.map_outputs_nonjump_with_state(state, tf, vf)
    }

    fn map_args_with_state<State>(
        self,
        state: State,
        tf: impl FnMut(&mut State, TensorPtr) -> TensorPtr,
        vf: impl FnMut(&mut State, ValueIndex) -> ValueIndex,
        of: impl FnMut(&mut State, OneHotIndex) -> OneHotIndex
    ) -> Self
    {
        if let Self::JumpIf(condition, JumpInfo::JumpOverNext(index, op)) = self
        {
            return Self::JumpIf(condition, JumpInfo::JumpOverNext(index, Box::new(op.map_args_nonjump_with_state(state, tf, vf, of))));
        }

        self.map_args_nonjump_with_state(state, tf, vf, of)
    }
}

impl<T, J, O, S> GradientOp<T, ValueIndex, J, O, S>
{
    fn map_outputs_nonjump_with_state<State>(
        self,
        mut state: State,
        mut tf: impl FnMut(&mut State, T) -> T,
        mut vf: impl FnMut(&mut State, ValueIndex) -> ValueIndex
    ) -> Self
    {
        match self
        {
            Self::ZeroValue(dst) => Self::ZeroValue(vf(&mut state, dst)),
            Self::ZeroTensor(dst) => Self::ZeroTensor(tf(&mut state, dst)),
            Self::PushStackValue{loop_index, value} => Self::PushStackValue{loop_index, value},
            Self::PushStackTensor{loop_index, tensor} => Self::PushStackTensor{loop_index, tensor},
            Self::PopStackValue{loop_index, output} => Self::PopStackValue{loop_index, output: vf(&mut state, output)},
            Self::PopStackTensor{loop_index, output} => Self::PopStackTensor{loop_index, output: tf(&mut state, output)},
            Self::Copy{dst, src} => Self::Copy{dst: tf(&mut state, dst), src},
            Self::AddScalar{output, lhs, rhs} => Self::AddScalar{output: tf(&mut state, output), lhs, rhs},
            Self::Add{output, lhs, rhs} => Self::Add{output: tf(&mut state, output), lhs, rhs},
            Self::Sub{output, lhs, rhs} => Self::Sub{output: tf(&mut state, output), lhs, rhs},
            Self::SubFromScalar{output, lhs, rhs} => Self::SubFromScalar{output: tf(&mut state, output), lhs, rhs},
            Self::MulScalar{output, lhs, rhs} => Self::MulScalar{output: tf(&mut state, output), lhs, rhs},
            Self::MulComponentwise{output, lhs, rhs} => Self::MulComponentwise{output: tf(&mut state, output), lhs, rhs},
            Self::MulComponentwiseAdd{output, lhs, rhs, added} =>
            {
                Self::MulComponentwiseAdd{output: tf(&mut state, output), lhs, rhs, added}
            },
            Self::MulComponentwiseAddInplace{output, lhs, rhs, added} =>
            {
                Self::MulComponentwiseAddInplace{output: tf(&mut state, output), lhs, rhs, added}
            },
            Self::Fill{output, value} => Self::Fill{output: tf(&mut state, output), value},
            Self::BatchReplicate{output, value} => Self::BatchReplicate{output: tf(&mut state, output), value},
            Self::Dropout{value, probability, seed_index, output} =>
            {
                Self::Dropout{value, probability, seed_index, output: tf(&mut state, output)}
            },
            Self::CapMagnitude{value, magnitude, output} => Self::CapMagnitude{output: tf(&mut state, output), value, magnitude},
            Self::OptimizerSgd{gradient, output} => Self::OptimizerSgd{output: tf(&mut state, output), gradient},
            Self::OptimizerPowerSign{gradient, m, output} =>
            {
                Self::OptimizerPowerSign{output: tf(&mut state, output), gradient, m}
            },
            Self::OptimizerAdam{gradient, m, v, output} =>
            {
                Self::OptimizerAdam{output: tf(&mut state, output), gradient, m, v}
            },
            Self::OptimizerAdamW{gradient, m, v, output} =>
            {
                Self::OptimizerAdamW{output: tf(&mut state, output), gradient, m, v}
            },
            Self::Pow{output, power, lhs} => Self::Pow{output: tf(&mut state, output), power, lhs},
            Self::Sigmoid{output, value} => Self::Sigmoid{output: tf(&mut state, output), value},
            Self::SigmoidDiff{output, gradient, value} => Self::SigmoidDiff{output: tf(&mut state, output), gradient, value},
            Self::Tanh{output, value} => Self::Tanh{output: tf(&mut state, output), value},
            Self::TanhDiff{output, gradient, value} => Self::TanhDiff{output: tf(&mut state, output), gradient, value},
            Self::Relu{output, value} => Self::Relu{output: tf(&mut state, output), value},
            Self::ReluDiff{output, gradient, value} => Self::ReluDiff{output: tf(&mut state, output), gradient, value},
            Self::LeakyRelu{output, value} => Self::LeakyRelu{output: tf(&mut state, output), value},
            Self::LeakyReluDiff{output, gradient, value} => Self::LeakyReluDiff{output: tf(&mut state, output), gradient, value},
            Self::GaussianRelu{output, value} => Self::GaussianRelu{output: tf(&mut state, output), value},
            Self::GaussianReluDiff{output, gradient, value} => Self::GaussianReluDiff{output: tf(&mut state, output), gradient, value},
            Self::SoftmaxCrossEntropyDiff{output, softmaxed_values, gradient, targets} =>
            {
                Self::SoftmaxCrossEntropyDiff{output: tf(&mut state, output), softmaxed_values, gradient, targets}
            },
            Self::Matmulv{output, lhs, rhs} => Self::Matmulv{output: tf(&mut state, output), lhs, rhs},
            Self::MatmulvAddInplace{output, lhs, rhs, added} => Self::MatmulvAddInplace{output: tf(&mut state, output), lhs, rhs, added},
            Self::MatmulvAdd{output, lhs, rhs, added} => Self::MatmulvAdd{output: tf(&mut state, output), lhs, rhs, added},
            Self::MatmulOneHotv{output, lhs, rhs} => Self::MatmulOneHotv{output: tf(&mut state, output), lhs, rhs},
            Self::MatmulOneHotvAddInplace{output, lhs, rhs, added} => Self::MatmulOneHotvAddInplace{output: tf(&mut state, output), lhs, rhs, added},
            Self::MatmulOneHotvAdd{output, lhs, rhs, added} => Self::MatmulOneHotvAdd{output: tf(&mut state, output), lhs, rhs, added},
            Self::MatmulvTransposed{output, lhs, rhs} => Self::MatmulvTransposed{output: tf(&mut state, output), lhs, rhs},
            Self::MatmulvTransposedAdd{output, lhs, rhs, added} =>
            {
                Self::MatmulvTransposedAdd{output: tf(&mut state, output), lhs, rhs, added}
            },
            Self::MatmulvTransposedAddInplace{output, lhs, rhs, added} =>
            {
                Self::MatmulvTransposedAddInplace{output: tf(&mut state, output), lhs, rhs, added}
            },
            Self::OuterProduct{output, lhs, rhs} => Self::OuterProduct{output: tf(&mut state, output), lhs, rhs},
            Self::OuterProductAdd{output, lhs, rhs, added} => Self::OuterProductAdd{output: tf(&mut state, output), lhs, rhs, added},
            Self::OuterProductAddInplace{output, lhs, rhs, added} => Self::OuterProductAddInplace{output: tf(&mut state, output), lhs, rhs, added},
            Self::OuterProductOneHot{output, lhs, rhs} => Self::OuterProductOneHot{output: tf(&mut state, output), lhs, rhs},
            Self::OuterProductOneHotAdd{output, lhs, rhs, added} =>
            {
                Self::OuterProductOneHotAdd{output: tf(&mut state, output), lhs, rhs, added}
            },
            Self::OuterProductOneHotAddInplace{output, lhs, rhs, added} =>
            {
                Self::OuterProductOneHotAddInplace{output: tf(&mut state, output), lhs, rhs, added}
            },
            Self::CopyScalar{dst, src} => Self::CopyScalar{dst: vf(&mut state, dst), src},
            Self::AddScalars{output, lhs, rhs} => Self::AddScalars{output: vf(&mut state, output), lhs, rhs},
            Self::MulScalars{output, lhs, rhs} => Self::MulScalars{output: vf(&mut state, output), lhs, rhs},
            Self::SumTensor{output, value} => Self::SumTensor{output: tf(&mut state, output), value},
            Self::MaxTensor{output, value} => Self::MaxTensor{output: tf(&mut state, output), value},
            Self::SumBatch{output, scalar, value} => Self::SumBatch{output: tf(&mut state, output), scalar, value},
            Self::Dot{output, lhs, rhs} => Self::Dot{output: tf(&mut state, output), lhs, rhs},
            Self::SoftmaxCrossEntropy{softmaxed_output, output, targets, values} =>
            {
                Self::SoftmaxCrossEntropy{softmaxed_output: tf(&mut state, softmaxed_output), output: tf(&mut state, output), targets, values}
            },
            Self::SoftmaxCrossEntropyNoSoftmaxed{output, targets, values} =>
            {
                Self::SoftmaxCrossEntropyNoSoftmaxed{output: tf(&mut state, output), targets, values}
            },
            Self::Softmax{softmaxed_output, values} =>
            {
                Self::Softmax{softmaxed_output: tf(&mut state, softmaxed_output), values}
            },
            Self::None => Self::None,
            Self::SetOtherSelector(info) => Self::SetOtherSelector(info),
            Self::GetOtherSelectorValue{info, first, other, output} =>
            {
                Self::GetOtherSelectorValue{info, first, other, output: vf(&mut state, output)}
            },
            Self::GetOtherSelectorTensor{info, first, other, output} =>
            {
                Self::GetOtherSelectorTensor{info, first, other, output: tf(&mut state, output)}
            },
            Self::OtherSelectorValueGradient{index, first, other, src} =>
            {
                Self::OtherSelectorValueGradient{index, first: vf(&mut state, first), other: vf(&mut state, other), src}
            },
            Self::OtherSelectorTensorGradient{index, first, other, src} =>
            {
                Self::OtherSelectorTensorGradient{index, first: tf(&mut state, first), other: tf(&mut state, other), src}
            },
            Self::GradientSelectAddValue{index, first, other, src, added} =>
            {
                Self::GradientSelectAddValue{index, first: vf(&mut state, first), other: vf(&mut state, other), src, added}
            },
            Self::GradientSelectAddTensor{index, first, other, src, added} =>
            {
                Self::GradientSelectAddTensor{index, first: tf(&mut state, first), other: tf(&mut state, other), src, added}
            },
            Self::IfSetTensor{index, dst, src} => Self::IfSetTensor{index, dst: tf(&mut state, dst), src},
            Self::IfNotSetTensor{index, dst, src} => Self::IfNotSetTensor{index, dst: tf(&mut state, dst), src},
            Self::SetOtherSelectorIfLast{loop_index, selector_index} => Self::SetOtherSelectorIfLast{loop_index, selector_index},
            Self::Jump(x) => Self::Jump(x),
            Self::JumpIf(condition, x) => Self::JumpIf(condition, x),
            Self::SetInputs(x) => Self::SetInputs(x),
            Self::FeedforwardEndMarker => Self::FeedforwardEndMarker
        }
    }

    fn map_args_nonjump_with_state<State>(
        self,
        mut state: State,
        mut tf: impl FnMut(&mut State, T) -> T,
        mut vf: impl FnMut(&mut State, ValueIndex) -> ValueIndex,
        mut of: impl FnMut(&mut State, O) -> O
    ) -> Self
    {
        match self
        {
            Self::ZeroValue(dst) => Self::ZeroValue(dst),
            Self::ZeroTensor(dst) => Self::ZeroTensor(dst),
            Self::PushStackValue{loop_index, value} => Self::PushStackValue{loop_index, value: vf(&mut state, value)},
            Self::PushStackTensor{loop_index, tensor} => Self::PushStackTensor{loop_index, tensor: tf(&mut state, tensor)},
            Self::PopStackValue{loop_index, output} => Self::PopStackValue{loop_index, output},
            Self::PopStackTensor{loop_index, output} => Self::PopStackTensor{loop_index, output},
            Self::Copy{src, dst} => Self::Copy{src: tf(&mut state, src), dst},
            Self::AddScalar{lhs, rhs, output} => Self::AddScalar{lhs: tf(&mut state, lhs), rhs, output},
            Self::Add{lhs, rhs, output} => Self::Add{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), output},
            Self::Sub{lhs, rhs, output} => Self::Sub{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), output},
            Self::SubFromScalar{lhs, rhs, output} => Self::SubFromScalar{rhs: tf(&mut state, rhs), lhs, output},
            Self::MulScalar{lhs, rhs, output} => Self::MulScalar{lhs: tf(&mut state, lhs), rhs, output},
            Self::MulComponentwise{lhs, rhs, output} => Self::MulComponentwise{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), output},
            Self::MulComponentwiseAdd{lhs, rhs, added, output} =>
            {
                Self::MulComponentwiseAdd{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), added: tf(&mut state, added), output}
            },
            Self::MulComponentwiseAddInplace{lhs, rhs, added, output} =>
            {
                Self::MulComponentwiseAddInplace{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), added: tf(&mut state, added), output}
            },
            Self::SumTensor{value, output} => Self::SumTensor{value: tf(&mut state, value), output},
            Self::MaxTensor{value, output} => Self::MaxTensor{value: tf(&mut state, value), output},
            Self::SumBatch{value, scalar, output} => Self::SumBatch{value: tf(&mut state, value), scalar, output},
            Self::Pow{lhs, power, output} => Self::Pow{lhs: tf(&mut state, lhs), power, output},
            Self::Relu{value, output} => Self::Relu{value: tf(&mut state, value), output},
            Self::ReluDiff{value, gradient, output} =>
            {
                Self::ReluDiff{value: tf(&mut state, value), gradient: tf(&mut state, gradient), output}
            },
            Self::LeakyRelu{value, output} => Self::LeakyRelu{value: tf(&mut state, value), output},
            Self::LeakyReluDiff{value, gradient, output} =>
            {
                Self::LeakyReluDiff{value: tf(&mut state, value), gradient: tf(&mut state, gradient), output}
            },
            Self::GaussianRelu{value, output} => Self::GaussianRelu{value: tf(&mut state, value), output},
            Self::GaussianReluDiff{value, gradient, output} =>
            {
                Self::GaussianReluDiff{value: tf(&mut state, value), gradient: tf(&mut state, gradient), output}
            },
            Self::Sigmoid{value, output} => Self::Sigmoid{value: tf(&mut state, value), output},
            Self::SigmoidDiff{value, gradient, output} => Self::SigmoidDiff{value: tf(&mut state, value), gradient: tf(&mut state, gradient), output},
            Self::Tanh{value, output} => Self::Tanh{value: tf(&mut state, value), output},
            Self::TanhDiff{value, gradient, output} => Self::TanhDiff{value: tf(&mut state, value), gradient: tf(&mut state, gradient), output},
            Self::Dot{lhs, rhs, output} => Self::Dot{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), output},
            Self::SoftmaxCrossEntropy{values, targets, softmaxed_output, output} =>
            {
                Self::SoftmaxCrossEntropy{values: tf(&mut state, values), targets: of(&mut state, targets), softmaxed_output, output}
            },
            Self::SoftmaxCrossEntropyDiff{softmaxed_values, gradient, targets, output} =>
            {
                Self::SoftmaxCrossEntropyDiff{
                    softmaxed_values: tf(&mut state, softmaxed_values),
                    gradient: tf(&mut state, gradient),
                    targets: of(&mut state, targets),
                    output
                }
            },
            Self::Matmulv{lhs, rhs, output} =>
            {
                Self::Matmulv{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), output}
            },
            Self::MatmulvAddInplace{lhs, rhs, added, output} =>
            {
                Self::MatmulvAddInplace{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), added: tf(&mut state, added), output}
            },
            Self::MatmulvAdd{lhs, rhs, added, output} =>
            {
                Self::MatmulvAdd{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), added: tf(&mut state, added), output}
            },
            Self::MatmulOneHotv{lhs, rhs, output} =>
            {
                Self::MatmulOneHotv{lhs: tf(&mut state, lhs), rhs: of(&mut state, rhs), output}
            },
            Self::MatmulOneHotvAddInplace{lhs, rhs, added, output} =>
            {
                Self::MatmulOneHotvAddInplace{lhs: tf(&mut state, lhs), rhs: of(&mut state, rhs), added: tf(&mut state, added), output}
            },
            Self::MatmulOneHotvAdd{lhs, rhs, added, output} =>
            {
                Self::MatmulOneHotvAdd{lhs: tf(&mut state, lhs), rhs: of(&mut state, rhs), added: tf(&mut state, added), output}
            },
            Self::MatmulvTransposed{lhs, rhs, output} => Self::MatmulvTransposed{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), output},
            Self::MatmulvTransposedAdd{lhs, rhs, added, output} =>
            {
                Self::MatmulvTransposedAdd{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), added: tf(&mut state, added), output}
            },
            Self::MatmulvTransposedAddInplace{lhs, rhs, added, output} =>
            {
                Self::MatmulvTransposedAddInplace{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), added: tf(&mut state, added), output}
            },
            Self::OuterProduct{lhs, rhs, output} => Self::OuterProduct{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), output},
            Self::OuterProductAdd{lhs, rhs, added, output} =>
            {
                Self::OuterProductAdd{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), added: tf(&mut state, added), output}
            },
            Self::OuterProductAddInplace{lhs, rhs, added, output} =>
            {
                Self::OuterProductAddInplace{lhs: tf(&mut state, lhs), rhs: tf(&mut state, rhs), added: tf(&mut state, added), output}
            },
            Self::OuterProductOneHot{lhs, rhs, output} => Self::OuterProductOneHot{lhs: tf(&mut state, lhs), rhs: of(&mut state, rhs), output},
            Self::OuterProductOneHotAdd{lhs, rhs, added, output} =>
            {
                Self::OuterProductOneHotAdd{lhs: tf(&mut state, lhs), rhs: of(&mut state, rhs), added: tf(&mut state, added), output}
            },
            Self::OuterProductOneHotAddInplace{lhs, rhs, added, output} =>
            {
                Self::OuterProductOneHotAddInplace{lhs: tf(&mut state, lhs), rhs: of(&mut state, rhs), added: tf(&mut state, added), output}
            },
            Self::CopyScalar{src, dst} => Self::CopyScalar{src: vf(&mut state, src), dst},
            Self::AddScalars{lhs, rhs, output} => Self::AddScalars{lhs: vf(&mut state, lhs), rhs: vf(&mut state, rhs), output},
            Self::MulScalars{lhs, rhs, output} => Self::MulScalars{lhs: vf(&mut state, lhs), rhs: vf(&mut state, rhs), output},
            Self::Fill{value, output} => Self::Fill{value: tf(&mut state, value), output},
            Self::BatchReplicate{value, output} => Self::BatchReplicate{value: tf(&mut state, value), output},
            Self::Dropout{value, probability, seed_index, output} =>
            {
                Self::Dropout{value: tf(&mut state, value), probability, seed_index, output}
            },
            Self::CapMagnitude{value, magnitude, output} =>
            {
                Self::CapMagnitude{value: tf(&mut state, value), magnitude, output}
            },
            Self::OptimizerSgd{gradient, output} => Self::OptimizerSgd{gradient: tf(&mut state, gradient), output},
            Self::OptimizerPowerSign{gradient, m, output} =>
            {
                Self::OptimizerPowerSign{gradient: tf(&mut state, gradient), m: tf(&mut state, m), output}
            },
            Self::OptimizerAdam{gradient, m, v, output} =>
            {
                Self::OptimizerAdam{gradient: tf(&mut state, gradient), m: tf(&mut state, m), v: tf(&mut state, v), output}
            },
            Self::OptimizerAdamW{gradient, m, v, output} =>
            {
                Self::OptimizerAdamW{gradient: tf(&mut state, gradient), m: tf(&mut state, m), v: tf(&mut state, v), output}
            },
            Self::SoftmaxCrossEntropyNoSoftmaxed{values, targets, output} =>
            {
                Self::SoftmaxCrossEntropyNoSoftmaxed{values: tf(&mut state, values), targets: of(&mut state, targets), output}
            },
            Self::Softmax{values, softmaxed_output} =>
            {
                Self::Softmax{values: tf(&mut state, values), softmaxed_output}
            },
            Self::None => Self::None,
            Self::SetOtherSelector(info) => Self::SetOtherSelector(info),
            Self::GetOtherSelectorValue{info, first, other, output} =>
            {
                Self::GetOtherSelectorValue{info, first: vf(&mut state, first), other: vf(&mut state, other), output}
            },
            Self::GetOtherSelectorTensor{info, first, other, output} =>
            {
                Self::GetOtherSelectorTensor{info, first: tf(&mut state, first), other: tf(&mut state, other), output}
            },
            Self::OtherSelectorValueGradient{index, first, other, src} =>
            {
                Self::OtherSelectorValueGradient{index, first, other, src: vf(&mut state, src)}
            },
            Self::OtherSelectorTensorGradient{index, first, other, src} =>
            {
                Self::OtherSelectorTensorGradient{index, first, other, src: tf(&mut state, src)}
            },
            Self::GradientSelectAddValue{index, first, other, src, added} =>
            {
                Self::GradientSelectAddValue{index, first, other, src: vf(&mut state, src), added: vf(&mut state, added)}
            },
            Self::GradientSelectAddTensor{index, first, other, src, added} =>
            {
                Self::GradientSelectAddTensor{index, first, other, src: tf(&mut state, src), added: tf(&mut state, added)}
            },
            Self::IfSetTensor{index, dst, src} => Self::IfSetTensor{index, dst, src: tf(&mut state, src)},
            Self::IfNotSetTensor{index, dst, src} => Self::IfNotSetTensor{index, dst, src: tf(&mut state, src)},
            Self::SetOtherSelectorIfLast{loop_index, selector_index} => Self::SetOtherSelectorIfLast{loop_index, selector_index},
            Self::Jump(x) => Self::Jump(x),
            Self::JumpIf(condition, x) => Self::JumpIf(condition, x),
            Self::SetInputs(x) => Self::SetInputs(x),
            Self::FeedforwardEndMarker => Self::FeedforwardEndMarker
        }
    }
}

#[derive(Debug, Clone)]
pub enum Op
{
    CopyScalar{src: DiffScalar, dst: DiffScalar},
    Copy{src: DiffTensorPtr, dst: DiffTensorPtr},
    ZeroTensor(DiffTensorPtr),
    Fill{src: DiffTensorPtr, dst: DiffTensorPtr},
    BatchReplicate{src: DiffTensorPtr, dst: DiffTensorPtr},
    Dropout{value: DiffTensorPtr, probability: f32, seed_index: SeedIndex, output: DiffTensorPtr},
    AddScalar{lhs: DiffTensorPtr, rhs: f32, output: DiffTensorPtr},
    AddScalars{lhs: DiffScalar, rhs: DiffScalar, output: DiffScalar},
    Add{lhs: DiffTensorPtr, rhs: DiffTensorPtr, output: DiffTensorPtr},
    Sub{lhs: DiffTensorPtr, rhs: DiffTensorPtr, output: DiffTensorPtr},
    SubFromScalar{lhs: f32, rhs: DiffTensorPtr, output: DiffTensorPtr},
    MulScalar{lhs: DiffTensorPtr, rhs: f32, output: DiffTensorPtr},
    MulScalars{lhs: DiffScalar, rhs: DiffScalar, output: DiffScalar},
    MulComponentwise{lhs: DiffTensorPtr, rhs: DiffTensorPtr, output: DiffTensorPtr},
    SumTensor{value: DiffTensorPtr, output: DiffTensorPtr},
    MaxTensor{value: DiffTensorPtr, output: DiffTensorPtr},
    Pow{lhs: DiffTensorPtr, power: i32, output: DiffTensorPtr},
    Relu{value: DiffTensorPtr, output: DiffTensorPtr},
    LeakyRelu{value: DiffTensorPtr, output: DiffTensorPtr},
    GaussianRelu{value: DiffTensorPtr, output: DiffTensorPtr},
    Sigmoid{value: DiffTensorPtr, output: DiffTensorPtr},
    Tanh{value: DiffTensorPtr, output: DiffTensorPtr},
    Dot{lhs: DiffTensorPtr, rhs: DiffTensorPtr, output: DiffTensorPtr},
    SoftmaxCrossEntropy{values: DiffTensorPtr, targets: OneHotIndex, softmaxed_output: DiffTensorPtr, output: DiffTensorPtr},
    Matmulv{lhs: DiffTensorPtr, rhs: DiffTensorPtr, output: DiffTensorPtr},
    MatmulvAdd{lhs: DiffTensorPtr, rhs: DiffTensorPtr, added: DiffTensorPtr, output: DiffTensorPtr},
    MatmulOneHotv{lhs: DiffTensorPtr, rhs: OneHotIndex, output: DiffTensorPtr},
    MatmulOneHotvAdd{lhs: DiffTensorPtr, rhs: OneHotIndex, added: DiffTensorPtr, output: DiffTensorPtr},
    OuterProduct{lhs: DiffTensorPtr, rhs: DiffTensorPtr, output: DiffTensorPtr},
    OuterProductOneHot{lhs: DiffTensorPtr, rhs: OneHotIndex, output: DiffTensorPtr},
    SetOtherSelector(PhiOtherSelectorRecordingIndex),
    GetOtherSelectorValue{index: PhiOtherSelectorRecordingIndex, output: DiffScalar},
    GetOtherSelectorTensor{index: PhiOtherSelectorRecordingIndex, output: DiffTensorPtr},
    Loop{index: LoopIndex, inputs: Vec<InputTypePtr>, ops: Vec<Op>}
}

impl Op
{
    fn for_outputs(&self, mut f: impl FnMut(DiffWrapper))
    {
        match *self
        {
            Self::CopyScalar{dst, ..} => f(dst.into()),
            Self::Copy{dst, ..} => f(dst.into()),
            Self::ZeroTensor(dst) => f(dst.into()),
            Self::Fill{dst, ..} => f(dst.into()),
            Self::BatchReplicate{dst, ..} => f(dst.into()),
            Self::Dropout{output, ..} => f(output.into()),
            Self::AddScalar{output, ..} => f(output.into()),
            Self::AddScalars{output, ..} => f(output.into()),
            Self::Add{output, ..} => f(output.into()),
            Self::Sub{output, ..} => f(output.into()),
            Self::SubFromScalar{output, ..} => f(output.into()),
            Self::MulScalar{output, ..} => f(output.into()),
            Self::MulScalars{output, ..} => f(output.into()),
            Self::MulComponentwise{output, ..} => f(output.into()),
            Self::SumTensor{output, ..} => f(output.into()),
            Self::MaxTensor{output, ..} => f(output.into()),
            Self::Pow{output, ..} => f(output.into()),
            Self::Relu{output, ..} => f(output.into()),
            Self::LeakyRelu{output, ..} => f(output.into()),
            Self::GaussianRelu{output, ..} => f(output.into()),
            Self::Sigmoid{output, ..} => f(output.into()),
            Self::Tanh{output, ..} => f(output.into()),
            Self::Dot{output, ..} => f(output.into()),
            Self::SoftmaxCrossEntropy{softmaxed_output, output, ..} => { f(softmaxed_output.into()); f(output.into()) },
            Self::Matmulv{output, ..} => f(output.into()),
            Self::MatmulvAdd{output, ..} => f(output.into()),
            Self::MatmulOneHotv{output, ..} => f(output.into()),
            Self::MatmulOneHotvAdd{output, ..} => f(output.into()),
            Self::OuterProduct{output, ..} => f(output.into()),
            Self::OuterProductOneHot{output, ..} => f(output.into()),
            Self::GetOtherSelectorValue{output, ..} => f(output.into()),
            Self::GetOtherSelectorTensor{output, ..} => f(output.into()),
            Self::SetOtherSelector(_) => (),
            Self::Loop{..} => unreachable!()
        }
    }

    fn for_args(&self, mut f: impl FnMut(DiffWrapper))
    {
        match *self
        {
            Self::CopyScalar{src, ..} => f(src.into()),
            Self::Copy{src, ..} => f(src.into()),
            Self::ZeroTensor(_) => (),
            Self::Fill{src, ..} => f(src.into()),
            Self::BatchReplicate{src, ..} => f(src.into()),
            Self::Dropout{value, ..} => f(value.into()),
            Self::AddScalar{lhs, ..} => f(lhs.into()),
            Self::AddScalars{lhs, rhs, ..} => { f(lhs.into()); f(rhs.into()) },
            Self::Add{lhs, rhs, ..} => { f(lhs.into()); f(rhs.into()) },
            Self::Sub{lhs, rhs, ..} => { f(lhs.into()); f(rhs.into()) },
            Self::SubFromScalar{rhs, ..} => f(rhs.into()),
            Self::MulScalar{lhs, ..} => f(lhs.into()),
            Self::MulScalars{lhs, rhs, ..} => { f(lhs.into()); f(rhs.into()) },
            Self::MulComponentwise{lhs, rhs, ..} => { f(lhs.into()); f(rhs.into()) },
            Self::SumTensor{value, ..} => { f(value.into()) },
            Self::MaxTensor{value, ..} => { f(value.into()) },
            Self::Pow{lhs, ..} => { f(lhs.into()) },
            Self::Relu{value, ..} => { f(value.into()) },
            Self::LeakyRelu{value, ..} => { f(value.into()) },
            Self::GaussianRelu{value, ..} => { f(value.into()) },
            Self::Sigmoid{value, ..} => { f(value.into()) },
            Self::Tanh{value, ..} => { f(value.into()) },
            Self::Dot{lhs, rhs, ..} => { f(lhs.into()); f(rhs.into()) },
            Self::SoftmaxCrossEntropy{values, ..} => f(values.into()),
            Self::Matmulv{lhs, rhs, ..} => { f(lhs.into()); f(rhs.into()) },
            Self::MatmulvAdd{lhs, rhs, added, ..} => { f(lhs.into()); f(rhs.into()); f(added.into()) },
            Self::MatmulOneHotv{lhs, ..} => f(lhs.into()),
            Self::MatmulOneHotvAdd{lhs, added, ..} => { f(lhs.into()); f(added.into()) },
            Self::OuterProduct{lhs, rhs, ..} => { f(lhs.into()); f(rhs.into()) },
            Self::OuterProductOneHot{lhs, ..} => f(lhs.into()),
            Self::GetOtherSelectorValue{..}
            | Self::GetOtherSelectorTensor{..}
            | Self::SetOtherSelector(_) => (),
            Self::Loop{..} => unreachable!()
        }
    }
}

// damn that sure is one hot layer
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OneHotLayer
{
    pub positions: Box<[u32]>,
    pub count: usize,
    pub layer_size: usize,
    pub batch_size: usize
}

impl OneHotLayer
{
    pub fn new(positions: Box<[Box<[usize]>]>, count: usize, layer_size: usize, batch_size: usize) -> Self
    {
        let this = {
            #[cfg(debug_assertions)]
            {
                positions.iter().for_each(|batch_positions|
                {
                    let s: HashSet<_> = batch_positions.iter().collect();

                    debug_assert!(s.len() == batch_positions.len(), "positions must be unique: {:?}", positions.iter().collect::<Vec<_>>());
                });
            }

            let mut flat_positions = Vec::new();

            positions.into_iter().enumerate().for_each(|(batch_index, batch_positions)|
            {
                flat_positions.extend(batch_positions.into_iter().map(|x| x as u32));
                flat_positions.resize(count * (batch_index + 1), u32::MAX);
            });

            debug_assert_eq!(flat_positions.len(), count * batch_size);

            Self{
                positions: flat_positions.into_boxed_slice(),
                count,
                layer_size,
                batch_size
            }
        };

        this
    }

    pub fn new_empty(count: usize, layer_size: usize, batch_size: usize) -> Self
    {
        Self{
            positions: Box::new([]),
            count,
            layer_size,
            batch_size
        }
    }

    pub fn batch_replicate(self, batch_size: usize) -> Self
    {
        debug_assert_eq!(self.batch_size, 1);

        Self{
            positions: iter::repeat(&self.positions[0]).take(batch_size).cloned().collect(),
            count: self.count,
            layer_size: self.layer_size,
            batch_size
        }
    }

    pub fn into_layer(self) -> LayerType
    {
        let total_size = self.layer_size * self.batch_size;
        let batch_size = self.positions.len();

        let mut layer = vec![0.0; total_size].into_boxed_slice();

        for (batch_index, batch_positions) in self.positions.chunks_exact(self.count).enumerate()
        {
            for position in batch_positions.iter().filter(|x| **x != u32::MAX)
            {
                layer[batch_index * self.layer_size + *position as usize] = 1.0;
            }
        }

        LayerType::from_raw(layer, TensorShape{rows: self.layer_size, columns: 1, batch_size})
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InputTypePtr
{
    Normal(TensorPtr),
    OneHot(OneHotIndex)
}

impl From<TensorPtr> for InputTypePtr
{
    fn from(index: TensorPtr) -> Self
    {
        Self::Normal(index)
    }
}

impl From<OneHotIndex> for InputTypePtr
{
    fn from(index: OneHotIndex) -> Self
    {
        Self::OneHot(index)
    }
}

#[allow(dead_code)]
impl InputTypePtr
{
    pub fn into_normal(self) -> TensorPtr
    {
        if let Self::Normal(x) = self { x } else { panic!("expected normal") }
    }

    pub fn into_one_hot(self) -> OneHotIndex
    {
        if let Self::OneHot(x) = self { x } else { panic!("expected onehot") }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputType
{
    Normal(ShapedTensorIndex),
    OneHot(OneHotIndex)
}

#[allow(dead_code)]
impl InputType
{
    pub fn undefined() -> Self { Self::Normal(ShapedTensorIndex::undefined()) }

    fn tensor_index(&self) -> Option<TensorIndex>
    {
        if let Self::Normal(x) = self { Some(x.index) } else { None }
    }
}

impl From<ShapedTensorIndex> for InputType
{
    fn from(value: ShapedTensorIndex) -> Self
    {
        Self::Normal(value)
    }
}

impl From<OneHotIndex> for InputType
{
    fn from(value: OneHotIndex) -> Self
    {
        Self::OneHot(value)
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub enum DiffInputType
{
    Normal(DiffTensorPtr),
    OneHot(OneHotIndex)
}

#[allow(dead_code)]
impl DiffInputType
{
    pub fn into_normal(self) -> DiffTensorPtr
    {
        if let Self::Normal(x) = self { x } else { panic!("expected normal") }
    }

    pub fn into_one_hot(self) -> OneHotIndex
    {
        if let Self::OneHot(x) = self { x } else { panic!("expected onehot") }
    }
}

#[derive(Debug, Clone)]
pub enum OwnedInputType
{
    Normal(LayerType),
    OneHot(OneHotLayer)
}

#[allow(dead_code)]
impl OwnedInputType
{
    pub fn into_one_hot(self) -> OneHotLayer
    {
        match self
        {
            Self::OneHot(value) => value,
            _ => panic!("expected onehot")
        }
    }

    pub fn into_normal(self) -> LayerType
    {
        match self
        {
            Self::Normal(value) => value,
            _ => panic!("expected normal")
        }
    }

    pub fn into_ref_normal(&self) -> &LayerType
    {
        match self
        {
            Self::Normal(value) => value,
            _ => panic!("expected normal")
        }
    }

    pub fn batch_replicate(self, batch_size: usize) -> Self
    {
        match self
        {
            Self::Normal(x) => Self::Normal(x.batch_replicate(batch_size)),
            Self::OneHot(x) => Self::OneHot(x.batch_replicate(batch_size))
        }
    }
}

impl From<LayerType> for OwnedInputType
{
    fn from(value: LayerType) -> Self
    {
        Self::Normal(value)
    }
}

impl From<OneHotLayer> for OwnedInputType
{
    fn from(value: OneHotLayer) -> Self
    {
        Self::OneHot(value)
    }
}

#[cfg(test)]
mod tests
{
    use super::*;

    const LAYER_PREV: usize = 3;
    const LAYER_CURR: usize = 2;



    fn compare_tensor(correct: LayerType, calculated: LayerType, epsilon: f32)
    {
        correct.as_vec().into_iter().for_each(|x| assert!(!x.is_nan()));

        let all_correct = correct.as_vec().into_iter().zip(calculated.as_vec().into_iter()).all(|(correct, calculated)|
        {
            let is_correct = ((correct - calculated).abs() / (correct.abs() + calculated.abs())) < epsilon;

            if !is_correct
            {
                eprintln!("{correct} != {calculated}");
            }

            is_correct
        });

        assert!(
            all_correct,
            "correct:    {correct:?}\ndoesnt match\ncalculated: {calculated:?}\ndelta: {:?}",
            correct.iter().zip(calculated.iter()).map(|(a, b)| a - b).collect::<Vec<_>>()
        );
    }

    fn init_log()
    {
        let _ = env_logger::builder().is_test(true).try_init();
    }

    #[allow(dead_code)]
    fn check_tensor_with_dims<const N: usize>(
        dims: [(usize, usize); N],
        f: impl FnMut(&mut OperationsRecorder, [DiffTensorPtr; N]) -> DiffTensorPtr
    )
    {
        check_tensor_with_dims_with_epsilon(0.01, dims, f);
    }

    fn check_tensor_with_dims_with_epsilon<const N: usize>(
        epsilon: f32,
        dims: [(usize, usize); N],
        f: impl FnMut(&mut OperationsRecorder, [DiffTensorPtr; N]) -> DiffTensorPtr
    )
    {
        init_log();

        let mut recorder = OperationsRecorder::new();

        let values = dims.map(|(a, b)| random_tensor(&mut recorder, a, b));

        check_tensor_inner(epsilon, &mut recorder, values, f);
    }

    fn check_vector<const N: usize>(f: impl FnMut(&mut OperationsRecorder, [DiffTensorPtr; N]) -> DiffTensorPtr)
    {
        init_log();

        let mut recorder = OperationsRecorder::new();

        let values = (0..N).map(|_| random_tensor(&mut recorder, 1, LAYER_CURR)).collect::<Vec<_>>().try_into().unwrap();

        check_tensor_inner(0.01, &mut recorder, values, f);
    }

    fn check_tensor<const N: usize>(f: impl FnMut(&mut OperationsRecorder, [DiffTensorPtr; N]) -> DiffTensorPtr)
    {
        check_tensor_with_epsilon(0.01, f)
    }

    fn check_tensor_with_epsilon<const N: usize>(
        epsilon: f32,
        f: impl FnMut(&mut OperationsRecorder, [DiffTensorPtr; N]) -> DiffTensorPtr
    )
    {
        init_log();

        let mut recorder = OperationsRecorder::new();

        let values = (0..N).map(|_| random_tensor(&mut recorder, LAYER_PREV, LAYER_CURR)).collect::<Vec<_>>().try_into().unwrap();

        check_tensor_inner(epsilon, &mut recorder, values, f);
    }

    fn check_tensor_inner<const N: usize>(
        epsilon: f32,
        recorder: &mut OperationsRecorder,
        values: [(LayerType, DiffTensorPtr); N],
        mut f: impl FnMut(&mut OperationsRecorder, [DiffTensorPtr; N]) -> DiffTensorPtr
    )
    {
        #[cfg(feature = "renderdocapi")]
        crate::RENDERDOC_API.begin_capture();

        let names = ["a", "b", "c"];

        values.iter().zip(names.clone()).for_each(|(x, name)| recorder.name_diff_tensor(x.1, name));

        values.iter().for_each(|x| recorder.allow_discard(x.1.as_value()));

        let out = f(recorder, values.clone().map(|(_, x)| x));

        recorder.name_diff_tensor(out, "out");

        let values_gradient = values.clone().map(|x| x.1.as_gradient().unwrap());

        recorder.finish();

        values_gradient.iter().for_each(|x| recorder.store_tensor_as_output(*x));

        recorder.gradient(out.into());

        dbg!(&recorder);
        recorder.resolve_memory(true);
        dbg!(&recorder);

        let values_gradient = values_gradient.map(|x| recorder.resolve_tensor_ptr(x));

        recorder.calculate(0, true);

        let g = values_gradient.map(|x| recorder.get_tensor_blocking(x));

        let mut new_recorder = OperationsRecorder::new();

        let new_values = values.clone().map(|x| new_recorder.new_tensor_no_gradient(x.0.shape()));

        new_values.iter().for_each(|x| new_recorder.allow_discard(x.as_value()));

        let output = f(&mut new_recorder, new_values);
        let output_value = output.as_value();

        new_recorder.store_tensor_as_output(output_value);

        new_recorder.finish();
        new_recorder.no_gradient();

        new_values.iter().for_each(|x| new_recorder.host_settable(x.as_value()));

        dbg!(&new_recorder);
        new_recorder.resolve_memory(true);
        dbg!(&new_recorder);

        let output_value = new_recorder.resolve_tensor_ptr(output_value);

        let new_values = new_values.map(|x| new_recorder.resolve_tensor_ptr(x.as_value()));

        let mut vals = |values: [LayerType; N]|
        {
            new_values.iter().zip(values.iter()).for_each(|(new_x, x)| new_recorder.set_tensor(*new_x, x.as_ref()));

            new_recorder.calculate(0, true);

            new_recorder.get_tensor_blocking(output_value)
        };

        fn finite_difference(
            original: LayerType,
            mut f: impl FnMut(f32) -> LayerType
        ) -> f32
        {
            let epsilon: f32 = 0.0003;

            let mut f = |x| f(x).iter().zip(original.iter()).map(|(a, b)| a - b).sum::<f32>();

            (-f(epsilon * 2.0) + 8.0 * f(epsilon) - 8.0 * f(-epsilon) + f(-2.0 * epsilon)) / (12.0 * epsilon)
        }

        let fg: [_; N] = values.iter().enumerate().map(|(value_index, (value, _))|
        {
            let mut fg = vec![0.0; value.total_len()];
            for index in 0..fg.len()
            {
                let v = value.clone();

                let this_fg = finite_difference(vals(values.clone().map(|x| x.0)), |epsilon|
                {
                    let epsilon = one_hot(v.clone(), index, epsilon, 0.0);

                    let mut vs = values.clone().map(|x| x.0);
                    vs[value_index] = v.add(epsilon.as_ref());

                    vals(vs)
                });

                fg[index] = this_fg;
            }

            fg
        }).collect::<Vec<_>>().try_into().unwrap();

        let vec_to_layer = |v: Box<[f32]>, mut layer: LayerType|
        {
            layer.swap_raw_values(v);

            layer
        };

        #[cfg(feature = "renderdocapi")]
        crate::RENDERDOC_API.end_capture();

        fg.into_iter().zip(g.into_iter()).zip(values.iter().map(|(a, _)| a)).zip(names).for_each(|(((fg, g), value), name)|
        {
            let fg = vec_to_layer(fg.into(), value.clone());

            eprintln!("CHECKING derivative of {name}: {fg:?} vs {g:?}");
            compare_tensor(fg, g, epsilon);
        });
    }

    fn one_hot(
        dimensions_match: LayerType,
        position: usize,
        value: f32,
        d_value: f32
    ) -> LayerType
    {
        let values = dimensions_match.as_vec().into_iter().enumerate().map(|(i, _)|
        {
            if i == position
            {
                value
            } else
            {
                d_value
            }
        }).collect::<Box<[_]>>();

        let mut layer = dimensions_match.clone();
        layer.swap_raw_values(values);

        layer
    }

    fn random_value() -> f32
    {
        fastrand::f32() * 2.0 - 0.5
    }

    fn random_tensor(recorder: &mut OperationsRecorder, columns: usize, rows: usize) -> (LayerType, DiffTensorPtr)
    {
        let value = LayerType::new_with(rows, columns, random_value);

        (value.clone(), recorder.set_new_tensor_gradientable(value))
    }

    #[test]
    fn subtraction()
    {
        check_tensor(|recorder, [a, b]| recorder.sub(a, b))
    }

    #[test]
    fn addition()
    {
        check_tensor(|recorder, [a, b]| recorder.add(a, b))
    }

    #[test]
    fn multiplication()
    {
        check_tensor(|recorder, [a, b]| recorder.mul_componentwise(a, b))
    }

    #[test]
    fn non_diff_subdiff()
    {
        check_tensor(|recorder, [a, b]|
        {
            let inner_sum = recorder.add(a, b);

            recorder.sub_from_scalar(1.0, inner_sum)
        })
    }

    #[test]
    fn basic_combined()
    {
        check_tensor(|recorder, [a, b]|
        {
            let mul_result = recorder.mul_componentwise(a, b);
            recorder.name_diff_tensor(mul_result, "mul_result");

            recorder.add(mul_result, a)
        })
    }

    #[test]
    fn complex_combined()
    {
        check_tensor_with_epsilon(0.03, |recorder, [a, b]|
        {
            let left = recorder.mul_componentwise(a, b);
            let bb = recorder.pow(b, 2);

            let lefta = recorder.add(left, a);
            let leftab = recorder.add(lefta, b);

            let right = recorder.add(bb, a);

            recorder.sub(leftab, right)
        })
    }

    #[test]
    fn scalar_minus_tensor()
    {
        check_tensor(|recorder, [a, b]|
        {
            let subbed = recorder.sub_from_scalar(13.12, b);

            recorder.add(a, subbed)
        })
    }

    #[test]
    fn relu()
    {
        check_tensor(|recorder, [a, b]|
        {
            let x = recorder.relu(a);
            recorder.add(x, b)
        })
    }

    #[test]
    fn leaky_relu()
    {
        check_tensor_with_epsilon(0.1, |recorder, [a, b]|
        {
            let x = recorder.leaky_relu(a);
            recorder.add(x, b)
        })
    }

    // erf is already an approximation in the impl so this will have a huge error cuz it stacks 2 approximations that are pretty inaccurate
    #[test]
    fn gaussian_relu()
    {
        check_tensor_with_epsilon(0.4, |recorder, [a, b]|
        {
            let x = recorder.gaussian_relu(a);
            recorder.add(x, b)
        })
    }

    // flexing my math functions name knowledge
    #[test]
    fn logistic_function()
    {
        check_tensor(|recorder, [a, b]|
        {
            let x = recorder.sigmoid(a);
            recorder.add(x, b)
        })
    }

    #[test]
    fn hyperbolic_tangent()
    {
        check_tensor(|recorder, [a, b]|
        {
            let x = recorder.tanh(a);
            recorder.add(x, b)
        })
    }

    #[test]
    fn pow()
    {
        check_tensor(|recorder, [a, b]|
        {
            let output = recorder.pow(a, 2);
            recorder.add(output, b)
        })
    }

    #[test]
    fn matrix_multiplication_easy()
    {
        let a_columns = LAYER_PREV + 1;
        check_tensor_with_dims_with_epsilon(0.03, [(a_columns, 2), (1, a_columns)], |recorder, [a, b]|
        {
            recorder.matmulv(a, b)
        })
    }

    #[test]
    fn matrix_multiplication_more()
    {
        let a_columns = LAYER_PREV + 1;
        check_tensor_with_dims_with_epsilon(0.08, [(a_columns, 2), (1, a_columns)], |recorder, [a, b]|
        {
            let mm = recorder.matmulv(a, b);

            let k = recorder.matmulv(a, b);
            let l = recorder.matmulv(a, b);

            let right = recorder.add(k, l);

            recorder.mul_componentwise(mm, right)
        })
    }

    #[test]
    fn matrix_multiplication_lots()
    {
        let a_columns = LAYER_PREV + 1;
        check_tensor_with_dims_with_epsilon(0.1, [(a_columns, 2), (1, a_columns)], |recorder, [a, b]|
        {
            let mm = recorder.matmulv(a, b);

            let k = recorder.matmulv(a, b);
            let right = recorder.matmulv_add(a, b, k);

            recorder.mul_componentwise(mm, right)
        })
    }

    fn create_targets() -> OneHotLayer
    {
        create_targets_with_size(LAYER_CURR)
    }

    fn create_targets_with_size(size: usize) -> OneHotLayer
    {
        let pos = fastrand::usize(0..size);

        OneHotLayer::new([[pos].into()].into(), 1, size, 1)
    }

    #[test]
    fn matrix_multiplication_one_hot()
    {
        let a_columns = LAYER_PREV + 1;
        let targets = create_targets_with_size(a_columns);
        check_tensor_with_dims_with_epsilon(0.03, [(a_columns, 2), (1, a_columns)], |recorder, [a, b]|
        {
            let targets_index = recorder.new_one_hot(1, a_columns, 1);
            recorder.set_one_hot_data(targets_index, targets.clone());

            let mm = recorder.matmulv(a, b);

            let k = recorder.matmulv(a, b);
            let right = recorder.matmul_onehotv_add(a, targets_index, k);

            recorder.mul_componentwise(mm, right)
        })
    }

    #[test]
    fn softmax_cross_entropy_complicated()
    {
        let targets = create_targets();
        check_vector(|recorder, [a]|
        {
            let targets_index = recorder.new_one_hot(1, LAYER_CURR, 1);
            recorder.set_one_hot_data(targets_index, targets.clone());

            let atwo = recorder.add_scalar(a, 2.0);

            recorder.softmax_cross_entropy(atwo, targets_index).1
        })
    }

    #[test]
    fn double_dependency()
    {
        check_tensor(|recorder, [a, b]|
        {
            let ab = recorder.mul_componentwise(a, b);
            recorder.name_diff_tensor(ab, "ab");

            let abb = recorder.mul_componentwise(ab, b);
            recorder.name_diff_tensor(abb, "abb");

            recorder.add(ab, abb)
        })
    }

    #[test]
    fn simple_sum_state()
    {
        let loops_count = 3;
        let is: Vec<OwnedInputType> = (0..loops_count).map(|_| LayerType::new_with(LAYER_CURR, LAYER_PREV, random_value).into()).collect();

        check_tensor(|recorder, [a, b]|
        {
            recorder.allow_unread(a.as_value());

            let shape = recorder.tensor_shape(a.as_value());

            let i = recorder.new_tensor_no_gradient(shape).as_value();
            recorder.name_tensor(i, "i");

            let final_state_selector = recorder.phi_other_selector(a);

            let loop_index = recorder.begin_loop(vec![i.into()]);

            let ai = recorder.mul_componentwise(a, DiffTensorPtr::no_gradient(i));
            recorder.name_diff_tensor(ai, "ai");

            let final_selected = recorder.select_tensor(final_state_selector);
            recorder.name_diff_tensor(final_selected, "final_selected");

            let final_state = recorder.add(final_selected, ai);
            recorder.name_diff_tensor(final_state, "final_state");

            recorder.set_phi_other_selector(final_state_selector, final_state);

            recorder.end_loop(loop_index);

            recorder.set_loop_times(loop_index, loops_count);
            recorder.set_loop_inputs(loop_index, is.iter().cloned().collect::<Vec<_>>());

            recorder.add(b, final_state)
        })
    }

    #[test]
    fn weird_sum_thing()
    {
        let loops_count = 3;

        let zeros = LayerType::new(LAYER_CURR, LAYER_PREV);
        let is: Vec<OwnedInputType> = (0..loops_count).map(|_| LayerType::new_with(LAYER_CURR, LAYER_PREV, random_value).into()).collect();

        check_tensor(|recorder, [a, b]|
        {
            recorder.allow_unread(b.as_value());

            let shape = recorder.tensor_shape(a.as_value());

            let i = recorder.new_tensor_no_gradient(shape).as_value();
            recorder.name_tensor(i, "i");

            let zeros = recorder.set_new_tensor_gradientable(zeros.clone());
            recorder.name_diff_tensor(zeros, "zeros");

            recorder.store_tensor_until_end(zeros.as_value());

            let bc_selector = recorder.phi_other_selector(zeros);

            let loop_index = recorder.begin_loop(vec![i.into()]);

            let bc = {
                let i = DiffTensorPtr::no_gradient(i);
                recorder.name_diff_tensor(i, "i");

                let bc_selected = recorder.select_tensor(bc_selector);

                let bc_added = recorder.add(bc_selected, b);
                recorder.name_diff_tensor(bc_added, "bc_added");

                let bis = recorder.mul_componentwise(bc_added, i);
                recorder.name_diff_tensor(bis, "bis");

                recorder.add(bis, b)
            };

            recorder.name_diff_tensor(bc, "bc");

            recorder.set_phi_other_selector(bc_selector, bc);

            recorder.end_loop(loop_index);

            recorder.set_loop_times(loop_index, loops_count);
            recorder.set_loop_inputs(loop_index, is.iter().cloned().collect::<Vec<_>>());

            recorder.add(bc, a)
        })
    }

    #[test]
    fn simple_sum_multi_state()
    {
        let loops_count = 3;
        let is: Vec<OwnedInputType> = (0..loops_count).map(|_| LayerType::new_with(LAYER_CURR, LAYER_PREV, random_value).into()).collect();
        let ms: Vec<OwnedInputType> = (0..loops_count).map(|_| LayerType::new_with(LAYER_CURR, LAYER_PREV, random_value).into()).collect();

        check_tensor(|recorder, [a, b]|
        {
            recorder.allow_unread(a.as_value());

            let shape = recorder.tensor_shape(a.as_value());

            let i = recorder.new_tensor_no_gradient(shape).as_value();
            recorder.name_tensor(i, "i");

            let m = recorder.new_tensor_no_gradient(shape).as_value();
            recorder.name_tensor(m, "m");

            let final_state_selector = recorder.phi_other_selector(a);

            let loop_index = recorder.begin_loop(vec![m.into(), i.into()]);

            let ai = recorder.mul_componentwise(a, DiffTensorPtr::no_gradient(i));
            recorder.name_diff_tensor(ai, "ai");

            let aim = recorder.mul_componentwise(ai, DiffTensorPtr::no_gradient(m));
            recorder.name_diff_tensor(aim, "aim");

            let final_selected = recorder.select_tensor(final_state_selector);
            recorder.name_diff_tensor(final_selected, "final_selected");

            let final_state = recorder.add(final_selected, aim);
            recorder.name_diff_tensor(final_state, "final_state");

            recorder.set_phi_other_selector(final_state_selector, final_state);

            recorder.end_loop(loop_index);

            recorder.set_loop_times(loop_index, loops_count);

            let inputs: Vec<_> = is.iter().cloned().zip(ms.iter().cloned())
                .flat_map(|(i, m)| [i, m])
                .collect();

            recorder.set_loop_inputs(loop_index, inputs);

            recorder.add(b, final_state)
        })
    }

    #[test]
    fn sum_state_more()
    {
        let loops_count = 3;
        let is: Vec<OwnedInputType> = (0..loops_count).map(|_| LayerType::new_with(LAYER_CURR, LAYER_PREV, random_value).into()).collect();

        check_tensor(|recorder, [a, b]|
        {
            let shape = recorder.tensor_shape(a.as_value());

            let i = recorder.new_tensor_no_gradient(shape).as_value();
            recorder.name_tensor(i, "i");

            recorder.allow_reassign(i);

            let final_state_selector = recorder.phi_other_selector(a);

            let loop_index = recorder.begin_loop(vec![i.into()]);

            let ai = recorder.mul_componentwise(a, DiffTensorPtr::no_gradient(i));
            recorder.name_diff_tensor(ai, "ai");

            let final_selected = recorder.select_tensor(final_state_selector);
            recorder.name_diff_tensor(final_selected, "final_selected");

            let intermediate = recorder.mul_componentwise(b, final_selected);
            recorder.name_diff_tensor(intermediate, "intermediate");

            let final_state = recorder.add(intermediate, ai);
            recorder.name_diff_tensor(final_state, "final_state");

            recorder.set_phi_other_selector(final_state_selector, final_state);

            recorder.end_loop(loop_index);

            recorder.set_loop_times(loop_index, loops_count);
            recorder.set_loop_inputs(loop_index, is.iter().cloned().collect::<Vec<_>>());

            recorder.add(b, final_state)
        })
    }

    #[test]
    fn stateful_loop()
    {
        let loops_count = 3;
        let is: Vec<OwnedInputType> = (0..loops_count + 2).map(|_| LayerType::new_with(LAYER_CURR, LAYER_PREV, random_value).into()).collect();

        check_tensor_with_epsilon(0.04, |recorder, [a, b]|
        {
            let s0 = {
                let s0i = recorder.set_new_tensor(is[0].clone().into_normal()).as_value();
                recorder.name_tensor(s0i, "s0i");

                recorder.store_tensor_until_end(s0i);

                recorder.mul_componentwise(a, DiffTensorPtr::no_gradient(s0i))
            };

            recorder.name_diff_tensor(s0, "s0");

            let s1 = {
                let s1i = recorder.set_new_tensor(is[1].clone().into_normal()).as_value();
                recorder.name_tensor(s1i, "s1i");

                recorder.store_tensor_until_end(s1i);

                let r = recorder.mul_componentwise(a, DiffTensorPtr::no_gradient(s1i));
                recorder.name_diff_tensor(r, "r");

                recorder.mul_componentwise(r, s0)
            };

            recorder.name_diff_tensor(s1, "s1");

            let combined_state = recorder.add(s0, s1);

            recorder.name_diff_tensor(combined_state, "combined_state");

            let shape = recorder.tensor_shape(a.as_value());

            let i = recorder.new_tensor_no_gradient(shape).as_value();
            recorder.name_tensor(i, "i");

            let final_state_selector = recorder.phi_other_selector(combined_state);

            let loop_index = recorder.begin_loop(vec![i.into()]);

            let ai = recorder.mul_componentwise(a, DiffTensorPtr::no_gradient(i));
            recorder.name_diff_tensor(ai, "ai");

            let s2 = recorder.mul_componentwise(ai, s1);
            recorder.name_diff_tensor(s2, "s2");

            let final_combined_selected = recorder.select_tensor(final_state_selector);
            recorder.name_diff_tensor(final_combined_selected, "final_combined_selected");

            let final_combined_state = recorder.add(final_combined_selected, s2);
            recorder.name_diff_tensor(final_combined_state, "final_combined_state");

            recorder.set_phi_other_selector(final_state_selector, final_combined_state);

            recorder.end_loop(loop_index);

            recorder.set_loop_times(loop_index, loops_count);
            recorder.set_loop_inputs(loop_index, is.iter().cloned().skip(2).collect::<Vec<_>>());

            recorder.add(b, final_combined_state)
        })
    }

    #[test]
    fn stateful_whatever_loop()
    {
        let loops_count = 3;

        let input_size = LAYER_PREV;
        let hidden_size = LAYER_CURR;
        let output_size = 2;

        let is: Vec<OwnedInputType> = (0..loops_count + 2).map(|_| LayerType::new_with(input_size, 1, fastrand::f32).into()).collect();

        check_tensor_with_dims([(input_size, hidden_size)], |recorder, [a]|
        {
            let mut create_input = |input: OwnedInputType| -> TensorPtr
            {
                let input = recorder.set_new_tensor(input.into_normal());
                recorder.name_diff_tensor(input, "input");

                recorder.store_tensor_until_end(input.as_value());

                input.as_value()
            };

            let i0 = create_input(is[0].clone());
            let i1 = create_input(is[1].clone());

            let do_one = |
                recorder: &mut OperationsRecorder,
                state: Option<DiffTensorPtr>,
                input: TensorPtr
            | -> DiffTensorPtr
            {
                let mut gate = recorder.matmulv(a, DiffTensorPtr::no_gradient(input));
                recorder.name_diff_tensor(gate, "gate");

                if let Some(state) = state
                {
                    gate = recorder.add(gate, state);
                }

                gate
            };

            let s0 = do_one(recorder, None, i0);
            recorder.name_diff_tensor(s0, "s0");

            let s1 = do_one(recorder, Some(s0), i1);
            recorder.name_diff_tensor(s1, "s1");

            let i = recorder.new_tensor_no_gradient(TensorShape{rows: input_size, columns: 1, batch_size: 1}).as_value();
            recorder.name_tensor(i, "loop_i");

            let target = recorder.new_one_hot(1, output_size, 1);
            recorder.name_one_hot(target, "loop_target");

            let previous_state_selector = recorder.phi_other_selector(s1);

            let loop_index = recorder.begin_loop(vec![i.into()]);

            let previous_state_selected = recorder.select_tensor(previous_state_selector);

            let s2 = do_one(recorder, Some(previous_state_selected), i);
            recorder.name_diff_tensor(s2, "s2");

            recorder.set_phi_other_selector(previous_state_selector, s2);

            recorder.end_loop(loop_index);

            recorder.set_loop_times(loop_index, loops_count);

            let inputs_targets: Vec<_> = is.iter().cloned().skip(2)
                .collect();

            recorder.set_loop_inputs(loop_index, inputs_targets);

            s2
        })
    }

    #[test]
    fn stateful_bisected()
    {
        let loops_count = 2;

        let input_size = LAYER_PREV;
        let hidden_size = LAYER_CURR;
        let output_size = 2;

        let is: Vec<OwnedInputType> = (0..loops_count + 1).map(|_| LayerType::new_with(input_size, 1, fastrand::f32).into()).collect();
        let targets: Vec<OneHotLayer> = (0..loops_count + 1).map(|_|
        {
            OneHotLayer::new([[fastrand::usize(0..output_size)].into()].into(), 1, output_size, 1)
        }).collect();

        check_tensor_with_dims_with_epsilon(0.04, [(input_size, hidden_size)], |recorder, [a]|
        {
            let mut create_input = |input: OwnedInputType| -> TensorPtr
            {
                let input = recorder.set_new_tensor(input.into_normal());
                recorder.name_diff_tensor(input, "input");

                recorder.store_tensor_until_end(input.as_value());

                input.as_value()
            };

            let i0 = create_input(is[0].clone());

            let mut create_target = |targets_values: OneHotLayer| -> OneHotIndex
            {
                let targets = recorder.new_one_hot(1, output_size, 1);
                recorder.name_one_hot(targets, "targets");

                recorder.set_one_hot_data(targets, targets_values);

                targets
            };

            let t0 = create_target(targets[0].clone());

            let do_one = |
                recorder: &mut OperationsRecorder,
                input: TensorPtr,
                targets: OneHotIndex
            | -> DiffTensorPtr
            {
                let gate = recorder.matmulv(a, DiffTensorPtr::no_gradient(input));
                recorder.name_diff_tensor(gate, "gate");

                recorder.softmax_cross_entropy(gate, targets).1
            };

            let s0_loss = do_one(recorder, i0, t0);
            recorder.name_diff_tensor(s0_loss, "s0_loss");

            let i = recorder.new_tensor_no_gradient(TensorShape{rows: input_size, columns: 1, batch_size: 1}).as_value();
            recorder.name_tensor(i, "loop_i");

            let target = recorder.new_one_hot(1, output_size, 1);
            recorder.name_one_hot(target, "loop_target");

            let final_state_selector = recorder.phi_other_selector(s0_loss);

            let loop_index = recorder.begin_loop(vec![i.into(), target.into()]);

            let s2_loss = do_one(recorder, i, target);
            recorder.name_diff_tensor(s2_loss, "s2_loss");

            let final_combined_selected = recorder.select_tensor(final_state_selector);
            recorder.name_diff_tensor(final_combined_selected, "final_combined_selected");

            let final_combined_state = recorder.add(final_combined_selected, s2_loss);
            recorder.name_diff_tensor(final_combined_state, "final_combined_state");

            recorder.set_phi_other_selector(final_state_selector, final_combined_state);

            recorder.end_loop(loop_index);

            recorder.set_loop_times(loop_index, loops_count);

            let inputs_targets: Vec<_> = is.iter().cloned().zip(targets.iter().cloned()).skip(1)
                .flat_map(|(i, t)| [i, OwnedInputType::OneHot(t)])
                .collect();

            recorder.set_loop_inputs(loop_index, inputs_targets);

            final_combined_state
        })
    }

    #[test]
    fn stateful_no_b_loop()
    {
        let loops_count = 3;

        let input_size = LAYER_PREV;
        let hidden_size = LAYER_CURR;
        let output_size = 2;

        let is: Vec<OwnedInputType> = (0..loops_count + 2).map(|_| LayerType::new_with(input_size, 1, fastrand::f32).into()).collect();
        let targets: Vec<OneHotLayer> = (0..loops_count + 2).map(|_|
        {
            OneHotLayer::new([[fastrand::usize(0..output_size)].into()].into(), 1, output_size, 1)
        }).collect();

        check_tensor_with_dims_with_epsilon(0.025, [(input_size, hidden_size)], |recorder, [a]|
        {
            let mut create_input = |input: OwnedInputType| -> TensorPtr
            {
                let input = recorder.set_new_tensor(input.into_normal());
                recorder.name_diff_tensor(input, "input");

                recorder.store_tensor_until_end(input.as_value());

                input.as_value()
            };

            let i0 = create_input(is[0].clone());
            let i1 = create_input(is[1].clone());

            let mut create_target = |targets_values: OneHotLayer| -> OneHotIndex
            {
                let targets = recorder.new_one_hot(1, output_size, 1);
                recorder.name_one_hot(targets, "targets");

                recorder.set_one_hot_data(targets, targets_values);

                targets
            };

            let t0 = create_target(targets[0].clone());
            let t1 = create_target(targets[1].clone());

            let do_one = |
                recorder: &mut OperationsRecorder,
                state: Option<DiffTensorPtr>,
                input: TensorPtr,
                targets: OneHotIndex
            | -> (DiffTensorPtr, DiffTensorPtr)
            {
                let mut gate = recorder.matmulv(a, DiffTensorPtr::no_gradient(input));
                recorder.name_diff_tensor(gate, "gate");

                if let Some(state) = state
                {
                    gate = recorder.add(gate, state);
                }

                (gate, recorder.softmax_cross_entropy(gate, targets).1)
            };

            let (s0, s0_loss) = do_one(recorder, None, i0, t0);
            recorder.name_diff_tensor(s0, "s0");
            recorder.name_diff_tensor(s0_loss, "s0_loss");

            let (s1, s1_loss) = do_one(recorder, Some(s0), i1, t1);
            recorder.name_diff_tensor(s1, "s1");
            recorder.name_diff_tensor(s1_loss, "s1_loss");

            let compound_loss = recorder.add(s0_loss, s1_loss);
            recorder.name_diff_tensor(compound_loss, "compound_loss");

            let i = recorder.new_tensor_no_gradient(TensorShape{rows: input_size, columns: 1, batch_size: 1}).as_value();
            recorder.name_tensor(i, "loop_i");

            let target = recorder.new_one_hot(1, output_size, 1);
            recorder.name_one_hot(target, "loop_target");

            let final_state_selector = recorder.phi_other_selector(compound_loss);
            let previous_state_selector = recorder.phi_other_selector(s1);

            let loop_index = recorder.begin_loop(vec![i.into(), target.into()]);

            let previous_state_selected = recorder.select_tensor(previous_state_selector);

            let (s2, s2_loss) = do_one(recorder, Some(previous_state_selected), i, target);
            recorder.name_diff_tensor(s2, "s2");
            recorder.name_diff_tensor(s2_loss, "s2_loss");

            recorder.set_phi_other_selector(previous_state_selector, s2);

            let final_combined_selected = recorder.select_tensor(final_state_selector);
            recorder.name_diff_tensor(final_combined_selected, "final_combined_selected");

            let final_combined_state = recorder.add(final_combined_selected, s2_loss);
            recorder.name_diff_tensor(final_combined_state, "final_combined_state");

            recorder.set_phi_other_selector(final_state_selector, final_combined_state);

            recorder.end_loop(loop_index);

            recorder.set_loop_times(loop_index, loops_count);

            let inputs_targets: Vec<_> = is.iter().cloned().zip(targets.iter().cloned()).skip(2)
                .flat_map(|(i, t)| [i, OwnedInputType::OneHot(t)])
                .collect();

            recorder.set_loop_inputs(loop_index, inputs_targets);

            final_combined_state
        })
    }

    #[test]
    fn stateful_pls_loop()
    {
        let loops_count = 3;

        let input_size = LAYER_PREV;
        let hidden_size = LAYER_CURR;
        let output_size = 2;

        let zeros = LayerType::new(hidden_size, output_size);
        let is: Vec<OwnedInputType> = (0..loops_count + 2).map(|_| LayerType::new_with(input_size, 1, fastrand::f32).into()).collect();
        let targets: Vec<OneHotLayer> = (0..loops_count + 2).map(|_|
        {
            OneHotLayer::new([[fastrand::usize(0..output_size)].into()].into(), 1, output_size, 1)
        }).collect();

        check_tensor_with_dims_with_epsilon(0.02, [(input_size, hidden_size)], |recorder, [a]|
        {
            let mut create_input = |input: OwnedInputType| -> TensorPtr
            {
                let input = recorder.set_new_tensor(input.into_normal());
                recorder.name_diff_tensor(input, "input");

                recorder.store_tensor_until_end(input.as_value());

                input.as_value()
            };

            let i0 = create_input(is[0].clone());
            let i1 = create_input(is[1].clone());

            let mut create_target = |targets_values: OneHotLayer| -> OneHotIndex
            {
                let targets = recorder.new_one_hot(1, output_size, 1);
                recorder.name_one_hot(targets, "targets");

                recorder.set_one_hot_data(targets, targets_values);

                targets
            };

            let t0 = create_target(targets[0].clone());
            let t1 = create_target(targets[1].clone());

            let do_one = |
                recorder: &mut OperationsRecorder,
                state: Option<DiffTensorPtr>,
                input: TensorPtr,
                targets: OneHotIndex
            | -> (DiffTensorPtr, DiffTensorPtr)
            {
                let mut gate = recorder.matmulv(a, DiffTensorPtr::no_gradient(input));
                recorder.name_diff_tensor(gate, "gate");

                if let Some(state) = state
                {
                    gate = recorder.add(gate, state);
                }

                (gate, recorder.softmax_cross_entropy(gate, targets).1)
            };

            let (s0, s0_loss) = do_one(recorder, None, i0, t0);
            recorder.name_diff_tensor(s0, "s0");
            recorder.name_diff_tensor(s0_loss, "s0_loss");

            let (s1, s1_loss) = do_one(recorder, Some(s0), i1, t1);
            recorder.name_diff_tensor(s1, "s1");
            recorder.name_diff_tensor(s1_loss, "s1_loss");

            let compound_loss = recorder.add(s0_loss, s1_loss);
            recorder.name_diff_tensor(compound_loss, "compound_loss");

            let i = recorder.new_tensor_no_gradient(TensorShape{rows: input_size, columns: 1, batch_size: 1}).as_value();
            recorder.name_tensor(i, "loop_i");

            let target = recorder.new_one_hot(1, output_size, 1);
            recorder.name_one_hot(target, "loop_target");

            let final_state_selector = recorder.phi_other_selector(compound_loss);
            let previous_state_selector = recorder.phi_other_selector(s1);

            let zeros = recorder.set_new_tensor_gradientable(zeros.clone());
            recorder.name_diff_tensor(zeros, "zeros");

            recorder.store_tensor_until_end(zeros.as_value());

            let loop_index = recorder.begin_loop(vec![i.into(), target.into()]);

            let previous_state_selected = recorder.select_tensor(previous_state_selector);

            let (s2, s2_loss) = do_one(recorder, Some(previous_state_selected), i, target);
            recorder.name_diff_tensor(s2, "s2");
            recorder.name_diff_tensor(s2_loss, "s2_loss");

            recorder.set_phi_other_selector(previous_state_selector, s2);

            let final_combined_selected = recorder.select_tensor(final_state_selector);
            recorder.name_diff_tensor(final_combined_selected, "final_combined_selected");

            let final_combined_state = recorder.add(final_combined_selected, s2_loss);
            recorder.name_diff_tensor(final_combined_state, "final_combined_state");

            recorder.set_phi_other_selector(final_state_selector, final_combined_state);

            recorder.end_loop(loop_index);

            recorder.set_loop_times(loop_index, loops_count);

            let inputs_targets: Vec<_> = is.iter().cloned().zip(targets.iter().cloned()).skip(2)
                .flat_map(|(i, t)| [i, OwnedInputType::OneHot(t)])
                .collect();

            recorder.set_loop_inputs(loop_index, inputs_targets);

            final_combined_state
        })
    }

    #[test]
    fn stateful_more_loop()
    {
        let loops_count = 3;

        let input_size = LAYER_PREV;
        let hidden_size = LAYER_CURR;
        let output_size = 2;

        let is: Vec<OwnedInputType> = (0..loops_count + 2).map(|_| LayerType::new_with(input_size, 1, fastrand::f32).into()).collect();
        let targets: Vec<OneHotLayer> = (0..loops_count + 2).map(|_|
        {
            OneHotLayer::new([[fastrand::usize(0..output_size)].into()].into(), 1, output_size, 1)
        }).collect();

        check_tensor_with_dims_with_epsilon(0.3, [(input_size, hidden_size), (hidden_size, output_size)], |recorder, [a, b]|
        {
            let mut create_input = |input: OwnedInputType| -> TensorPtr
            {
                let input = recorder.set_new_tensor(input.into_normal());
                recorder.name_diff_tensor(input, "input");

                recorder.store_tensor_until_end(input.as_value());

                input.as_value()
            };

            let i0 = create_input(is[0].clone());
            let i1 = create_input(is[1].clone());

            let mut create_target = |targets_values: OneHotLayer| -> OneHotIndex
            {
                let targets = recorder.new_one_hot(1, output_size, 1);
                recorder.name_one_hot(targets, "targets");

                recorder.set_one_hot_data(targets, targets_values);

                targets
            };

            let t0 = create_target(targets[0].clone());
            let t1 = create_target(targets[1].clone());

            let do_one = |
                recorder: &mut OperationsRecorder,
                state: Option<DiffTensorPtr>,
                input: TensorPtr,
                targets: OneHotIndex
            | -> (DiffTensorPtr, DiffTensorPtr)
            {
                let mut gate = recorder.matmulv(a, DiffTensorPtr::no_gradient(input));
                recorder.name_diff_tensor(gate, "gate");

                if let Some(state) = state
                {
                    let state_new = recorder.mul_scalar(state, 0.5);

                    let mm = recorder.matmulv(b, state_new);
                    recorder.name_diff_tensor(mm, "mm");

                    gate = recorder.add(gate, mm);
                }

                (gate, recorder.softmax_cross_entropy(gate, targets).1)
            };

            let (s0, s0_loss) = do_one(recorder, None, i0, t0);
            recorder.name_diff_tensor(s0, "s0");
            recorder.name_diff_tensor(s0_loss, "s0_loss");

            let (s1, s1_loss) = do_one(recorder, Some(s0), i1, t1);
            recorder.name_diff_tensor(s1, "s1");
            recorder.name_diff_tensor(s1_loss, "s1_loss");

            let compound_loss = recorder.add(s0_loss, s1_loss);
            recorder.name_diff_tensor(compound_loss, "compound_loss");

            let i = recorder.new_tensor_no_gradient(TensorShape{rows: input_size, columns: 1, batch_size: 1}).as_value();
            recorder.name_tensor(i, "loop_i");

            let target = recorder.new_one_hot(1, output_size, 1);
            recorder.name_one_hot(target, "loop_target");

            let final_state_selector = recorder.phi_other_selector(compound_loss);
            let previous_state_selector = recorder.phi_other_selector(s1);

            let loop_index = recorder.begin_loop(vec![i.into(), target.into()]);

            let previous_state_selected = recorder.select_tensor(previous_state_selector);

            let (s2, s2_loss) = do_one(recorder, Some(previous_state_selected), i, target);
            recorder.name_diff_tensor(s2, "s2");
            recorder.name_diff_tensor(s2_loss, "s2_loss");

            recorder.set_phi_other_selector(previous_state_selector, s2);

            let final_combined_selected = recorder.select_tensor(final_state_selector);
            recorder.name_diff_tensor(final_combined_selected, "final_combined_selected");

            let final_combined_state = recorder.add(final_combined_selected, s2_loss);
            recorder.name_diff_tensor(final_combined_state, "final_combined_state");

            recorder.set_phi_other_selector(final_state_selector, final_combined_state);

            recorder.end_loop(loop_index);

            recorder.set_loop_times(loop_index, loops_count);

            let inputs_targets: Vec<_> = is.iter().cloned().zip(targets.iter().cloned()).skip(2)
                .flat_map(|(i, t)| [i, OwnedInputType::OneHot(t)])
                .collect();

            recorder.set_loop_inputs(loop_index, inputs_targets);

            final_combined_state
        })
    }

    fn run_single_operation<const N: usize>(
        init_info: WgpuInitInfo,
        values: [LayerType; N],
        f: impl FnOnce(&mut OperationsRecorder, [DiffTensorPtr; N]) -> DiffTensorPtr
    ) -> LayerType
    {
        let mut recorder = OperationsRecorder::from_init_info(init_info);

        let values = values.map(|x| recorder.set_new_tensor(x));

        values.iter().for_each(|x|
        {
            recorder.allow_discard(x.as_value());
        });

        let output = f(&mut recorder, values);
        let output_value = output.as_value();

        recorder.store_tensor_as_output(output_value);

        recorder.finish();
        recorder.no_gradient();

        recorder.resolve_memory(false);

        let output_value = recorder.resolve_tensor_ptr(output_value);

        recorder.calculate(0, true);

        recorder.get_tensor_blocking(output_value)
    }

    fn big_random_value() -> f32
    {
        (fastrand::f32() - 0.5) * 10.0
    }

    fn compare_outputs(
        cpu_output: LayerType,
        gpu_output: LayerType,
        description: &str,
        i: usize,
        on_unequal: impl FnOnce()
    )
    {
        let mut difference = (0.0, 0.0);
        let is_equal = cpu_output.iter().zip(gpu_output.iter()).all(|(a, b)|
        {
            let is_equal = if (*a - *b).abs() < (0.000001 * i as f32) { true } else { close_enough(*a, *b, 0.001) };

            if !is_equal { difference = (*a, *b) }

            is_equal
        });

        let status = if is_equal { "correct" } else { "wrong" };

        eprintln!("{description} = {status}");

        if !is_equal
        {
            on_unequal();
            panic!("different:\n{difference:?}\n{cpu_output:?}\ndoes not equal\n{gpu_output:?}");
        }
    }

    #[test]
    fn sum_tensor_equivalent()
    {
        let init_info = WgpuInitInfo::new();

        for i in 2..255
        {
            let rows = fastrand::usize(1..i);
            let batch_size = fastrand::usize(1..i);

            let value_shape = TensorShape{rows, columns: 1, batch_size};
            let output_shape = TensorShape{rows: 1, columns: 1, batch_size};

            let value = LayerType::new_with_full(value_shape, big_random_value);

            let mut cpu_output = LayerType::repeat_full(output_shape, 0.0);
            cpu_output.as_mut().sum_tensor_into(value.as_ref());

            let gpu_output = run_single_operation(init_info.clone(), [value], |recorder, [value]| recorder.sum_tensor(value));

            let description = format!("rows: {rows}, batch_size: {batch_size}");
            compare_outputs(cpu_output, gpu_output, &description, i, || {});
        }
    }

    #[test]
    fn max_tensor_equivalent()
    {
        let init_info = WgpuInitInfo::new();

        for i in 2..255
        {
            let rows = fastrand::usize(1..i);
            let batch_size = fastrand::usize(1..i);

            let value_shape = TensorShape{rows, columns: 1, batch_size};
            let output_shape = TensorShape{rows: 1, columns: 1, batch_size};

            let value = LayerType::new_with_full(value_shape, big_random_value);

            let mut cpu_output = LayerType::repeat_full(output_shape, 0.0);
            cpu_output.as_mut().max_tensor_into(value.as_ref());

            let gpu_output = run_single_operation(init_info.clone(), [value], |recorder, [value]| recorder.max_tensor(value));

            let description = format!("rows: {rows}, batch_size: {batch_size}");
            compare_outputs(cpu_output, gpu_output, &description, i, || {});
        }
    }

    #[test]
    fn matmulv_equivalent()
    {
        let init_info = WgpuInitInfo::new();

        for i in 2..255
        {
            let rows = fastrand::usize(1..i);
            let columns = fastrand::usize(1..i);
            let batch_size = fastrand::usize(1..i);

            let a_batch_size = if fastrand::bool() { 1 } else { batch_size };
            let a_shape = TensorShape{rows, columns, batch_size: a_batch_size};
            let b_shape = TensorShape{rows: columns, columns: 1, batch_size};
            let output_shape = TensorShape{rows, columns: 1, batch_size};

            let a = LayerType::new_with_full(a_shape, big_random_value);
            let b = LayerType::new_with_full(b_shape, big_random_value);

            let mut cpu_output = LayerType::repeat_full(output_shape, 0.0);
            cpu_output.as_mut().as_vector_mut().matmulv_into(a.as_ref(), b.as_ref().as_vector_ref());

            let gpu_output = run_single_operation(init_info.clone(), [a, b], |recorder, [a, b]| recorder.matmulv(a, b));

            let description = format!("rows: {rows}, columns: {columns}, batch_size: {batch_size}, a_batch_size: {a_batch_size}");
            compare_outputs(cpu_output, gpu_output, &description, i, || {});
        }
    }

    #[test]
    fn matmul_onehotv_equivalent()
    {
        let init_info = WgpuInitInfo::new();

        for i in 2..255
        {
            let rows = fastrand::usize(1..i);
            let columns = fastrand::usize(1..i);
            let batch_size = fastrand::usize(1..i);

            let a_batch_size = if fastrand::bool() { 1 } else { batch_size };
            let a_shape = TensorShape{rows, columns, batch_size: a_batch_size};
            let output_shape = TensorShape{rows, columns: 1, batch_size};

            let a = LayerType::new_with_full(a_shape, big_random_value);

            let count = fastrand::usize(1..3);

            let b_positions = iter::repeat_with(||
            {
                vec![if fastrand::bool() { u32::MAX as usize } else { fastrand::usize(0..columns) }].into_boxed_slice()
            }).take(batch_size).collect();

            let b = OneHotLayer::new(
                b_positions,
                count,
                columns,
                batch_size
            );

            let mut cpu_output = LayerType::repeat_full(output_shape, 0.0);
            cpu_output
                .as_mut()
                .as_vector_mut()
                .matmul_onehotv_add_into(a.as_ref(), &b, LayerType::repeat_full(output_shape, 0.0).as_ref().as_vector_ref());

            let gpu_output = run_single_operation(init_info.clone(), [a], |recorder, [a]|
            {
                let b_index = recorder.new_one_hot(count, columns, batch_size);
                recorder.set_one_hot_data(b_index, b.clone());

                recorder.matmul_onehotv(a, b_index)
            });

            let description = format!("rows: {rows}, columns: {columns}, batch_size: {batch_size}, a_batch_size: {a_batch_size}");
            compare_outputs(cpu_output, gpu_output, &description, i, ||
            {
                eprintln!("b: {b:?}");
            });
        }
    }

    #[test]
    fn outer_product_equivalent()
    {
        let init_info = WgpuInitInfo::new();

        for i in 2..255
        {
            let rows = fastrand::usize(1..i);
            let columns = fastrand::usize(1..i);

            let max_batches = ((65535 / (rows * columns)) as usize).min(i);
            let batch_size = if max_batches == 1 { 1 } else { fastrand::usize(1..max_batches) };

            let a_batch_size = batch_size;
            let a_shape = TensorShape{rows, columns: 1, batch_size: a_batch_size};
            let b_shape = TensorShape{rows: columns, columns: 1, batch_size};
            let output_shape = TensorShape{rows, columns, batch_size};

            let a = LayerType::new_with_full(a_shape, big_random_value);
            let b = LayerType::new_with_full(b_shape, big_random_value);

            let mut cpu_output = LayerType::repeat_full(output_shape, 0.0);
            cpu_output.as_mut().outer_product_into(a.as_ref().as_vector_ref(), b.as_ref().as_vector_ref());

            let gpu_output = run_single_operation(init_info.clone(), [a, b], |recorder, [a, b]| recorder.outer_product(a, b));

            let description = format!("rows: {rows}, columns: {columns}, batch_size: {batch_size}, a_batch_size: {a_batch_size}");
            compare_outputs(cpu_output, gpu_output, &description, i, || {});
        }
    }

    #[test]
    fn outer_product_onehot_equivalent()
    {
        let init_info = WgpuInitInfo::new();

        for i in 2..255
        {
            let rows = fastrand::usize(1..i);
            let columns = fastrand::usize(1..i);

            let max_batches = ((65535 / (rows * columns)) as usize).min(i);
            let batch_size = if max_batches == 1 { 1 } else { fastrand::usize(1..max_batches) };

            let a_batch_size = batch_size;
            let a_shape = TensorShape{rows, columns: 1, batch_size: a_batch_size};
            let output_shape = TensorShape{rows, columns, batch_size};

            let a = LayerType::new_with_full(a_shape, big_random_value);

            let count = fastrand::usize(1..3);

            let b_positions = iter::repeat_with(||
            {
                vec![if fastrand::bool() { u32::MAX as usize } else { fastrand::usize(0..columns) }].into_boxed_slice()
            }).take(batch_size).collect();

            let b = OneHotLayer::new(
                b_positions,
                count,
                columns,
                batch_size
            );

            let mut cpu_output = LayerType::repeat_full(output_shape, 0.0);
            cpu_output.as_mut().outer_product_one_hot_into(a.as_ref().as_vector_ref(), &b);

            let gpu_output = run_single_operation(init_info.clone(), [a], |recorder, [a]|
            {
                let b_index = recorder.new_one_hot(count, columns, batch_size);
                recorder.set_one_hot_data(b_index, b.clone());

                recorder.outer_product_one_hot(a, b_index)
            });

            let description = format!("rows: {rows}, columns: {columns}, batch_size: {batch_size}, a_batch_size: {a_batch_size}");
            compare_outputs(cpu_output, gpu_output, &description, i, ||
            {
                eprintln!("b: {b:?}");
            });
        }
    }

    #[test]
    fn softmax_cross_entropy_equivalent()
    {
        let init_info = WgpuInitInfo::new();

        for i in 2..255
        {
            let rows = fastrand::usize(1..i);
            let batch_size = fastrand::usize(1..i);

            let values_shape = TensorShape{rows, columns: 1, batch_size};
            let entropies_shape = TensorShape{rows: 1, columns: 1, batch_size};

            let targets = OneHotLayer::new(
                iter::repeat_with(|| vec![fastrand::usize(0..rows)].into_boxed_slice()).take(batch_size).collect(),
                1,
                rows,
                batch_size
            );

            let softmaxed = LayerType::new_with_full(values_shape, big_random_value);
            let entropies = LayerType::new_with_full(entropies_shape, big_random_value);

            let mut cpu_softmaxed = softmaxed.clone();
            let mut cpu_entropies = entropies.clone();

            cpu_entropies.as_mut().softmax_cross_entropy_into(cpu_softmaxed.as_mut(), &targets);

            let mut recorder = OperationsRecorder::from_init_info(init_info.clone());

            let softmaxed_x = recorder.set_new_tensor(softmaxed);

            recorder.allow_discard(softmaxed_x.as_value());

            let targets_index = recorder.new_one_hot(1, rows, batch_size);
            recorder.set_one_hot_data(targets_index, targets.clone());

            let (gpu_softmaxed_diff, gpu_entropies_diff) = recorder.softmax_cross_entropy(softmaxed_x, targets_index);

            let gpu_softmaxed = gpu_softmaxed_diff.as_value();
            let gpu_entropies = gpu_entropies_diff.as_value();

            recorder.store_tensor_as_output(gpu_softmaxed);
            recorder.store_tensor_as_output(gpu_entropies);

            recorder.finish();
            recorder.no_gradient();

            recorder.resolve_memory(false);

            let gpu_softmaxed = recorder.resolve_tensor_ptr(gpu_softmaxed);
            let gpu_entropies = recorder.resolve_tensor_ptr(gpu_entropies);

            recorder.calculate(0, true);

            let gpu_softmaxed = recorder.get_tensor_blocking(gpu_softmaxed);
            let gpu_entropies = recorder.get_tensor_blocking(gpu_entropies);

            compare_outputs(cpu_softmaxed, gpu_softmaxed, &format!("softmaxed, rows: {rows}, batch_size: {batch_size}"), i, || {});
            compare_outputs(cpu_entropies, gpu_entropies, &format!("entropies, rows: {rows}, batch_size: {batch_size}"), i, || {});
        }
    }
}
