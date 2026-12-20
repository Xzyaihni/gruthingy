use std::mem;

use super::{
    TensorShape,
    RawArrayMemory
};

use wgpu::util::DeviceExt;


macro_rules! define_op_enum
{
    ($name:ident, $($variant:ident),+$(,)?) =>
    {
        pub enum $name
        {
            $(
                $variant,
            )+
        }

        impl $name
        {
            pub const COUNT: usize = 0 $(+ { stringify!($variant); 1 })+;
        }
    }
}

macro_rules! define_op_kernels
{
    ($($variant:ident),+) =>
    {
        define_op_enum!{OpKernel, $($variant,)+}

        impl OpKernel
        {
            pub fn create_kernels<T>(mut f: impl FnMut(OpKernel) -> T) -> [T; Self::COUNT]
            {
                [
                    $(
                        f(Self::$variant),
                    )+
                ]
            }

            pub fn name(&self) -> &'static str
            {
                match self
                {
                    $(
                        Self::$variant => stringify!($variant),
                    )+
                }
            }
        }
    }
}

define_op_kernels!{
    Add,
    AddScalar,
    Sub,
    SubFromScalar,
    MulComponentwise,
    MulComponentwiseAddInplace,
    MulScalar,
    SumTensor,
    SumBatch,
    Fill,
    BatchReplicate,
    Dropout,
    Magnitude,
    CapMagnitude,
    Pow,
    Tanh,
    TanhDiff,
    Sigmoid,
    SigmoidDiff,
    Relu,
    ReluDiff,
    LeakyRelu,
    LeakyReluDiff,
    GaussianRelu,
    GaussianReluDiff,
    Matmulv,
    MatmulvBatched,
    MatmulvAddInplace,
    MatmulvBatchedAdd,
    MatmulvAddBatched,
    MatmulOneHotv,
    MatmulOneHotvBatched,
    MatmulOneHotvAddInplace,
    MatmulOneHotvAddBatched,
    MatmulvTransposed,
    MatmulvTransposedBatched,
    MatmulvTransposedAddInplace,
    MatmulvTransposedBatchedAdd,
    MatmulvTransposedAddBatched,
    OuterProduct,
    OuterProductAdd,
    OuterProductAddInplace,
    OuterProductOneHot,
    OuterProductOneHotAddInplace,
    MaxTensor,
    SoftmaxPartA,
    SoftmaxPartB,
    SoftmaxCrossEntropyPartA,
    SoftmaxCrossEntropyPartB,
    SoftmaxCrossEntropyDiff,
    Sgd,
    PowerSign,
    Adam,
    AdamW
}

#[derive(Debug)]
pub struct RawArray
{
    pub output_buffer: Option<wgpu::Buffer>,
    pub buffer: wgpu::Buffer
}

impl RawArray
{
    pub fn from_slice<T: bytemuck::Pod>(
        memory: &RawArrayMemory,
        label: Option<&str>,
        usage: wgpu::BufferUsages,
        values: &[T],
        shape: TensorShape
    ) -> Self
    {
        debug_assert_eq!(shape.size(), values.len());

        let buffer = memory.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{
            label,
            contents: bytemuck::cast_slice(&values),
            usage
        });

        Self{
            output_buffer: None,
            buffer
        }
    }

    pub fn uninit<T>(
        memory: &RawArrayMemory,
        label: Option<&str>,
        usage: wgpu::BufferUsages,
        size: usize
    ) -> Self
    {
        let buffer = memory.device.create_buffer(&wgpu::BufferDescriptor{
            label,
            size: size as u64 * mem::size_of::<T>() as u64,
            usage,
            mapped_at_creation: false
        });

        Self{
            output_buffer: None,
            buffer
        }
    }

    pub fn create_output(&mut self, memory: &RawArrayMemory)
    {
        let output_buffer = memory.device.create_buffer(&wgpu::BufferDescriptor{
            label: None,
            size: self.buffer.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false
        });

        self.output_buffer = Some(output_buffer);
    }
}
