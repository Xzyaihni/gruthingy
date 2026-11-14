use crate::neural_network::{
    OperationsRecorder,
    DiffInputType
};


pub struct DropoutInfo
{
    pub input_probability: f32,
    pub hidden_probability: f32
}

pub fn input_dropout(
    recorder: &mut OperationsRecorder,
    input: DiffInputType,
    input_probability: f32
) -> DiffInputType
{
    match input
    {
        DiffInputType::Normal(x) => DiffInputType::Normal(recorder.dropout(x, input_probability)),
        DiffInputType::OneHot(x) => DiffInputType::OneHot(x)
    }
}
