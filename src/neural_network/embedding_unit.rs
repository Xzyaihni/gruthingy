use crate::{
    create_weights_container,
    neural_network::{
        OperationsRecorder,
        DiffTensorPtr,
        OneHotLayer,
        LayerType,
        LayerSizes,
        DiffInputType,
        WeightInfoPtr,
        network::{WeightsContainer, NetworkOutput, LayerSize},
        network_unit::DropoutInfo
    }
};


create_weights_container!{
    (Weights, LayerSize::Input, LayerSize::Hidden),
    (Bias, LayerSize::One, LayerSize::Hidden)
}

impl WeightsContainer<LayerType>
{
    pub fn embeddings_calculate(&self, input: &OneHotLayer) -> LayerType
    {
        self.weights[WeightIndex::Weights as usize].weights.as_ref()
            .matmul_onehotv_add(input, self.weights[WeightIndex::Bias as usize].weights.as_ref().as_vector_ref())
    }
}

impl WeightsContainer<WeightInfoPtr>
{
    pub fn new_simple(recorder: &mut OperationsRecorder, sizes: LayerSizes) -> Self
    {
        WeightsContainer{
            sizes,
            weights: create_weights(recorder, sizes)
        }
    }

    pub fn record_feedforward_unit_simple(
        &self,
        recorder: &mut OperationsRecorder,
        _previous_state: &[DiffTensorPtr],
        input: DiffInputType,
        _dropout: &mut DropoutInfo
    ) -> NetworkOutput<Vec<DiffTensorPtr>, DiffTensorPtr>
    {
        let hidden = recorder.matmul_onehotv_add(self.get(WeightIndex::Weights as usize), input.into_one_hot(), self.get(WeightIndex::Bias as usize));

        NetworkOutput{
            state: Vec::new(),
            output: hidden
        }
    }
}
