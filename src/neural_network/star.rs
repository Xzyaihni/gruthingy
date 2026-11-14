use crate::{
    create_weights_container,
    neural_network::{
        OperationsRecorder,
        DiffTensorPtr,
        DiffInputType,
        LayerSizes,
        WeightInfoPtr,
        network::{WeightsContainer, NetworkOutput, LayerSize},
        network_unit::{input_dropout, DropoutInfo}
    }
};


create_weights_container!{
    (InputZ, LayerSize::Input, LayerSize::Hidden),
    (InputX, LayerSize::Input, LayerSize::Hidden),
    (Hidden, LayerSize::Hidden, LayerSize::Hidden),
    (ZBias, LayerSize::One, LayerSize::Hidden),
    (KBias, LayerSize::One, LayerSize::Hidden)
}

impl WeightsContainer<WeightInfoPtr>
{
    pub fn new_star(recorder: &mut OperationsRecorder, sizes: LayerSizes) -> Self
    {
        WeightsContainer{
            sizes,
            weights: create_weights(recorder, sizes)
        }
    }

    pub fn record_feedforward_unit_star(
        &self,
        recorder: &mut OperationsRecorder,
        previous_state: &[DiffTensorPtr],
        input: DiffInputType,
        dropout: &mut DropoutInfo
    ) -> NetworkOutput<Vec<DiffTensorPtr>, DiffTensorPtr>
    {
        let matmul_inputv_add = |recorder: &mut OperationsRecorder, weights: WeightInfoPtr, bias: WeightInfoPtr|
        {
            let dropped_input = input_dropout(recorder, input, dropout.input_probability);

            match dropped_input
            {
                DiffInputType::Normal(x) => recorder.matmulv_add(weights, x, bias),
                DiffInputType::OneHot(x) => recorder.matmul_onehotv_add(weights, x, bias)
            }
        };

        let z_unactivated = matmul_inputv_add(recorder, self.get(WeightIndex::InputZ as usize), self.get(WeightIndex::ZBias as usize));
        recorder.name_diff_tensor(z_unactivated, "z_unactivated");

        let z = recorder.tanh(z_unactivated);
        recorder.name_diff_tensor(z, "z");

        let k_unactivated_lhs = matmul_inputv_add(recorder, self.get(WeightIndex::InputX as usize), self.get(WeightIndex::KBias as usize));
        recorder.name_diff_tensor(k_unactivated_lhs, "k_unactivated_lhs");

        let previous_state_dropped = recorder.dropout(previous_state[0], dropout.hidden_probability);

        let k_unactivated_rhs = recorder.matmulv(self.get(WeightIndex::Hidden as usize), previous_state_dropped);

        let k_unactivated = recorder.add(k_unactivated_lhs, k_unactivated_rhs);
        recorder.name_diff_tensor(k_unactivated, "k_unactivated");

        let k = recorder.sigmoid(k_unactivated);
        recorder.name_diff_tensor(k, "k");

        let h_unactivated_rhs = recorder.mul_componentwise(k, z);
        recorder.name_diff_tensor(h_unactivated_rhs, "h_unactivated_rhs");

        let k_m1 = recorder.sub_from_scalar(1.0, k);
        recorder.name_diff_tensor(k_m1, "k_m1");

        let h_unactivated_lhs = recorder.mul_componentwise(k_m1, previous_state[0]);
        recorder.name_diff_tensor(h_unactivated_lhs, "h_unactivated_lhs");

        let h_unactivated = recorder.add(h_unactivated_lhs, h_unactivated_rhs);
        recorder.name_diff_tensor(h_unactivated, "h_unactivated");

        let h = recorder.tanh(h_unactivated);
        recorder.name_diff_tensor(h, "h");

        let h = recorder.copy(h);

        NetworkOutput{
            state: vec![h.clone()],
            output: h
        }
    }
}
